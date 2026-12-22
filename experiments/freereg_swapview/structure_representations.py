"""Task-specific structural-field representations built on one D1-D3 core.

Representations:
  dense_source_grid  : dense source D1-D3 grid, raw edge*conf weights/support.
  point_cache_2500   : deterministic 2500-point D4/D5 cache convention
                       (sorted subsample seed1, normalized edge/max, float32 storage).
  raw_target_field   : raw z-buffer target visible cells (NO fill), original cloud
                       coordinates Q[pid_t], raw edge*conf weights.
  filled_target_field: rendered target depth nearest-fill + D1-D3 + 2500-point
                       sample, raster coordinates P, conf_floor=0.5 weights
                       (tgt_conf_adap_v2 convention).

Each branch reads only the representations it declares; no single representation
is forced to serve both TF-Global D4/D5 and Structural-prior branches.
No training, no GT, no threshold classification.
"""
from __future__ import annotations
import os, sys, platform
import numpy as np
import scipy
from scipy import ndimage as ndi
from experiments.freereg_swapview.d1d3_core import compute_d1_d3_fields, D1D3_IMPL
from experiments.freereg_swapview.swapview_common import render_raw_depth_ids
from experiments.freereg_swapview.fixed_field_proposal import FixedSourceViewObjective
from experiments.freereg_coarsepose.target_rendered_field import (
    visible_support, projected_spacing_px,
)

REP_SYSTEM_VERSION = 'structure_representations_v2'
SOURCE_REPS = ('dense_source_grid', 'point_cache_2500')
TARGET_REPS = ('raw_target_field', 'filled_target_field')
SOURCE_PROXY_CONTRACTS = ('representation', 'fixed_dense_raw')


def environment_fingerprint():
    """Record the locked runtime environment (no secret values)."""
    d = dict(python=sys.version.split()[0], executable=sys.executable,
             numpy=np.__version__, scipy=scipy.__version__,
             platform=platform.platform(),
             omp_num_threads=os.environ.get('OMP_NUM_THREADS'),
             openblas_num_threads=os.environ.get('OPENBLAS_NUM_THREADS'),
             mkl_num_threads=os.environ.get('MKL_NUM_THREADS'))
    try:
        import cv2
        d['opencv'] = cv2.__version__
    except Exception:
        d['opencv'] = None
    return d


def _sample_point_cache(feat, raw_edge, vc, maxpts=2500, seed=1, cast_f32=True):
    """Deterministic D4/D5-style point cache from dense D1-D3 fields.

    Mirrors continuous_global.build_structural_cloud: valid dense points in
    feature-grid order, unit normals, edge normalized by valid max, sorted
    random subsample without replacement, then stored as float32 cache arrays.
    """
    vc = np.asarray(vc, bool)
    X = feat['X'][vc].astype(np.float64)
    N = feat['N'][vc].astype(np.float64)
    tr = feat['tangent_res'][vc].astype(np.float64)
    ew = np.asarray(raw_edge, np.float64)[vc]
    N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    ew = ew / max(float(ew.max()), 1e-6)
    nneg = int((ew < 0.0).sum())
    ew = np.maximum(ew, 0.0)
    rs = np.random.RandomState(int(seed))
    ii = np.sort(rs.choice(len(X), min(int(maxpts), len(X)), replace=False))
    P, NP, wP, trs = X[ii], N[ii], ew[ii], tr[ii]
    if cast_f32:
        P = P.astype(np.float32).astype(np.float64)
        NP = NP.astype(np.float32).astype(np.float64)
        wP = wP.astype(np.float32).astype(np.float64)
        trs = trs.astype(np.float32).astype(np.float64)
    return P, NP, wP, trs, nneg


def build_source_dense_representation(Ds, K, stride=4, conf_ratio=3.5):
    """dense_source_grid representation + metadata.

    Uses the shared D1-D3 core.  conf is continuous support-confidence from
    source valid mask (DA3 depth is dense, so conf=1 in practice).  E_s is
    raw_edge * conf; support is vc * conf.
    """
    D = np.asarray(Ds, np.float32)
    feat, raw_edge = compute_d1_d3_fields(D, K, stride=int(stride))
    supp = np.isfinite(D) & (D > 0)
    dist = ndi.distance_transform_edt(~supp).astype(np.float32)
    conf_full = np.exp(-0.5 * (dist / max(float(conf_ratio), 1e-6)) ** 2)
    ys = feat['ys0']; xs = feat['xs0']
    conf_s = conf_full[ys[:, None], xs[None, :]].astype(np.float64)
    vc = feat['vc'].astype(bool)
    E_s_raw = np.asarray(raw_edge, np.float64) * conf_s
    nneg = int((E_s_raw < 0.0).sum())
    E_s = np.maximum(E_s_raw, 0.0)
    vsrc = vc.astype(np.float64) * conf_s
    return dict(
        feat=feat, raw_edge=np.asarray(raw_edge, np.float64),
        E_s=E_s, N_s=np.asarray(feat['N'], np.float64),
        Dc_s=np.asarray(feat['Dc'], np.float64),
        vc=vc, conf_s=conf_s, vsrc=vsrc,
        info=dict(kind='dense_source_grid', support_frac=float(vc.mean()),
                  source_edge_sum=float(E_s.sum())),
        meta=dict(representation='dense_source_grid', d1d3_impl=D1D3_IMPL,
                  points=int(vc.sum()), raw_edge_sum=float(raw_edge.sum()),
                  weighted_edge_sum=float(E_s.sum()),
                  weight_convention='max(raw_edge * support_conf, 0)',
                  negative_weight_clamped=nneg),
    )


def source_branch_views(dsrc, source_rep, maxpts=2500, seed=1,
                        proxy_contract='representation'):
    """Return proposal data fields and explicitly contracted proxy dense fields.

    proxy_contract:
      'representation' : dense_source_grid uses raw dense proxy; point_cache_2500
                         uses its historical dense proxy convention (edge/max,
                         vc support without conf). This is the historical main path.
      'fixed_dense_raw': point_cache_2500 holds proposal points cache but the proxy
                         dense source field is fixed to dense_source_grid raw
                         fields; this separates sampling from proxy weight scaling.
    """
    if proxy_contract not in SOURCE_PROXY_CONTRACTS:
        raise ValueError(f'unknown source_proxy_contract {proxy_contract!r}')
    feat = dsrc['feat']; vc = dsrc['vc']
    raw_proxy = dict(
        proxy_E_s=dsrc['E_s'], proxy_N_s=dsrc['N_s'],
        proxy_Dc_s=dsrc['Dc_s'], proxy_vc_s=dsrc['vsrc'],
        proxy_source_representation='dense_source_grid',
        proxy_source_weight_convention='max(raw_edge * support_conf, 0)')
    if source_rep == 'dense_source_grid':
        feat_s = dict(vc=vc, X=feat['X'], N=feat['N'])
        return dict(
            feat_s=feat_s, E_s=dsrc['E_s'], **raw_proxy,
            meta=dict(rep_meta=dsrc['meta'],
                      proposal_source_representation='dense_source_grid',
                      source_weight_convention='max(raw_edge * support_conf, 0)',
                      proxy_source_representation=raw_proxy['proxy_source_representation'],
                      proxy_source_weight_convention=raw_proxy['proxy_source_weight_convention'],
                      source_proxy_contract=proxy_contract,
                      n_proposal_points=int(vc.sum()),
                      proposal_weight_sum=float(dsrc['E_s'][vc].sum())),
        )
    if source_rep == 'point_cache_2500':
        raw_edge = dsrc['raw_edge']
        mx = float(raw_edge[vc].max()) if vc.any() else 1.0
        # historical cache dense proxy convention: normalized edge, vc support
        E_grid = np.where(vc, np.maximum(raw_edge, 0.0) / max(mx, 1e-6), 0.0)
        vc_grid = vc.astype(np.float64)
        P, NP, wP, tr, _nneg_sample = _sample_point_cache(
            feat, raw_edge, vc, maxpts=maxpts, seed=seed, cast_f32=True)
        feat_s = dict(vc=np.ones(len(P), dtype=bool), X=P, N=NP)
        if proxy_contract == 'fixed_dense_raw':
            proxy = dict(raw_proxy)
        else:
            proxy = dict(
                proxy_E_s=E_grid, proxy_N_s=np.asarray(feat['N'], np.float64),
                proxy_Dc_s=np.asarray(feat['Dc'], np.float64), proxy_vc_s=vc_grid,
                proxy_source_representation='point_cache_2500',
                proxy_source_weight_convention='raw_edge / max(raw_edge_valid)')
        return dict(
            feat_s=feat_s, E_s=wP, **proxy,
            meta=dict(rep_meta=dict(representation='point_cache_2500',
                                    d1d3_impl=D1D3_IMPL, points=int(len(P)),
                                    seed=int(seed), maxpts=int(maxpts),
                                    source_edge_max=mx,
                                    weight_convention='raw_edge / max(raw_edge_valid)'),
                      proposal_source_representation='point_cache_2500',
                      source_weight_convention='raw_edge / max(raw_edge_valid)',
                      proxy_source_representation=proxy['proxy_source_representation'],
                      proxy_source_weight_convention=proxy['proxy_source_weight_convention'],
                      source_proxy_contract=proxy_contract,
                      n_proposal_points=int(len(P)),
                      proposal_weight_sum=float(wP.sum()),
                      negative_weight_clamped_sample=int(_nneg_sample),
                      negative_weight_clamp_scope='normalized_point_cache_weights_before_float32'),
        )
    raise ValueError(f'unknown source representation: {source_rep!r}')


def build_target_raw_representation(Q, K, H, W, stride=4, radius=2,
                                    conf_ratio=3.5):
    """raw_target_field: raw z-buffer visible cells, no fill, original Q ids."""
    Q = np.asarray(Q, np.float64)
    D_t, supp_t, spacing_t, win_id_t, coll = render_raw_depth_ids(
        Q, K, H, W, radius=int(radius))
    dist = ndi.distance_transform_edt(~supp_t).astype(np.float32)
    conf_full = np.exp(-0.5 * (dist / max(float(conf_ratio) * float(spacing_t), 1e-6)) ** 2)
    feat, raw_edge = compute_d1_d3_fields(D_t, K, stride=int(stride))
    ys = feat['ys0']; xs = feat['xs0']
    conf_t = conf_full[ys[:, None], xs[None, :]].astype(np.float64)
    E_t = raw_edge * conf_t
    vc = feat['vc'].astype(bool)
    Nt = np.asarray(feat['N'], np.float64)[vc]
    wt_raw = E_t[vc].astype(np.float64)
    nneg = int((wt_raw < 0.0).sum())
    wt = np.maximum(wt_raw, 0.0)
    X_raster = np.asarray(feat['X'], np.float64)[vc]
    yy, xx = np.meshgrid(ys, xs, indexing='ij')
    pid_t = np.asarray(win_id_t, np.int64)[yy, xx][vc]
    ok = (pid_t >= 0) & (pid_t < len(Q))
    if not ok.all():
        raise ValueError('invalid raw target winner point ID')
    Xt = Q[pid_t].copy()
    dist_surr = np.linalg.norm(Xt - X_raster, axis=1) if len(Xt) else np.zeros(0)
    meta = dict(
        representation='raw_target_field', d1d3_impl=D1D3_IMPL,
        points=int(len(Xt)), weight_sum=float(wt.sum()),
        unique_ids=int(len(np.unique(pid_t))),
        support_frac=float(supp_t.mean()), spacing=float(spacing_t),
        depth_nonzero_frac=float((D_t > 0).mean()),
        raster_to_original_median_m=float(np.median(dist_surr)) if len(dist_surr) else 0.0,
        raster_to_original_p95_m=float(np.percentile(dist_surr, 95)) if len(dist_surr) else 0.0,
        weight_convention='max(raw_edge * conf_t, 0) (no fill, original cloud coords)',
        negative_weight_clamped=nneg, pid_space='original_cloud_index',
        radius_px=int(radius), radius_policy='explicit_raw_radius',
    )
    return dict(X_t=Xt, N_t=Nt, w_t=wt, pid_t=pid_t, X_raster=X_raster,
                D_t=D_t, supp_t=supp_t, spacing_t=spacing_t, feat=feat,
                E_t=E_t, meta=meta)


def build_target_filled_representation(Q, K, H, W, radius=None,
                                        conf_ratio=3.5, conf_floor=0.5,
                                        stride=4, maxpts=2500, seed=1):
    """filled_target_field (tgt_conf_adap_v2): fill-hole render + D1-D3 + 2500 pts."""
    C = np.asarray(Q, np.float64)
    C = C[np.isfinite(C).all(1) & (C[:, 2] > 0.0)]
    if len(C) < 4:
        raise ValueError('too few target cloud points')
    support_mask, support_uv = visible_support(C, K, H, W)
    if not support_mask.any():
        raise ValueError('no target cloud point in view')
    spacing_px = float(projected_spacing_px(support_uv))
    radius_policy = ('auto_round_2_minHW_over_480' if radius is None else 'explicit')
    if radius is None:
        radius = max(1, int(round(2.0 * min(H, W) / 480.0)))
    radius = int(radius)
    z = C[:, 2]
    u = np.round(K[0, 0] * C[:, 0] / z + K[0, 2]).astype(np.int32)
    v = np.round(K[1, 1] * C[:, 1] / z + K[1, 2]).astype(np.int32)
    zbuf = np.full((H, W), np.inf, np.float64)
    offs = [(dy, dx) for dy in range(-radius, radius + 1)
            for dx in range(-radius, radius + 1)
            if dy * dy + dx * dx <= radius * radius]
    for dy, dx in offs:
        vv = v + dy; uu = u + dx
        m = (vv >= 0) & (vv < H) & (uu >= 0) & (uu < W)
        if m.any():
            np.minimum.at(zbuf, (vv[m], uu[m]), z[m])
    valid = np.isfinite(zbuf)
    if not valid.any():
        raise ValueError('no valid target cloud pixel')
    dist, _ = ndi.distance_transform_edt(~support_mask, return_distances=True, return_indices=True)
    fill_dist, fill_inds = ndi.distance_transform_edt(~valid, return_distances=True, return_indices=True)
    D = zbuf[tuple(fill_inds)].astype(np.float32)
    feat, raw_edge = compute_d1_d3_fields(D, K, stride=int(stride))
    vc = feat['vc'].astype(bool)
    P, NP, wP, tr, nneg_sample = _sample_point_cache(
        feat, raw_edge, vc, maxpts=maxpts, seed=seed, cast_f32=False)
    zs = P[:, 2]
    pu = np.clip(np.round(K[0, 0] * P[:, 0] / zs + K[0, 2]).astype(int), 0, W - 1)
    pv = np.clip(np.round(K[1, 1] * P[:, 1] / zs + K[1, 2]).astype(int), 0, H - 1)
    sigma = max(float(conf_ratio) * spacing_px, 1e-6)
    conf = np.exp(-0.5 * (dist[pv, pu] / sigma) ** 2)
    # Match the D4/D5 cache representation contract: float32 weights can carry
    # tiny negative numerical residue; the cache loader clamps only negatives to 0.
    wP_pre = wP * (float(conf_floor) + (1.0 - float(conf_floor)) * conf)
    nneg_final = int((wP_pre < 0.0).sum())
    wP = np.maximum(wP_pre, 0.0).astype(np.float32)
    # Cache/representation storage convention: float32 arrays -> float64 consumer.
    P = P.astype(np.float32).astype(np.float64)
    NP = NP.astype(np.float32).astype(np.float64)
    wP = wP.astype(np.float64)
    tr = tr.astype(np.float32).astype(np.float64)
    meta = dict(
        representation='filled_target_field', d1d3_impl=D1D3_IMPL,
        points=int(len(P)), weight_sum=float(wP.sum()),
        spacing_px=float(spacing_px), radius=int(radius),
        conf_ratio=float(conf_ratio), conf_floor=float(conf_floor),
        observed_frac=float(support_mask.mean()), maxpts=int(maxpts), seed=int(seed),
        weight_convention='max((raw_edge/max)*(conf_floor+(1-conf_floor)*conf), 0)',
        negative_weight_clamped=int(nneg_sample) + int(nneg_final),
        pid_space='local_sample_index', radius_px=int(radius),
        radius_policy=radius_policy,
    )
    return dict(X_t=P, N_t=NP, w_t=wP, pid_t=np.arange(len(P), dtype=np.int64),
                tr=tr, meta=meta)


def build_target_branch_views(Q, K, H, W, target_rep, stride=4, radius=2,
                              conf_ratio=3.5, conf_floor=0.5, maxpts=2500, seed=1):
    if target_rep == 'raw_target_field':
        t = build_target_raw_representation(Q, K, H, W, stride=stride,
                                            radius=radius, conf_ratio=conf_ratio)
    elif target_rep == 'filled_target_field':
        t = build_target_filled_representation(Q, K, H, W, radius=None,
                                               conf_ratio=conf_ratio,
                                               conf_floor=conf_floor,
                                               stride=stride, maxpts=maxpts,
                                               seed=seed)
    else:
        raise ValueError(f'unknown target representation: {target_rep!r}')
    return dict(
        X_t=t['X_t'], N_t=t['N_t'], w_t=t['w_t'], pid_t=t['pid_t'],
        meta=dict(rep_meta=t['meta'],
                  n_target_points=int(len(t['X_t'])),
                  target_weight_sum=float(t['w_t'].sum())),
    )


def build_representation_inputs(Ds, Q, K, H, W, *, source_rep='dense_source_grid',
                                target_rep='raw_target_field', stride=4,
                                sigma=2.0, radius=2, conf_ratio=3.5,
                                conf_floor=0.5, maxpts=2500, seed=1,
                                source_proxy_contract='representation'):
    """Build FixedSourceViewObjective + proposal data for a representation pair.

    source proxy dense fields always come from the dense source D1-D3
    representation; source_rep selects the proposal source representation.
    target_rep selects both proposal and proxy target representation.
    """
    if source_rep not in SOURCE_REPS:
        raise ValueError(f'unknown source_rep {source_rep!r}; choices={SOURCE_REPS}')
    if target_rep not in TARGET_REPS:
        raise ValueError(f'unknown target_rep {target_rep!r}; choices={TARGET_REPS}')
    dsrc = build_source_dense_representation(Ds, K, stride=stride, conf_ratio=conf_ratio)
    sv = source_branch_views(dsrc, source_rep, maxpts=maxpts, seed=seed,
                             proxy_contract=source_proxy_contract)
    tv = build_target_branch_views(Q, K, H, W, target_rep, stride=stride,
                                   radius=radius, conf_ratio=conf_ratio,
                                   conf_floor=conf_floor, maxpts=maxpts, seed=seed)
    obj = FixedSourceViewObjective(
        sv['proxy_E_s'], sv['proxy_N_s'], sv['proxy_Dc_s'], sv['proxy_vc_s'],
        tv['X_t'], tv['w_t'], tv['N_t'], tv['pid_t'], K, H, W,
        stride=stride, sigma=sigma)
    data = dict(
        E_s=sv['E_s'], feat_s=sv['feat_s'], N_s=sv['feat_s']['N'],
        D_s_coarse=sv['proxy_Dc_s'], vc_s=sv['proxy_vc_s'],
        proxy_source=dict(E_s=sv['proxy_E_s'], N_s=sv['proxy_N_s'],
                          D_s_coarse=sv['proxy_Dc_s'], vc_s=sv['proxy_vc_s']),
        X_t=tv['X_t'], N_t=tv['N_t'], w_t=tv['w_t'], pid_t=tv['pid_t'],
        meta=dict(
            representation_system=REP_SYSTEM_VERSION,
            source_representation=source_rep,
            proposal_source_representation=source_rep,
            target_representation=target_rep,
            source_proxy_contract=str(source_proxy_contract),
            proxy_source_representation=sv['meta']['proxy_source_representation'],
            proxy_source_weight_convention=sv['meta']['proxy_source_weight_convention'],
            d1d3_impl=D1D3_IMPL,
            source=sv['meta'], target=tv['meta'],
            note='representation split: branches read only declared representations; GT never used',
        ),
    )
    return obj, data


def load_tf_global_d4_d5_representations(row, dataset):
    """Read TF-Global D4/D5 branch's declared representations from frozen caches.

    D4/D5 uses source point_cache_2500 + target filled_target_field caches.
    Returns (P_s,NP_s,wP_s, P_t,NP_t,wP_t, meta) as float64 consumer arrays.
    """
    from experiments.freereg_swapview.swapview_common import paths
    base = paths(dataset, row)['base']
    sp = base / 'structural_cache/src' / row['image_file'].replace('.png', '.npz')
    tp = base / 'structural_cache/tgt_conf_adap_v2' / row['cloud_file'].replace('.npy', '.npz')

    def load(path):
        z = np.load(path)
        P = np.asarray(z['P'], np.float64)
        N = np.asarray(z['NP'], np.float64)
        w = np.maximum(np.asarray(z['wP'], np.float64), 0.0)
        if P.ndim != 2 or P.shape[1] != 3 or N.shape != P.shape or w.shape != (len(P),):
            raise ValueError(f'invalid representation cache {path}')
        if not (np.isfinite(P).all() and np.isfinite(N).all() and np.isfinite(w).all()):
            raise ValueError(f'non-finite representation cache {path}')
        return P, N, w

    P_s, NP_s, wP_s = load(sp)
    P_t, NP_t, wP_t = load(tp)
    meta = dict(
        representation_system=REP_SYSTEM_VERSION,
        source_representation='point_cache_2500',
        target_representation='filled_target_field',
        source_cache=str(sp), target_cache=str(tp),
        d4_d5_reads=['point_cache_2500', 'filled_target_field'],
    )
    return P_s, NP_s, wP_s, P_t, NP_t, wP_t, meta
