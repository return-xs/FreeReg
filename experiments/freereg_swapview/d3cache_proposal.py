"""Structural-prior v2 input layer using TF-Global D3 cache outputs.

Uses cached TF-Global D3 structural clouds:
  source: structural_cache/src/<image>.npz  (P, NP, wP, tr)
  target: structural_cache/tgt_conf_adap_v2/<cloud>.npz (P, NP, wP, tr)
for proposal points/normals/weights and target proxy points. Source dense
image-grid fields needed by FixedSourceViewObjective are computed with the same
D1-D3 operators and normalized like the cache source weight (edge/max(edge));
no conf weighting is added to match the cache convention.
"""
from __future__ import annotations
import json
import numpy as np
from pathlib import Path
from experiments.freereg_swapview.swapview_common import paths
from experiments.freereg_coarsepose import thresholdfree_features as TF
from experiments.freereg_swapview.fixed_field_proposal import FixedSourceViewObjective


def _load_cache_npz(path):
    z = np.load(path)
    P = np.asarray(z['P'], np.float64)
    N = np.asarray(z['NP'], np.float64)
    w = np.asarray(z['wP'], np.float64)
    tr = np.asarray(z['tr'], np.float64)
    if P.ndim != 2 or P.shape[1] != 3 or len(P) == 0:
        raise ValueError(f'invalid cache P shape in {path}: {P.shape}')
    if N.shape != P.shape or w.shape != (len(P),) or tr.shape != (len(P),):
        raise ValueError(f'cache arrays shape mismatch in {path}: P={P.shape} N={N.shape} w={w.shape} tr={tr.shape}')
    if not (np.isfinite(P).all() and np.isfinite(N).all() and np.isfinite(w).all() and np.isfinite(tr).all()):
        raise ValueError(f'non-finite values in cache {path}')
    # cache weights can contain tiny float32 negative rounding (~-5e-7); clamp only
    # negative numerical residue to zero before use as nonnegative edge weights
    w = np.maximum(w, 0.0)
    return P, N, w, tr


def build_d3cache_source_data(Ds, Q, K, H, W, row, dataset,
                              stride=4, sigma=2.0, require_weights=True):
    Ds = np.asarray(Ds, np.float32)
    Q = np.asarray(Q, np.float64)
    base = paths(dataset, row)['base']
    sp = base / 'structural_cache/src' / row['image_file'].replace('.png', '.npz')
    tp = base / 'structural_cache/tgt_conf_adap_v2' / row['cloud_file'].replace('.npy', '.npz')
    if not sp.is_file():
        raise FileNotFoundError(f'missing source D3 cache: {sp}')
    if not tp.is_file():
        raise FileNotFoundError(f'missing target D3 cache: {tp}')
    P_s, NP_s, wP_s, tr_s = _load_cache_npz(sp)
    P_t, NP_t, wP_t, tr_t = _load_cache_npz(tp)
    if not P_s.shape == NP_s.shape or not P_t.shape == NP_t.shape:
        raise ValueError('cache point/normal shape mismatch')
    if require_weights:
        if float(wP_s.sum()) <= 1e-12 or float(wP_t.sum()) <= 1e-12:
            raise ValueError('zero total cache weight')
    # Source dense D3 field for image-grid proxy; same D1-D3 operators and
    # cache weight convention (edge normalized by max valid edge, no extra conf)
    feat = TF.local_features(Ds, K, stride=stride)
    mix = TF.plane_mixture(feat, k_max=6)
    edge = np.asarray(TF.continuous_edge_field(feat, mix)['edge_score'], np.float64)
    vc = np.asarray(feat['vc'], bool)
    mx = float(edge[vc].max()) if vc.any() else 1.0
    E_s_grid = np.where(vc, edge / max(mx, 1e-6), 0.0)
    vc_grid = vc.astype(np.float64)
    N_s_grid = np.asarray(feat['N'], np.float64)
    Dc_grid = np.asarray(feat['Dc'], np.float64)
    pid_t = np.arange(len(P_t), dtype=np.int64)
    obj = FixedSourceViewObjective(E_s_grid, N_s_grid, Dc_grid, vc_grid,
                                   P_t, wP_t, NP_t, pid_t, K, H, W,
                                   stride=stride, sigma=sigma)
    # data contract consumed by structural_prior_proposal:
    # source proposal points/normals/weights = source D3 cache; target = target D3 cache
    feat_s = dict(vc=np.ones(len(P_s), dtype=bool), X=P_s, N=NP_s)
    data = dict(
        E_s=wP_s, feat_s=feat_s,
        N_s=NP_s, D_s_coarse=None, vc_s=vc_grid,
        X_t=P_t, N_t=NP_t, w_t=wP_t,
        meta=dict(input_mode='tf_global_d3_cache', dataset=dataset,
                  source_cache=str(sp), target_cache=str(tp),
                  n_source_points=int(len(P_s)), n_target_points=int(len(P_t)),
                  source_weight_sum=float(wP_s.sum()), target_weight_sum=float(wP_t.sum()),
                  source_edge_max=float(mx), note='TF-Global D3 cached structural clouds used directly'),
    )
    return obj, data
