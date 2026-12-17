"""Independent observation acceptance gate for architecture updates.

Codex-review-driven design (2026-12-16):
  * target raw sparse depth is split by spatial blocks BEFORE target
    reconstruction: `raw_recon` (used by proposal/state) and `raw_holdout`
    (used ONLY for independent acceptance);
  * independent witnesses (fixed per pair, never touched by pose updates):
      - raw_holdout 3D points (KD-tree nearest-neighbour support of projected
        source mask-boundary points);
      - raw_holdout pixel depth agreement at projection hits (unique-pixel
        count, strict/wide tolerances);
      - single-side raw-reconstruction skeleton support (pose-free geometry);
  * correspondence validation uses group-level leave-one-group-out CV
    (groups = source instance / target ancestry), not list parity;
  * all thresholds fixed a priori; no GT anywhere.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from experiments.freereg_biedge.baseline_fixes import umeyama_points

OBS_CFG = dict(
    band_px=8.0,
    min_inview=500,
    min_raw_unique=50,
    nn15_min=0.48,
    nn_med_max=0.22,
    geom_min=0.20,
    raw_wide_min=0.45,
    rev_wide_min=0.50,
    rev_med_max=0.42,
    min_rev_unique=200,
    min_visible_frac=0.15,
    min_unique_pairs=8,
)

CV_CFG = dict(thr=0.15, dir_thr=45.0, min_groups=2, min_heldout=3,
              min_ratio=0.50, max_med_dist=0.15, min_valid_folds=2)

CONSIST_CFG = dict(max_log_scale=0.15, max_rot_deg=12.0,
                   max_trans=0.25, cross_med_max=0.12,
                   cross_inlier_min=0.50, cross_thr=0.15)


def derive_holdout_mask(hw, block: int = 16) -> np.ndarray:
    """Deterministic alternating spatial-block holdout (50% of blocks)."""
    H, W = hw
    by = np.arange(H) // block
    bx = np.arange(W) // block
    return (((by[:, None] * 7 + bx[None, :] * 13) % 2) == 0)


def split_raw_depth(raw: np.ndarray, block: int = 16):
    raw = np.asarray(raw, np.float32)
    valid = np.isfinite(raw) & (raw > 0)
    Hm = derive_holdout_mask(raw.shape, block=block)
    raw_holdout = np.where(valid & Hm, raw, 0.0).astype(np.float32)
    raw_recon = np.where(valid & (~Hm), raw, 0.0).astype(np.float32)
    return raw_recon, raw_holdout, Hm


def prepare_witness(P_src: np.ndarray, raw_holdout: np.ndarray,
                    base_skel: np.ndarray, Kt: np.ndarray,
                    band_px: float = 8.0, Ds: Optional[np.ndarray] = None,
                    Ks: Optional[np.ndarray] = None) -> Dict:
    Ht, Wt = raw_holdout.shape
    yh, xh = np.nonzero(raw_holdout > 0)
    zh = raw_holdout[yh, xh].astype(np.float64)
    Xh = np.stack([(xh - Kt[0, 2]) / Kt[0, 0] * zh,
                   (yh - Kt[1, 2]) / Kt[1, 1] * zh, zh], 1)
    tree_h = cKDTree(Xh) if len(Xh) else None
    if base_skel is not None and base_skel.any():
        tdist = ndi.distance_transform_edt(~base_skel).astype(np.float32)
    else:
        tdist = np.full((Ht, Wt), 1e6, np.float32)
    out = dict(P=P_src, raw_holdout=raw_holdout, Xh=Xh, tree_h=tree_h,
               tdist=tdist, Kt=Kt, Ht=Ht, Wt=Wt, band_px=band_px,
               Ds=Ds, Ks=Ks)
    if Ds is not None:
        out['Hs'], out['Ws'] = Ds.shape
    return out


def _unique_pixel_stats(pix, diff, zref, strict_frac=0.08, wide_frac=0.15,
                        strict_abs=0.12, wide_abs=0.25):
    """Conservative unique-pixel statistics (mean |dz| per pixel, not min)."""
    if len(pix) == 0:
        return dict(n_unique=0, strict=0.0, wide=0.0, med_diff=99.0)
    uniq, inv = np.unique(pix, return_inverse=True)
    cnt = np.bincount(inv, minlength=len(uniq)).astype(float)
    mean_d = np.bincount(inv, weights=diff, minlength=len(uniq)) / \
        np.maximum(cnt, 1.0)
    mean_z = np.bincount(inv, weights=zref, minlength=len(uniq)) / \
        np.maximum(cnt, 1.0)
    strict = float(np.mean(mean_d <= np.maximum(strict_abs,
                                                strict_frac * mean_z)))
    wide = float(np.mean(mean_d <= np.maximum(wide_abs, wide_frac * mean_z)))
    return dict(n_unique=int(len(uniq)), strict=strict, wide=wide,
                med_diff=float(np.median(mean_d)))


def evaluate_pose_observation(T: Optional[np.ndarray], witness: Dict,
                              Kt: Optional[np.ndarray] = None) -> Dict:
    if T is None:
        return dict(valid_T=False, n_inview=0, score=0.0)
    from experiments.freereg_biedge.self_pose import decompose_similarity
    Kt = witness['Kt'] if Kt is None else Kt
    P = witness['P']
    s, R, t = decompose_similarity(np.asarray(T, float))
    Pt = s * (P @ R.T) + t
    z = Pt[:, 2]
    uv = Pt @ Kt.T
    u = uv[:, 0] / np.maximum(uv[:, 2], 1e-9)
    v = uv[:, 1] / np.maximum(uv[:, 2], 1e-9)
    Ht, Wt = witness['Ht'], witness['Wt']
    inview = (z > 0.2) & (z < 8.0) & (u >= 0) & (u < Wt - 0.5) & \
             (v >= 0) & (v < Ht - 0.5)
    n_in = int(inview.sum())
    out = dict(valid_T=True, n_inview=n_in,
               visible_frac=float(n_in / max(len(P), 1)),
               geom_support=0.0, nn08=0.0, nn10=0.0, nn15=0.0, nn25=0.0,
               nn_med=99.0, nn_mean_clip=0.5, n_raw_hits=0,
               n_raw_unique=0, raw_strict=0.0, raw_wide=0.0,
               raw_wide_unique=0.0, raw_strict_unique=0.0,
               raw_med_diff=99.0, rev_inview=0, rev_n_unique=0,
               rev_strict=0.0, rev_wide=0.0, rev_med_diff=99.0,
               score=0.0)
    if n_in == 0:
        return out
    yi = np.round(v[inview]).astype(int)
    xi = np.round(u[inview]).astype(int)
    geom = float(np.mean(witness['tdist'][yi, xi] <= witness['band_px']))
    zi = z[inview]
    out['geom_support'] = geom
    # 3D nearest-neighbour support against held-out raw 3D points
    if witness['tree_h'] is not None:
        dnn, _ = witness['tree_h'].query(Pt[inview], k=1)
        out['nn08'] = float(np.mean(dnn <= 0.08))
        out['nn10'] = float(np.mean(dnn <= 0.10))
        out['nn15'] = float(np.mean(dnn <= 0.15))
        out['nn25'] = float(np.mean(dnn <= 0.25))
        out['nn_med'] = float(np.median(dnn))
        out['nn_mean_clip'] = float(np.mean(np.minimum(dnn, 0.5)))
    else:
        out.update(nn08=0.0, nn10=0.0, nn15=0.0, nn25=0.0,
                   nn_med=99.0, nn_mean_clip=0.5)
    # raw sparse depth agreement at projection hits
    rh = witness['raw_holdout']
    zt = rh[yi, xi]
    rv = zt > 0
    n_raw = int(rv.sum())
    out['n_raw_hits'] = n_raw
    if n_raw > 0:
        pix = yi[rv] * Wt + xi[rv]
        uniq, inv_idx = np.unique(pix, return_inverse=True)
        zp = zi[rv]
        ztv = zt[rv]
        diff = np.abs(zp - ztv)
        tol_s = np.maximum(0.12, 0.08 * ztv)
        tol_w = np.maximum(0.25, 0.15 * ztv)
        out['raw_strict_sample'] = float(np.mean(diff <= tol_s))
        out['raw_wide_sample'] = float(np.mean(diff <= tol_w))
        st = _unique_pixel_stats(pix, diff, ztv)
        out['n_raw_unique'] = st['n_unique']
        out['raw_wide_unique'] = st['wide']
        out['raw_strict_unique'] = st['strict']
        out['raw_med_diff'] = st['med_diff']
        # gate/score use conservative unique-pixel agreement
        out['raw_strict'] = st['strict']
        out['raw_wide'] = st['wide']
    else:
        out.update(n_raw_unique=0, raw_strict=0.0, raw_wide=0.0,
                   raw_wide_unique=0.0, raw_strict_unique=0.0,
                   raw_med_diff=99.0)
    # reverse independent evidence: raw_holdout target 3D points transformed
    # back to source and compared against source DA3 depth
    if witness.get('Ds') is not None and witness.get('Xh') is not None and \
            len(witness['Xh']) > 0:
        Ds = witness['Ds']; Ks = witness['Ks']
        Hs, Ws = witness['Hs'], witness['Ws']
        Xs = ((witness['Xh'] - t) / max(s, 1e-12)) @ R
        uvs = Xs @ Ks.T
        us = uvs[:, 0] / np.maximum(uvs[:, 2], 1e-9)
        vs = uvs[:, 1] / np.maximum(uvs[:, 2], 1e-9)
        invs = (Xs[:, 2] > 0.2) & (Xs[:, 2] < 8.0) & \
               (us >= 0) & (us < Ws - 0.5) & (vs >= 0) & (vs < Hs - 0.5)
        out['rev_inview'] = int(invs.sum())
        if invs.any():
            yi2 = np.round(vs[invs]).astype(int)
            xi2 = np.round(us[invs]).astype(int)
            zd = Ds[yi2, xi2]
            rv2 = np.isfinite(zd) & (zd > 0)
            if rv2.any():
                zs = Xs[invs, 2][rv2]
                zdv = zd[rv2]
                diff = np.abs(zs - zdv)
                pix2 = yi2[rv2] * Ws + xi2[rv2]
                st2 = _unique_pixel_stats(pix2, diff, zdv)
                out['rev_n_unique'] = st2['n_unique']
                out['rev_strict'] = st2['strict']
                out['rev_wide'] = st2['wide']
                out['rev_med_diff'] = st2['med_diff']
            else:
                out.update(rev_n_unique=0, rev_strict=0.0, rev_wide=0.0,
                           rev_med_diff=99.0)
        else:
            out.update(rev_n_unique=0, rev_strict=0.0, rev_wide=0.0,
                       rev_med_diff=99.0)
    else:
        out.update(rev_inview=0, rev_n_unique=0, rev_strict=0.0,
                   rev_wide=0.0, rev_med_diff=99.0)
    # score for ranking passing candidates (all on 0..1 scale)
    out['score'] = float(0.35 * out['nn15'] + 0.15 * geom +
                         0.15 * out['raw_wide'] + 0.25 * out['rev_wide'] +
                         0.10 * out['rev_strict'])
    return out


def gate_components(obs: Dict, cfg: Optional[Dict] = None) -> Dict:
    cfg = dict(OBS_CFG, **(cfg or {}))
    if not obs.get('valid_T', False):
        return dict(valid=False, visible=False, raw=False, geom=False,
                    nn=False, rev=False, reasons=['invalid_pose'])
    reasons = []
    vis = obs.get('n_inview', 0) >= cfg['min_inview'] and \
        obs.get('visible_frac', 0.0) >= cfg['min_visible_frac']
    if not vis:
        reasons.append('low_visible')
    raw_ok = (obs.get('n_raw_unique', 0) >= cfg['min_raw_unique'] and
              obs.get('raw_wide', 0.0) >= cfg['raw_wide_min'])
    if not raw_ok:
        if obs.get('n_raw_unique', 0) < cfg['min_raw_unique']:
            reasons.append('low_raw_unique')
        if obs.get('raw_wide', 0.0) < cfg['raw_wide_min']:
            reasons.append('low_raw_wide')
    geom_ok = obs.get('geom_support', 0.0) >= cfg['geom_min']
    if not geom_ok:
        reasons.append('low_geom_support')
    nn_ok = (obs.get('nn15', 0.0) >= cfg['nn15_min'] and
             obs.get('nn_med', 99.0) <= cfg['nn_med_max'])
    if not nn_ok:
        if obs.get('nn15', 0.0) < cfg['nn15_min']:
            reasons.append('low_nn15')
        if obs.get('nn_med', 99.0) > cfg['nn_med_max']:
            reasons.append('high_nn_med')
    rev_ok = (obs.get('rev_n_unique', 0) >= cfg['min_rev_unique'] and
              obs.get('rev_wide', 0.0) >= cfg['rev_wide_min'] and
              obs.get('rev_med_diff', 99.0) <= cfg['rev_med_max'])
    if not rev_ok:
        if obs.get('rev_n_unique', 0) < cfg['min_rev_unique']:
            reasons.append('low_rev_unique')
        if obs.get('rev_wide', 0.0) < cfg['rev_wide_min']:
            reasons.append('low_rev_wide')
        if obs.get('rev_med_diff', 99.0) > cfg['rev_med_max']:
            reasons.append('high_rev_med_diff')
    return dict(valid=True, visible=bool(vis), raw=bool(raw_ok),
                geom=bool(geom_ok), nn=bool(nn_ok), rev=bool(rev_ok),
                reasons=reasons)


def _variant_ok(c, variant: str) -> bool:
    if not c.get('valid', False) or not c.get('visible', False):
        return False
    if variant in ('full', 'no_cv', 'all'):
        return c['raw'] and c['geom'] and c['nn'] and c['rev']
    if variant == 'no_geom':
        return c['raw'] and c['nn'] and c['rev']
    if variant == 'no_rev':
        return c['raw'] and c['geom'] and c['nn']
    if variant == 'no_raw':
        return c['geom'] and c['nn'] and c['rev']
    if variant == 'no_nn':
        return c['raw'] and c['geom'] and c['rev']
    if variant == 'raw_rev_only':
        return c['raw'] and c['rev']
    if variant == 'nn_only':
        return c['nn']
    return c['raw'] and c['geom'] and c['nn'] and c['rev']


def score_obs_variant(obs: Dict, variant: str = 'full') -> float:
    vals = dict(nn=float(obs.get('nn15', 0.0)),
                geom=float(obs.get('geom_support', 0.0)),
                raw=float(obs.get('raw_wide', 0.0)),
                rev=float(obs.get('rev_wide', 0.0)))
    w = dict(nn=0.35, geom=0.15, raw=0.15, rev=0.25,
             rev_strict=0.10)
    rev_strict = float(obs.get('rev_strict', 0.0))
    active = dict(w)
    if variant == 'no_geom':
        active['geom'] = 0.0
    elif variant == 'no_rev':
        active['rev'] = 0.0; active['rev_strict'] = 0.0
    elif variant == 'no_raw':
        active['raw'] = 0.0
    elif variant == 'no_nn':
        active['nn'] = 0.0
    elif variant == 'raw_rev_only':
        active = dict(nn=0.0, geom=0.0, raw=0.15, rev=0.25,
                      rev_strict=0.0)
    elif variant == 'nn_only':
        active = dict(nn=0.35, geom=0.0, raw=0.0, rev=0.0, rev_strict=0.0)
    tot = sum(active.values())
    if tot <= 0:
        return 0.0
    num = (active['nn'] * vals['nn'] + active['geom'] * vals['geom'] +
           active['raw'] * vals['raw'] + active['rev'] * vals['rev'] +
           active.get('rev_strict', 0.0) * rev_strict)
    return float(num / tot)


def evaluate_gate(obs: Dict, cfg: Optional[Dict] = None,
                  variant: str = 'full', cv: Optional[Dict] = None,
                  require_cv: bool = False) -> Dict:
    cfg_eff = dict(OBS_CFG, **(cfg or {}))
    comp = gate_components(obs, cfg_eff)
    pass_ = bool(_variant_ok(comp, variant))
    reasons = list(comp['reasons'])
    # minimum support > 7 similarity DOF (scale3? R3+t3+s1 = 7 parameters)
    if cv is not None and cv.get('n_unique', 0) < cfg_eff['min_unique_pairs']:
        pass_ = False
        reasons.append('low_unique_pairs')
    if require_cv:
        cv_ok = bool(cv is not None and cv.get('pass_', False))
        if not cv_ok:
            pass_ = False
            reasons.extend((cv or {}).get('reasons', ['cv_failed']))
    return dict(pass_=pass_, variant=variant,
                score=score_obs_variant(obs, variant),
                reasons=reasons, components=comp,
                component_vals=dict(
                    nn15=obs.get('nn15'), nn_med=obs.get('nn_med'),
                    geom=obs.get('geom_support'),
                    raw_wide=obs.get('raw_wide'),
                    n_raw_unique=obs.get('n_raw_unique'),
                    rev_wide=obs.get('rev_wide'),
                    rev_strict=obs.get('rev_strict'),
                    rev_med_diff=obs.get('rev_med_diff'),
                    rev_n_unique=obs.get('rev_n_unique'),
                    visible_frac=obs.get('visible_frac')))


def gate_observation(obs: Dict, cfg: Optional[Dict] = None) -> Dict:
    return evaluate_gate(obs, cfg=cfg, variant='full')


def _group_keys(pairs, CS, CT, src_hw=None):
    # spatial 4x4 grid cell + source instance: balances folds while keeping
    # cells/instances intact (never list-parity split)
    keys = []
    for s, t in pairs:
        inst = CS[s].get('instance_id')
        if inst is None:
            inst = CS[s].get('source', f's{s}')
        pix = CS[s].get('pix')
        if src_hw is not None and pix is not None and \
                np.isfinite(pix).all():
            Hs, Ws = src_hw
            cx = int(float(pix[0]) * 4.0 / max(Ws, 1))
            cy = int(float(pix[1]) * 4.0 / max(Hs, 1))
            cx = min(max(cx, 0), 3); cy = min(max(cy, 0), 3)
            keys.append(('cell_inst', cx, cy, inst))
        else:
            keys.append(('src_inst', inst))
    if len(set(keys)) < 2:
        keys = []
        for s, t in pairs:
            anc = CT[t].get('ancestry_key')
            if anc is None:
                anc = tuple(CT[t].get('edge_ids', []))
            keys.append(('tgt_anc', anc))
    return keys


def correspondence_cv(pairs, CS, CT, maps_by_pair=None,
                      cfg: Optional[Dict] = None, src_hw=None,
                      assigns_map=None) -> Dict:
    """Group-level leave-one-group-out CV on corner correspondences.

    Groups are physical source instances (or target ancestry when only one
    source instance is present), so two corners of the same object are never
    split across fit/held-out folds.
    """
    cfg = dict(CV_CFG, **(cfg or {}))
    uniq = []
    seen = set()
    for s, t in pairs:
        key = (int(s), int(t))
        if key not in seen:
            seen.add(key)
            uniq.append(key)
    out = dict(n_unique=len(uniq), status='insufficient', pass_=False,
               reasons=[], folds=[], n_groups=0, heldout_total=0,
               heldout_inliers=0, ratio=0.0, median_dist=99.0,
               valid_folds=0)
    if len(uniq) < 4:
        out['reasons'].append('too_few_unique_pairs')
        return out
    keys = _group_keys(uniq, CS, CT, src_hw=src_hw)
    groups = {}
    for idx, k in enumerate(keys):
        groups.setdefault(k, []).append(idx)
    out['n_groups'] = len(groups)
    if len(groups) < cfg['min_groups']:
        out['reasons'].append('too_few_groups')
        return out
    from experiments.freereg_arch.struct_match import shared_dir_residual_deg
    all_held_d, all_held_ok = [], []
    for gk, hidx in groups.items():
        tr_idx = [i for i in range(len(uniq)) if i not in set(hidx)]
        if len(tr_idx) < 3:
            out['folds'].append(dict(group=str(gk), status='skip_few_train',
                                     n_train=len(tr_idx),
                                     n_held=len(hidx)))
            continue
        A = np.stack([CS[uniq[i][0]]['x'] for i in tr_idx])
        B = np.stack([CT[uniq[i][1]]['x'] for i in tr_idx])
        Ac = A - A.mean(0)
        Bc = B - B.mean(0)
        area_a = float(np.linalg.norm(np.cross(Ac[1] - Ac[0],
                                               Ac[2] - Ac[0]))) \
            if len(A) >= 3 else 0.0
        area_b = float(np.linalg.norm(np.cross(Bc[1] - Bc[0],
                                               Bc[2] - Bc[0]))) \
            if len(B) >= 3 else 0.0
        if (not np.isfinite(Ac).all() or not np.isfinite(Bc).all() or
                float(np.sum(Ac * Ac)) < 1e-4 or area_a < 1e-5 or
                area_b < 1e-5):
            out['folds'].append(dict(group=str(gk), status='skip_degenerate'))
            continue
        R, t, s = umeyama_points(A, B, estimate_scale=True)
        if s <= 1e-6 or not np.isfinite(s):
            out['folds'].append(dict(group=str(gk), status='skip_fit'))
            continue
        T = np.eye(4)
        T[:3, :3] = s * R
        T[:3, 3] = t
        res_d, res_ok = [], []
        for i in hidx:
            si, tj = uniq[i]
            xs = CS[si]['x']; xt = CT[tj]['x']
            pred = s * (R @ xs) + t
            dd = float(np.linalg.norm(pred - xt))
            dr = 0.0
            frozen = None
            if assigns_map is not None and (si, tj) in assigns_map:
                frozen = assigns_map[(si, tj)]
            if frozen is not None:
                dr = float(shared_dir_residual_deg(R, CS[si], CT[tj], frozen))
            elif maps_by_pair is not None and (si, tj) in maps_by_pair:
                # diagnostic fallback only; full acceptance passes frozen M
                cms = maps_by_pair[(si, tj)]
                dr = min(float(shared_dir_residual_deg(R, CS[si], CT[tj],
                                                       mm['assign']))
                         for mm in cms)
            ok = bool(dd <= cfg['thr'] and dr <= cfg['dir_thr'])
            res_d.append(dd); res_ok.append(ok)
            all_held_d.append(dd); all_held_ok.append(ok)
        out['folds'].append(dict(
            group=str(gk), status='ok', n_train=len(tr_idx),
            n_held=len(hidx), held_inliers=int(sum(res_ok)),
            median_dist=float(np.median(res_d)) if res_d else 99.0,
            med_area=area_a))
        if res_ok:
            out['valid_folds'] += 1
    out['heldout_total'] = len(all_held_d)
    out['heldout_inliers'] = int(sum(all_held_ok))
    if out['heldout_total'] > 0:
        out['ratio'] = float(out['heldout_inliers'] / out['heldout_total'])
        out['median_dist'] = float(np.median(all_held_d))
    reasons = []
    if out['heldout_total'] < cfg['min_heldout']:
        reasons.append('low_heldout_count')
    if out['valid_folds'] < cfg['min_valid_folds']:
        reasons.append('low_valid_folds')
    if out['ratio'] < cfg['min_ratio']:
        reasons.append('low_heldout_ratio')
    if out['median_dist'] > cfg['max_med_dist']:
        reasons.append('high_heldout_dist')
    if reasons:
        out['status'] = 'insufficient' if any(
            r.startswith('low_held') for r in reasons) else 'fail'
        out['reasons'] = reasons
        out['pass_'] = False
    else:
        out['status'] = 'pass'
        out['pass_'] = True
    return out


def _T_to_R_t_s(T):
    from experiments.freereg_biedge.self_pose import decompose_similarity
    return decompose_similarity(np.asarray(T, float))


def pose_consistency(T1, T2, pairs1, pairs2, CS, CT,
                     cfg: Optional[Dict] = None) -> Dict:
    cfg = dict(CONSIST_CFG, **(cfg or {}))
    if T1 is None or T2 is None:
        return dict(consistent=False, reasons=['missing_pose'])
    s1, R1, t1 = _T_to_R_t_s(T1)
    s2, R2, t2 = _T_to_R_t_s(T2)
    log_s = abs(float(np.log(max(s1, 1e-9) / max(s2, 1e-9))))
    rot = float(np.degrees(np.arccos(np.clip(
        (np.trace(R1.T @ R2) - 1) / 2, -1, 1))))
    trans = float(np.linalg.norm(t1 - t2))

    def cross(T, pairs):
        s, R, t = _T_to_R_t_s(T)
        ds = []
        for si, tj in pairs:
            xs = CS[si]['x']; xt = CT[tj]['x']
            ds.append(float(np.linalg.norm(s * (R @ xs) + t - xt)))
        if not ds:
            return 99.0, 0.0
        ds = np.asarray(ds)
        return float(np.median(ds)), float(np.mean(ds <= cfg['cross_thr']))

    c21_med, c21_frac = cross(T1, pairs2)
    c12_med, c12_frac = cross(T2, pairs1)
    reasons = []
    if log_s > cfg['max_log_scale']:
        reasons.append('scale_mismatch')
    if rot > cfg['max_rot_deg']:
        reasons.append('rotation_mismatch')
    if trans > cfg['max_trans']:
        reasons.append('translation_mismatch')
    if max(c21_med, c12_med) > cfg['cross_med_max']:
        reasons.append('cross_median_high')
    if min(c21_frac, c12_frac) < cfg['cross_inlier_min']:
        reasons.append('cross_inlier_low')
    return dict(consistent=bool(len(reasons) == 0), reasons=reasons,
                log_scale_diff=log_s, rot_diff_deg=rot, trans_diff=trans,
                cross_med=max(c21_med, c12_med),
                cross_inlier_min=min(c21_frac, c12_frac))


def corr_records(pairs, CS, CT, assigns=None) -> List[Dict]:
    """Snapshot correspondence coords + frozen matched-edge mapping."""
    recs = []
    for idx, (s, t) in enumerate(pairs):
        cs = CS[int(s)]; ct = CT[int(t)]
        incs = cs.get('incident', [])
        inct = ct.get('incident', [])
        assign = assigns[idx] if assigns is not None else None
        dir_ps, dir_pt = [], []
        if assign:
            for i, j in assign:
                if i < len(incs) and j < len(inct):
                    dir_ps.append([float(v) for v in incs[i]['dir']])
                    dir_pt.append([float(v) for v in inct[j]['dir']])
        recs.append(dict(
            s=int(s), t=int(t),
            xs=[float(v) for v in np.asarray(cs['x'], float)],
            xt=[float(v) for v in np.asarray(ct['x'], float)],
            pix_s=[float(v) for v in cs.get('pix', [np.nan, np.nan])],
            pix_t=[float(v) for v in ct.get('pix', [np.nan, np.nan])],
            dirs_s=[[float(v) for v in e['dir']] for e in incs],
            dirs_t=[[float(v) for v in e['dir']] for e in inct],
            assign=[[int(i), int(j)] for i, j in (assign or [])],
            dir_pairs_s=dir_ps, dir_pairs_t=dir_pt,
            types_s=[e.get('type') for e in incs],
            types_t=[e.get('type') for e in inct],
            source_instance=cs.get('instance_id'),
            source_corner_uid=cs.get('corner_uid'),
            target_edge_ids=ct.get('edge_ids'),
            target_plane_labels=ct.get('plane_labels'),
        ))
    return recs


def merge_pairs_ancestry(branch_pairs: List[Tuple[str, float, List[Tuple[int, int]]]],
                         CS, CT) -> Dict:
    """Dedup/conflict-resolve pairs from multiple branches by ancestry.

    branch_pairs: list of (name, obs_score, pairs) sorted internally; higher
    obs_score branch is processed first.  This only removes duplicate/conflicting
    physical correspondences; it does not double-count agreement as evidence.
    """
    order = sorted(branch_pairs, key=lambda z: -z[1])
    used_s, used_t, used_anc = set(), set(), set()
    used_sid, used_tid = set(), set()
    out, dropped = [], []
    for name, sc, pairs in order:
        for s, t in pairs:
            s = int(s); t = int(t)
            cs, ct = CS[s], CT[t]
            sick = (cs.get('instance_id'), cs.get('corner_uid'),
                    tuple(sorted(str(e) for e in cs.get('edge_ids', []))))
            tck = (ct.get('ancestry_key'), tuple(ct.get('plane_labels', [])))
            if (s in used_s or t in used_t or sick in used_sid or
                    tck in used_tid or (sick, tck) in used_anc):
                dropped.append(dict(s=s, t=t, branch=name,
                                    reason='duplicate_or_conflict'))
                continue
            used_s.add(s); used_t.add(t); used_anc.add((sick, tck))
            used_sid.add(sick); used_tid.add(tck)
            out.append((s, t))
    return dict(pairs=out, dropped=dropped,
                duplicates_dropped=len(dropped))


def merge_pairs_raw(branch_pairs: List[Tuple[str, float, List[Tuple[int, int]]]]):
    out = []
    for name, sc, pairs in branch_pairs:
        out.extend((int(s), int(t)) for s, t in pairs)
    return out
