"""Diagnostic for user idea: localize similar structural regions from field matches.

Uses the existing SwapView-3L kernel per-query responses; does not change D4/D5
scores.  Reports:
  - response-weighted similarity-region centroid/covariance in image UV,
  - top continuous local-maxima regions (no hard threshold),
  - soft-correspondence location samples / provenance counts,
  - optional weighted Umeyama pose from soft correspondence positions (diagnostic).
No training/GT in scoring; GT only used by run script for offline evaluation.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial.transform import Rotation as Rot

ROOT = Path('/home/data/return/paper_exam/FreeReg')
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from experiments.freereg_swapview.swapview_common import load_manifest
from experiments.freereg_biedge.baseline_fixes import umeyama_points
from experiments.freereg_swapview_3l import swap3l_common as S


def _region_summary(uv, p, H, W, stride, top_k=3):
    """uv: query coarse pixel coords; p: normalized response probabilities."""
    if len(uv) == 0 or not np.isfinite(p).all() or p.sum() <= 0:
        return dict(valid=False)
    p = p / p.sum()
    mean = (p[:, None] * uv).sum(0)
    d = uv - mean[None]
    cov = (p[:, None, None] * d[:, :, None] * d[:, None, :]).sum(0)
    ev = np.linalg.eigvalsh(cov)
    # coarse response map, mean response per occupied cell (continuous, no threshold)
    nH = (int(H) + int(stride) - 1) // int(stride)
    nW = (int(W) + int(stride) - 1) // int(stride)
    gx = np.clip(np.rint(uv[:, 0] / stride).astype(int), 0, nW - 1)
    gy = np.clip(np.rint(uv[:, 1] / stride).astype(int), 0, nH - 1)
    num = np.zeros((nH, nW), np.float64); cnt = np.zeros((nH, nW), np.float64)
    np.add.at(num, (gy, gx), p)
    np.add.at(cnt, (gy, gx), 1.0)
    mean_map = np.where(cnt > 0, num / np.maximum(cnt, 1.0), 0.0)
    sm = ndi.gaussian_filter(mean_map, sigma=1.0, mode='nearest') if mean_map.size else mean_map
    # local maxima ordering; no threshold, no candidate-dependent normalization
    mx = ndi.maximum_filter(sm, size=3, mode='nearest')
    cand = np.argwhere((sm == mx) & (sm > 0))
    vals = sm[cand[:, 0], cand[:, 1]] if len(cand) else np.zeros(0)
    order = np.argsort(-vals)[:int(top_k)] if len(vals) else []
    peaks = []
    for oi in order:
        yy, xx = cand[int(oi)]
        peaks.append(dict(grid_xy=[int(xx), int(yy)],
                          pixel_uv=[float(xx * stride), float(yy * stride)],
                          mean_response=float(vals[int(oi)])))
    return dict(
        valid=True,
        n_weighted_support=float(1.0 / max(float(np.sum(p * p)), 1e-12)),
        centroid_uv=[float(mean[0]), float(mean[1])],
        cov_uv=[[float(cov[0, 0]), float(cov[0, 1])],
                [float(cov[1, 0]), float(cov[1, 1])]],
        std_uv=[float(np.sqrt(max(ev[0], 0.0))),
                float(np.sqrt(max(ev[1], 0.0)))],
        concentration=float(np.sum(p * p)),
        peaks=peaks,
        map_shape=[int(nH), int(nW)],
    )


def srcview_region_diagnostic(engine, T, regime='search', top_k=3):
    T = np.asarray(T, np.float64)
    obs_swap = engine._swapped_target_in_source(T)
    query = engine.queries_s[regime]
    det = S.kernel_nearest_details(query, obs_swap, S.REGIMES[regime])
    j = det['j']; resp = det['response']
    if len(query['X']) == 0 or len(obs_swap['X']) == 0 or len(j) == 0 or np.any(j < 0):
        return dict(view='srcview', regime=regime, logL=float(det['logL']),
                    n_query=int(len(query['X'])), swap_points=int(len(obs_swap['X'])),
                    swap_pid_valid_frac=0.0, n_response_nonzero=0,
                    region=dict(valid=False), soft_pose=dict(valid=False),
                    diagnostics=dict(empty_or_invalid=True))
    uv_q = np.asarray(query['UV'], np.float64)
    target_uv = np.asarray(obs_swap.get('UV', np.full((len(obs_swap['X']), 2), np.nan)), np.float64)[j] if len(obs_swap['X']) else np.full((len(query['X']), 2), np.nan)
    pid = np.asarray(obs_swap.get('pid', np.full(len(obs_swap['X']), -1)), np.int64)[j] if len(obs_swap['X']) else np.full(len(query['X']), -1)
    p = np.where(np.isfinite(resp), np.maximum(resp, 0.0), 0.0)
    p = p / p.sum() if p.sum() > 0 else p
    summary = _region_summary(uv_q, p, engine.H, engine.W, engine.stride, top_k=top_k)
    # optional soft-correspondence pose (diagnostic only)
    pose = dict(valid=False)
    ok = (pid >= 0) & np.isfinite(resp) & (resp > 0)
    if ok.sum() >= 4 and np.sum(resp[ok] * resp[ok]) > 0:
        A = np.asarray(query['X'], float)[ok]
        B = np.asarray(engine.Q, float)[pid[ok]]
        try:
            R, t, sc = umeyama_points(A, B, estimate_scale=False, w=resp[ok])
            T_est = np.eye(4); T_est[:3, :3] = R; T_est[:3, 3] = t
            pose = dict(valid=True, T_est=T_est.tolist(), n_pairs=int(ok.sum()),
                        response_sum=float(resp[ok].sum()),
                        T_est_weighted_rmse=float(np.sqrt(
                            np.average(np.sum((B - (A @ R.T + t)) ** 2, axis=1), weights=resp[ok]))))
        except Exception as e:
            pose = dict(valid=False, error=str(e))
    return dict(
        view='srcview', regime=regime, logL=float(det['logL']),
        n_query=int(len(query['X'])), swap_points=int(len(obs_swap['X'])),
        swap_pid_valid_frac=float((np.asarray(obs_swap.get('pid', [])) >= 0).mean())
        if len(obs_swap.get('pid', [])) else 0.0,
        n_response_nonzero=int(np.sum(resp > 0)),
        region=summary, soft_pose=pose,
        diagnostics=dict(query_uv_valid=float(np.isfinite(uv_q).all(axis=1).mean()),
                         target_uv_valid=float(np.isfinite(target_uv).all(axis=1).mean())),
    )


def tgtview_region_diagnostic(engine, T, regime='search', top_k=3):
    T = np.asarray(T, np.float64)
    obs_swap = engine._swapped_source_in_target(T)
    query = engine.queries_t[regime]
    det = S.kernel_nearest_details(query, obs_swap, S.REGIMES[regime])
    j = det['j']; resp = det['response']
    if len(query['X']) == 0 or len(obs_swap['X']) == 0 or len(j) == 0 or np.any(j < 0):
        return dict(view='tgtview', regime=regime, logL=float(det['logL']),
                    n_query=int(len(query['X'])), swap_points=int(len(obs_swap['X'])),
                    swap_pid_valid_frac=0.0, n_response_nonzero=0,
                    region=dict(valid=False), soft_pose=dict(valid=False),
                    diagnostics=dict(empty_or_invalid=True))
    uv_q = np.asarray(query['UV'], np.float64)
    pid = np.asarray(obs_swap.get('pid', np.full(len(obs_swap['X']), -1)), np.int64)[j]
    p = np.where(np.isfinite(resp), np.maximum(resp, 0.0), 0.0)
    p = p / p.sum() if p.sum() > 0 else p
    summary = _region_summary(uv_q, p, engine.H, engine.W, engine.stride, top_k=top_k)
    pose = dict(valid=False)
    ok = (pid >= 0) & np.isfinite(resp) & (resp > 0)
    if ok.sum() >= 4 and np.sum(resp[ok] * resp[ok]) > 0:
        # source C_s[pid] -> target query point gives T_s2t directly
        A = np.asarray(engine.C_s, float)[pid[ok]]
        B = np.asarray(query['X'], float)[ok]
        try:
            R, t, sc = umeyama_points(A, B, estimate_scale=False, w=resp[ok])
            T_est = np.eye(4); T_est[:3, :3] = R; T_est[:3, 3] = t
            pose = dict(valid=True, T_est=T_est.tolist(), n_pairs=int(ok.sum()),
                        response_sum=float(resp[ok].sum()),
                        T_est_weighted_rmse=float(np.sqrt(
                            np.average(np.sum((B - (A @ R.T + t)) ** 2, axis=1), weights=resp[ok]))))
        except Exception as e:
            pose = dict(valid=False, error=str(e))
    return dict(
        view='tgtview', regime=regime, logL=float(det['logL']),
        n_query=int(len(query['X'])), swap_points=int(len(obs_swap['X'])),
        swap_pid_valid_frac=float((np.asarray(obs_swap.get('pid', [])) >= 0).mean())
        if len(obs_swap.get('pid', [])) else 0.0,
        n_response_nonzero=int(np.sum(resp > 0)),
        region=summary, soft_pose=pose,
        diagnostics=dict(query_uv_valid=float(np.isfinite(uv_q).all(axis=1).mean())),
    )


def _json_default(o):
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, np.generic): return o.item()
    raise TypeError(str(type(o)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='7scenes')
    ap.add_argument('--pair-ids', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--regime', default='search')
    ap.add_argument('--top-k', type=int, default=3)
    a = ap.parse_args()
    man = load_manifest(a.dataset)
    ids = [x.strip() for x in a.pair_ids.split(',') if x.strip()]
    rows = []
    for pid in ids:
        row = man[pid]
        eng = S.Swap3LEngine(row, a.dataset)
        from experiments.freereg_swapview.swapview_common import T_gt_s2t
        T_gt = T_gt_s2t(row)
        T_wrong = T_gt.copy()
        T_wrong[:3, :3] = T_gt[:3, :3] @ Rot.from_euler('y', 15.0, degrees=True).as_matrix()
        T_wrong[:3, 3] = T_gt[:3, 3] + np.array([0.15, 0.0, 0.0])
        rec = dict(pair_id=pid, scene=row['scene'],
                   n_src=eng.obs_s['meta'], n_tgt=eng.obs_t['meta'], T_gt=T_gt.tolist())
        for label, T in (('gt', T_gt), ('wrong', T_wrong)):
            rec[label] = dict(
                srcview=srcview_region_diagnostic(eng, T, a.regime, a.top_k),
                tgtview=tgtview_region_diagnostic(eng, T, a.regime, a.top_k),
            )
        rows.append(rec)
        print('done', pid, flush=True)
    outp = ROOT / a.out; outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(dataset=a.dataset, ids=ids, rows=rows), open(outp, 'w'),
              indent=1, default=_json_default)
    print('saved', outp)


if __name__ == '__main__':
    main()
