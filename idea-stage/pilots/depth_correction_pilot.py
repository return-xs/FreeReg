"""Pilot: test whether test-time per-region depth correction can fix remaining failures.

Three variants, all estimated from the original matches and an initial pose (no GT):
  smooth   - robust quadratic log-depth field over image coordinates
  global   - single robust log-depth shift
  direct   - replace matched source points by target-implied points (one ICP-like step)
Ground truth is used only for evaluation, never for the correction.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from config import gen_config
from freereg_anchor import benchmark
from pipeline.gen_eval import pipeline_eval
from pipeline.gen_match import pipeline_match
from freereg_geometry_fusion.pilot import RGB, DEPTH, feature_path, select_pairs
from freereg_scale_prune.scale_prune import prune_edges
from utils.r_eval import compute_T_err

ROOT = Path(__file__).resolve().parents[2]
STAGES = {
    ('3dmatch', 'development'): 'output/freereg_da3/dev-3dmatch',
    ('kitti', 'development'): 'output/freereg_da3/dev-kitti',
    ('scannet', 'development'): 'output/freereg_da3/dev-scannet',
    ('3dmatch', 'confirmation'): 'output/freereg_da3/confirmation-3dmatch',
    ('kitti', 'confirmation'): 'output/freereg_da3/confirmation-kitti',
    ('scannet', 'confirmation'): 'output/freereg_da3/confirmation-scannet',
}


def design(uv, wh, deg=2):
    u = uv[:, 0] / wh[0]
    v = uv[:, 1] / wh[1]
    cols = [np.ones_like(u)]
    for d in range(1, deg + 1):
        for k in range(d + 1):
            cols.append(u ** (d - k) * v ** k)
    return np.stack(cols, 1)


def robust_fit(A, t, iters=4):
    w = np.ones(len(t))
    coef = None
    for _ in range(iters):
        coef, *_ = np.linalg.lstsq(A * w[:, None], t * w, rcond=None)
        r = np.abs(A @ coef - t)
        s = 1.4826 * np.median(r) + 1e-6
        w = 1.0 / np.maximum(1.0, r / (1.5 * s))
    return coef


def solve(cfg, s, t, pps, src_xyz):
    base = pipeline_match(cfg, RGB, DEPTH, 'se3', [1, 1])
    _, T = base.processor.run(src_xyz, t['dpt_kpts_xyz'],
                              np.ascontiguousarray(pps, dtype=np.int32), base.scaling)
    return T


def run_pair(cfg, stage, pair, sc):
    s, t = (torch.load(feature_path(stage, None, pair, f), map_location='cpu')
            for f in (pair.query, pair.target))
    for item, frame in ((s, pair.query), (t, pair.target)):
        item['to_fn'] = str(feature_path(stage, None, pair, frame))
    base = pipeline_match(cfg, RGB, DEPTH, 'se3', [1, 1])
    sf, tf = base.feature_pca_and_aggregate(s, t, pair.query, pair.target)
    fused = [base.feature_merge_on_kpts(sf, s, 'rgb'),
             base.feature_merge_on_kpts(tf, t, 'dpt')]
    pps = base.feature_match(s, t, *fused)
    suffix = '.dense.depth.png' if cfg.meta.densify else '.depth.png'
    for item, frame, side, label in ((s, pair.query, 'rgb', '.color.gtd.png'),
                                     (t, pair.target, 'dpt', '.depth.gtd.png')):
        fn = pair.path(frame, label)
        item[side + '_gtd'] = benchmark.read_depth(
            fn if fn.is_file() else pair.path(frame, suffix), cfg.meta.dpt_scale)
    gt = benchmark.ground_truth(pair, cfg)
    T0 = solve(cfg, s, t, pps, s['rgb_kpts_xyz'])
    q = s['rgb_kpts_xyz'][pps[:, 0]].astype(np.float64)
    p = t['dpt_kpts_xyz'][pps[:, 1]].astype(np.float64)
    res = np.linalg.norm(q @ T0[:3, :3].T + T0[:3, 3] - p, axis=1)
    m = res < np.percentile(res, 60)
    qstar = (p[m] - T0[:3, 3]) @ T0[:3, :3]
    a, d = qstar[:, 2], q[m, 2]
    ok = (a > 0.05) & (d > 0.05)
    if ok.sum() < 15:
        return None
    tlog = np.log(a[ok] / d[ok])
    beta = np.median(tlog)
    keep = np.abs(tlog - beta) < 0.25
    if keep.sum() < 15:
        return None
    uv = s['rgb_kpts_uv'][pps[m, 0]][ok][keep]
    coef = robust_fit(design(uv, cfg.meta.rgb_size), tlog[ok][keep] - beta)
    field = np.clip(beta + design(s['rgb_kpts_uv'], cfg.meta.rgb_size) @ coef, -0.4, 0.4)
    src_smooth = s['rgb_kpts_xyz'] * np.exp(field)[:, None]
    src_global = s['rgb_kpts_xyz'] * np.exp(beta)
    src_direct = s['rgb_kpts_xyz'].copy()
    idx = np.where(m)[0][ok][keep]
    src_direct[pps[idx, 0]] = qstar[ok][keep]
    results = {}
    for name, src, edge in (('base', s['rgb_kpts_xyz'], pps),
                            ('smooth', src_smooth, pps),
                            ('global', src_global, pps),
                            ('direct', src_direct, pps)):
        T = solve(cfg, s, t, edge, src)
        aa, bb = sc.eval_pair('rgb', 'dpt', s, t, edge)
        true = int(np.count_nonzero(
            np.linalg.norm(aa @ gt[:3, :3].T + gt[:3, 3] - bb, axis=1) < cfg.eval.ir.thres))
        ir = true / len(aa) if len(aa) else 0.
        rre, rte = map(float, compute_T_err(gt, T))
        results[name] = dict(ir=ir, rr=bool(rre < cfg.eval.rr.r_thres and rte < cfg.eval.rr.t_thres),
                             rre=rre, rte=rte, anchors=int(keep.sum()))
    kept, _, _ = prune_edges(pps, src_smooth, t['dpt_kpts_xyz'], tau=0.3, seed=2929)
    T = solve(cfg, s, t, kept, src_smooth)
    aa, bb = sc.eval_pair('rgb', 'dpt', s, t, kept)
    true = int(np.count_nonzero(
        np.linalg.norm(aa @ gt[:3, :3].T + gt[:3, 3] - bb, axis=1) < cfg.eval.ir.thres))
    rre, rte = map(float, compute_T_err(gt, T))
    results['smooth+prune03'] = dict(ir=true / len(aa) if len(aa) else 0.,
                                     rr=bool(rre < cfg.eval.rr.r_thres and rte < cfg.eval.rr.t_thres),
                                     rre=rre, rte=rte, anchors=int(keep.sum()))
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--split', choices=['development', 'confirmation'], default='development')
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    all_rows = {}
    for ds in ['3dmatch', 'kitti', 'scannet']:
        cfg = gen_config(str(ROOT / 'config' / (ds + '.yaml')))
        stage = ROOT / STAGES[(ds, args.split)]
        sc = pipeline_eval(cfg, [RGB, DEPTH, [1, 1], 'se3'])
        rows = []
        for pair in select_pairs(cfg, args.split):
            r = run_pair(cfg, stage, pair, sc)
            if r:
                rows.append(dict(pair=pair.key, **r))
        all_rows[ds] = rows
        print(ds, {k: {m: round(float(np.mean([x[k][m] for x in rows])), 4)
                       for m in ('ir', 'rr', 'rre', 'rte')}
                   for k in ('base', 'smooth', 'global', 'direct')} if rows else 'none')
    (args.out / 'pilot.json').write_text(json.dumps(all_rows, indent=1) + '\n')


if __name__ == '__main__':
    main()
