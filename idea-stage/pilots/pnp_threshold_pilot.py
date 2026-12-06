"""Threshold-sensitivity pilot for the fused PnP solve.

Compares fixed-threshold RANSAC at 20/10/5 px with a hierarchical solve that
keeps the 20 px basin and re-refines with tighter inliers, and with a robust
soft-L1 refinement. All variants see the same correspondences and intrinsics;
ground truth is used only for scoring.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from config import gen_config
from freereg_anchor import benchmark
from freereg_da3.pose_fix import enable as enable_pose_fix, valid_pose
from freereg_geometry_fusion.pilot import select_pairs
from freereg_matchanything.edges import build_fused
from freereg_pnp_hier.solve import solve_hier, solve_robust, reproj_errors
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


def solve_fixed(uv, X, K, thresh, iters=4000):
    if len(uv) < 6:
        return None, dict(ok=False, error='too_few')
    cv2.setRNGSeed(0)
    ok, rv, tv, inl = cv2.solvePnPRansac(
        X, uv, K, None, iterationsCount=int(iters), reprojectionError=float(thresh),
        confidence=0.999, flags=cv2.SOLVEPNP_EPNP)
    if not ok or inl is None or len(inl) < 6:
        return None, dict(ok=False, error='pnp_failed')
    inl = inl.ravel()
    rv, tv = cv2.solvePnPRefineLM(X[inl], uv[inl], K, None, rv, tv)
    R, _ = cv2.Rodrigues(rv)
    T_ts = np.eye(4)
    T_ts[:3, :3] = R
    T_ts[:3, 3] = tv.ravel()
    err = reproj_errors(uv, X, K, rv, tv)
    return np.linalg.inv(T_ts), dict(ok=True, inliers=int(len(inl)),
                                    median_reproj=float(np.median(err)))


def score(T, gt, cfg):
    if T is None or not valid_pose(T):
        return dict(rr=False, rre=float('nan'), rte=float('nan'))
    rre, rte = compute_T_err(gt, T)
    return dict(rr=bool(rre < cfg.eval.rr.r_thres and rte < cfg.eval.rr.t_thres),
                rre=float(rre), rte=float(rte))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--split', choices=['development', 'confirmation'], required=True)
    ap.add_argument('--matches', type=Path, required=True)
    ap.add_argument('--geometry', choices=['da3', 'measured'], default='measured')
    ap.add_argument('--cap', type=int, default=500)
    ap.add_argument('--conf', type=float, default=0.05)
    ap.add_argument('--iters', type=int, default=4000)
    ap.add_argument('--only', default=None, help='dataset:query:target, e.g. 3dmatch:13:18')
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    enable_pose_fix()
    out = {}
    for ds in ('3dmatch', 'kitti', 'scannet'):
        cfg = gen_config(str(ROOT / 'config' / (ds + '.yaml')))
        stage = ROOT / STAGES[(ds, args.split)]
        pairs = select_pairs(cfg, args.split)
        rows = []
        for idx, pair in enumerate(pairs):
            if args.only and args.only != f'{ds}:{pair.key[1]}:{pair.key[2]}':
                continue
            e = build_fused(cfg, stage, pair, idx, args.matches, ds,
                            cap=args.cap, conf_th=args.conf, geometry=args.geometry)
            U, X = e['U'], e['X']
            K = np.asarray(cfg.meta.rgb_intrinsic, np.float64)
            gt = benchmark.ground_truth(pair, cfg)
            variants = {}
            for t in (20.0, 10.0, 5.0):
                T, info = solve_fixed(U, X, K, t, args.iters)
                variants[f'fixed{int(t)}'] = dict(info=info, **score(T, gt, cfg))
            for name, stages in (('hier20105', (20.0, 10.0, 5.0)),
                                 ('hier2010', (20.0, 10.0)),
                                 ('hier201052', (20.0, 10.0, 5.0, 2.0)),
                                 ('hier2015105', (20.0, 15.0, 10.0, 5.0))):
                T, info = solve_hier(U, X, K, stages=stages, iters=args.iters)
                variants[name] = dict(info=info, **score(T, gt, cfg))
            T, info = solve_hier(U, X, K, stages=(20.0, 10.0, 5.0), iters=2000)
            variants['hier20105_i2k'] = dict(info=info, **score(T, gt, cfg))
            T, info = solve_robust(U, X, K, base_thresh=20.0, iters=args.iters, f_scale=10.0)
            variants['robust_lm'] = dict(info=info, **score(T, gt, cfg))
            rows.append(dict(pair=list(pair.key), n_fr=e['n_fr'], n_ma=e['n_ma'],
                             variants=variants))
            print('%-8s %-28s nFR %3d nMA %3d  ' % (ds, str(pair.key), e['n_fr'], e['n_ma']) +
                  '  '.join('%s:%s' % (k, 'OK' if v['rr'] else 'xx') for k, v in variants.items()),
                  flush=True)
        out[ds] = rows
    args.out.write_text(json.dumps(out, indent=1) + '\n')


if __name__ == '__main__':
    main()
