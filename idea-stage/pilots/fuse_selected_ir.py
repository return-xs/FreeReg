"""Inlier ratio of the edges actually selected by the weighted fusion.

The weighted RANSAC has no single retained-edge set; we report the inlier ratio
of the union edges whose reprojection error under the final pose is below 5 px,
using the same evaluation-depth definition as the arm scoring.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from config import gen_config
from freereg_anchor import benchmark
from freereg_da3.pose_fix import enable as enable_pose_fix
from freereg_fuse2match.fuse import (build_weights, cross_source_support,
                                     weighted_ransac)
from freereg_geometry_fusion.pilot import select_pairs
from freereg_matchanything.edges import build_fused
from freereg_pnp_hier.solve import refine_stages, reproj_errors

ROOT = Path(__file__).resolve().parents[2]
STAGES = {
    ('3dmatch', 'development'): 'output/freereg_da3/dev-3dmatch',
    ('kitti', 'development'): 'output/freereg_da3/dev-kitti',
    ('scannet', 'development'): 'output/freereg_da3/dev-scannet',
    ('3dmatch', 'confirmation'): 'output/freereg_da3/confirmation-3dmatch',
    ('kitti', 'confirmation'): 'output/freereg_da3/confirmation-kitti',
    ('scannet', 'confirmation'): 'output/freereg_da3/confirmation-scannet',
    ('3dmatch', 'novel'): 'output/freereg_da3/strict-novel-3dmatch',
    ('kitti', 'novel'): 'output/freereg_da3/novel-kitti',
    ('scannet', 'novel'): 'output/freereg_da3/strict-novel-scannet',
    ('3dmatch', 'tune'): 'output/freereg_da3/tune-3dmatch',
    ('kitti', 'tune'): 'output/freereg_da3/tune-kitti',
    ('scannet', 'tune'): 'output/freereg_da3/strict-tune-scannet',
    ('3dmatch', 'holdout'): 'output/freereg_da3/holdout-3dmatch',
    ('kitti', 'holdout'): 'output/freereg_da3/holdout-kitti',
    ('scannet', 'holdout'): 'output/freereg_da3/strict-holdout-scannet',
}


def backproject(uv, z, K):
    return np.stack([(uv[:, 0] - K[0, 2]) / K[0, 0] * z,
                     (uv[:, 1] - K[1, 2]) / K[1, 1] * z, z], 1)


def eval_ir(idx, U, TU, gs, gtd, Ks, Kt, gt, thres):
    if len(idx) == 0:
        return 0.0, 0, 0
    u = U[idx]; v = TU[idx]
    i0 = np.round(u).astype(int); i1 = np.round(v).astype(int)
    ok = ((i0[:, 0] >= 0) & (i0[:, 0] < gs.shape[1]) & (i0[:, 1] >= 0) & (i0[:, 1] < gs.shape[0]) &
          (i1[:, 0] >= 0) & (i1[:, 0] < gtd.shape[1]) & (i1[:, 1] >= 0) & (i1[:, 1] < gtd.shape[0]))
    zs = np.zeros(len(idx)); zt = np.zeros(len(idx))
    zs[ok] = gs[i0[ok, 1], i0[ok, 0]]
    zt[ok] = gtd[i1[ok, 1], i1[ok, 0]]
    ev = (zs > 0) & (zt > 0)
    if not ev.any():
        return 0.0, 0, 0
    Xs = backproject(u[ev], zs[ev], Ks)
    Xt = backproject(v[ev], zt[ev], Kt)
    Xs_t = Xs @ gt[:3, :3].T + gt[:3, 3]
    true = int((np.linalg.norm(Xs_t - Xt, axis=1) < thres).sum())
    return true / float(ev.sum()), true, int(ev.sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--split', choices=['development', 'confirmation', 'novel', 'tune', 'holdout'], required=True)
    ap.add_argument('--matches', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    enable_pose_fix()
    out = {}
    for ds in ('3dmatch', 'kitti', 'scannet'):
        cfg = gen_config(str(ROOT / 'config' / (ds + '.yaml')))
        stage = ROOT / STAGES[(ds, args.split)]
        rows = []
        for idx, pair in enumerate(select_pairs(cfg, args.split)):
            e = build_fused(cfg, stage, pair, idx, args.matches, ds,
                            cap=500, conf_th=0.05, geometry='measured')
            K = np.asarray(cfg.meta.rgb_intrinsic, np.float64)
            gt = benchmark.ground_truth(pair, cfg)
            support = cross_source_support(e['su'], e['tu'], e['u0'], e['u1'],
                                           r_src=12.0, r_tgt=15.0)
            uv, tu, w, src = build_weights(e['su'], e['tu'], e['u0'], e['u1'],
                                           e['conf'], support)
            raw, info = weighted_ransac(uv, e['X'], K, w, thresh=20.0, iters=2000, seed=0)
            if raw is None:
                rows.append(dict(pair=list(pair.key), ok=False))
                continue
            rv, tv, info2 = refine_stages(uv, e['X'], K, raw[0], raw[1], stages=(10.0, 5.0))
            err = reproj_errors(uv, e['X'], K, rv, tv)
            sel = np.where(err < 5.0)[0]
            Ks = np.asarray(cfg.meta.rgb_intrinsic, np.float64)
            Kt = np.asarray(cfg.meta.dpt_intrinsic, np.float64)
            suffix = '.dense.depth.png' if cfg.meta.densify else '.depth.png'
            sfn = pair.path(pair.query, '.color.gtd.png')
            if not sfn.is_file():
                sfn = pair.path(pair.query, suffix)
            tfn = pair.path(pair.target, '.depth.gtd.png')
            if not tfn.is_file():
                tfn = pair.path(pair.target, suffix)
            gs = benchmark.read_depth(sfn, cfg.meta.dpt_scale)
            gtd = benchmark.read_depth(tfn, cfg.meta.dpt_scale)
            ir, true, nev = eval_ir(sel, e['U'], e['TU'], gs, gtd, Ks, Kt,
                                    gt, cfg.eval.ir.thres)
            rows.append(dict(pair=list(pair.key), ok=True, n_pool=len(uv),
                             n_sel=len(sel), sel_frac=len(sel) / float(len(uv)),
                             ir=ir, true=true, eval=nev))
            print('%-8s %-28s pool %4d sel %4d (%.2f) IR %.3f true %d/%d' %
                  (ds, str(pair.key), len(uv), len(sel), len(sel) / float(len(uv)),
                   ir, true, nev), flush=True)
        out[ds] = rows
    args.out.write_text(json.dumps(out, indent=1) + '\n')


if __name__ == '__main__':
    main()
