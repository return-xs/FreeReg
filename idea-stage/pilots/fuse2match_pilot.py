"""Fuse2Match-style matching-level fusion pilot.

Compares FreeReg-only, a plain union solved with a custom weighted/unweighted
RANSAC, and the reliability-weighted fusion, all followed by the hierarchical
20->10->5 refinement. Ground truth is used only for scoring.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from config import gen_config
from freereg_anchor import benchmark
from freereg_da3.pose_fix import enable as enable_pose_fix, valid_pose
from freereg_fuse2match.fuse import (build_weights, cross_source_support,
                                     fuse_solve)
from freereg_geometry_fusion.pilot import select_pairs
from freereg_matchanything.edges import build_fused
from freereg_pnp_hier.solve import solve_hier, reproj_errors
from utils.r_eval import compute_T_err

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


def score(T, gt, cfg):
    if T is None or not valid_pose(T):
        return dict(rr=False, rre=float('nan'), rte=float('nan'))
    rre, rte = compute_T_err(gt, T)
    return dict(rr=bool(rre < cfg.eval.rr.r_thres and rte < cfg.eval.rr.t_thres),
                rre=float(rre), rte=float(rte))


def pose_score(T, uv, X, K, w, th):
    """Weighted inlier mass of a source->target pose on the given edges."""
    Tts = np.linalg.inv(T)
    rv, _ = cv2.Rodrigues(Tts[:3, :3])
    err = reproj_errors(uv, X, K, rv, Tts[:3, 3])
    keep = err < th
    return float(w[keep].sum()), int(keep.sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--split', choices=['development', 'confirmation', 'novel', 'tune', 'holdout'], required=True)
    ap.add_argument('--matches', type=Path, required=True)
    ap.add_argument('--geometry', choices=['da3', 'measured'], default='measured')
    ap.add_argument('--cap', type=int, default=500)
    ap.add_argument('--conf', type=float, default=0.05)
    ap.add_argument('--iters', type=int, default=2000)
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
                            cap=args.cap, conf_th=args.conf, geometry=args.geometry)
            K = np.asarray(cfg.meta.rgb_intrinsic, np.float64)
            gt = benchmark.ground_truth(pair, cfg)
            v = {}
            T, info = solve_hier(e['su'], e['tx'], K, stages=(20.0, 10.0, 5.0),
                                 iters=args.iters)
            v['fr_hier'] = dict(info=info, **score(T, gt, cfg))
            T_fr = T
            # MA confidence array aligned with the kept MA edges needs the same
            # filtering as build_fused; recompute here for the weights.
            z = np.load(args.matches / f'{ds}-{idx:02d}.npz')
            from PIL import Image
            from freereg_matchanything.edges import unique_by_target_pixels
            d = (np.load(e['t']['zoe_fn']).astype(float) if args.geometry == 'da3'
                 else np.array(Image.open(e['t']['dpt_fn'])).astype(float) / cfg.meta.dpt_scale)
            if args.geometry == 'da3':
                Wt, Ht = cfg.meta.dpt_size
                if d.shape[:2] != (Ht, Wt):
                    import cv2
                    d = cv2.resize(d, (Wt, Ht), interpolation=cv2.INTER_LINEAR)
            else:
                Ht, Wt = d.shape[:2]
            m = z['conf'] >= args.conf
            u0, u1, cc = z['uv0'][m].astype(float), z['uv1'][m].astype(float), z['conf'][m]
            i1 = np.round(u1).astype(int)
            ok = ((i1[:, 0] >= 0) & (i1[:, 0] < Wt) & (i1[:, 1] >= 0) & (i1[:, 1] < Ht))
            u0, u1, cc, i1 = u0[ok], u1[ok], cc[ok], i1[ok]
            zz = d[i1[:, 1], i1[:, 0]]
            good = zz > 0.05
            u0, u1, cc, zz = u0[good], u1[good], cc[good], zz[good]
            sel = unique_by_target_pixels(u1, cc, args.cap)
            cc = cc[sel]
            for name, kw in (('union', dict(weighted=False)),
                             ('fuse_w', dict(weighted=True)),
                             ('fuse_loose', dict(weighted=True, r_src=12.0, r_tgt=15.0)),
                             ('fuse_budget_only', dict(weighted=True, r_src=12.0, r_tgt=15.0,
                                                       bonus=1.0, penalty=1.0)),
                             ('fuse_loose_b15', dict(weighted=True, r_src=12.0, r_tgt=15.0, budget=1.5))):
                T, info = fuse_solve(e['su'], e['tu'], e['tx'], e['u0'], e['u1'],
                                     e['Xma'], cc, K, iters=args.iters,
                                     stages=(10.0, 5.0), **kw)
                v[name] = dict(info=info, **score(T, gt, cfg))
                if name == 'fuse_loose':
                    T_loose = T
            # pose-level arbitration between the FreeReg-only and fused poses,
            # using only weighted reprojection support on the union edges.
            support = cross_source_support(e['su'], e['tu'], e['u0'], e['u1'],
                                           r_src=12.0, r_tgt=15.0)
            uv, tu, w, src = build_weights(e['su'], e['tu'], e['u0'], e['u1'],
                                           cc, support)
            s_fr, n_fr_i = pose_score(T_fr, e['U'], e['X'], K, w, 5.0)
            s_fu, n_fu_i = pose_score(T_loose, e['U'], e['X'], K, w, 5.0)
            T_sel = T_fr if s_fr > s_fu else T_loose
            v['select'] = dict(info=dict(s_fr=s_fr, s_fuse=s_fu, n_fr=n_fr_i,
                                         n_fuse=n_fu_i, chose='fr' if s_fr > s_fu else 'fuse'),
                               **score(T_sel, gt, cfg))
            s_fr10, _ = pose_score(T_fr, e['U'], e['X'], K, w, 10.0)
            s_fu10, _ = pose_score(T_loose, e['U'], e['X'], K, w, 10.0)
            T_sel10 = T_fr if s_fr10 > s_fu10 else T_loose
            v['select10'] = dict(info=dict(s_fr=s_fr10, s_fuse=s_fu10),
                                 **score(T_sel10, gt, cfg))
            # no cross-source agreement means there is no evidence to add MA
            T_gate = T_fr if int(support.sum()) == 0 else T_loose
            v['fuse_gate'] = dict(info=dict(n_support=int(support.sum()),
                                            chose='fr' if int(support.sum()) == 0 else 'fuse'),
                                  **score(T_gate, gt, cfg))
            rows.append(dict(pair=list(pair.key), n_fr=e['n_fr'], n_ma=e['n_ma'],
                             variants=v))
            print('%-8s %-28s nFR %3d nMA %3d  ' % (ds, str(pair.key), e['n_fr'], e['n_ma']) +
                  '  '.join('%s:%s' % (k, 'OK' if x['rr'] else 'xx') for k, x in v.items()),
                  flush=True)
        out[ds] = rows
    args.out.write_text(json.dumps(out, indent=1) + '\n')


if __name__ == '__main__':
    main()
