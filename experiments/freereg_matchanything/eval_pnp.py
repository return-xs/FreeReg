"""Score saved MatchAnything correspondences on FreeReg pairs.

For each confidence threshold: match count, standard IR (dataset GT depth at
both endpoints), and PnP success / RRE / RTE. Target 3D points come from the
same DA3 target depth used by FreeReg; source pixels are the original RGB
pixels (already mapped back for ScanNet).
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from config import gen_config
from experiments.freereg_anchor import benchmark
from experiments.freereg_da3.pose_fix import enable as enable_pose_fix, valid_pose
from experiments.freereg_geometry_fusion.pilot import feature_path, select_pairs
from utils.r_eval import compute_T_err

ROOT = Path(__file__).resolve().parents[2]
THRESHOLDS = (0.2, 0.1, 0.05, 0.01)


def backproject(uv, z, K):
    return np.stack([(uv[:, 0] - K[0, 2]) / K[0, 0] * z,
                     (uv[:, 1] - K[1, 2]) / K[1, 1] * z, z], 1)


def solve_pnp(uv, X, K, thresh=20.0):
    if len(uv) < 6:
        return None
    cv2.setRNGSeed(0)
    ok, rv, tv, inl = cv2.solvePnPRansac(
        X, uv, K, None, iterationsCount=2000, reprojectionError=thresh,
        confidence=0.999, flags=cv2.SOLVEPNP_EPNP)
    if not ok or inl is None or len(inl) < 6:
        return None
    inl = inl.ravel()
    rv, tv = cv2.solvePnPRefineLM(X[inl], uv[inl], K, None, rv, tv)
    R, _ = cv2.Rodrigues(rv)
    Tts = np.eye(4)
    Tts[:3, :3] = R
    Tts[:3, 3] = tv.ravel()
    return np.linalg.inv(Tts)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--split', choices=['development', 'confirmation'], required=True)
    ap.add_argument('--matches', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    enable_pose_fix()
    results = {}
    for ds in ('3dmatch', 'kitti', 'scannet'):
        cfg = gen_config(str(ROOT / 'config' / (ds + '.yaml')))
        pairs = select_pairs(cfg, args.split)
        rows = []
        for idx, pair in enumerate(pairs):
            z = np.load(args.matches / f'{ds}-{idx:02d}.npz')
            stag = 'dev-' if args.split == 'development' else 'confirmation-'
            feat = torch.load(feature_path(ROOT / 'output' / 'freereg_da3' / (stag + ds),
                                          None, pair, pair.target), map_location='cpu')
            da3_t = np.load(feat['zoe_fn']).astype(float)
            Wt, Ht = cfg.meta.dpt_size
            if da3_t.shape[:2] != (Ht, Wt):
                da3_t = cv2.resize(da3_t, (Wt, Ht), interpolation=cv2.INTER_LINEAR)
            uv0, uv1, conf = z['uv0'].astype(float), z['uv1'].astype(float), z['conf']
            gt = benchmark.ground_truth(pair, cfg)
            Ks, Kt = np.asarray(cfg.meta.rgb_intrinsic, np.float64), np.asarray(cfg.meta.dpt_intrinsic, np.float64)
            suffix = '.dense.depth.png' if cfg.meta.densify else '.depth.png'
            sfn = pair.path(pair.query, '.color.gtd.png')
            if not sfn.is_file():
                sfn = pair.path(pair.query, suffix)
            tfn = pair.path(pair.target, '.depth.gtd.png')
            if not tfn.is_file():
                tfn = pair.path(pair.target, suffix)
            gs = benchmark.read_depth(sfn, cfg.meta.dpt_scale)
            gt_d = benchmark.read_depth(tfn, cfg.meta.dpt_scale)
            row = dict(pair=list(pair.key), n=len(conf), arms={})
            for th in THRESHOLDS:
                m = conf >= th
                u0, u1 = uv0[m], uv1[m]
                i0 = np.round(u0).astype(int)
                i1 = np.round(u1).astype(int)
                ok = ((i0[:, 0] >= 0) & (i0[:, 0] < gs.shape[1]) & (i0[:, 1] >= 0) & (i0[:, 1] < gs.shape[0]) &
                      (i1[:, 0] >= 0) & (i1[:, 0] < gt_d.shape[1]) & (i1[:, 1] >= 0) & (i1[:, 1] < gt_d.shape[0]))
                if ok.sum() < 6:
                    row['arms'][str(th)] = dict(n=int(ok.sum()), ir=0.0, rr=False,
                                                rre=float('nan'), rte=float('nan'), valid=False)
                    continue
                i0, i1, u0m, u1m = i0[ok], i1[ok], u0[ok], u1[ok]
                zs = gs[i0[:, 1], i0[:, 0]]
                zt = gt_d[i1[:, 1], i1[:, 0]]
                ev = (zs > 0) & (zt > 0)
                if ev.any():
                    Xs = backproject(i0[ev].astype(float), zs[ev], Ks)
                    Xt = backproject(i1[ev].astype(float), zt[ev], Kt)
                    # source points live in the source camera; move them to the
                    # target frame with the dataset ground-truth pose before
                    # comparing with target points.
                    Xs_t = Xs @ gt[:3, :3].T + gt[:3, 3]
                    true = np.linalg.norm(Xs_t - Xt, axis=1) < cfg.eval.ir.thres
                    ir = float(true.mean())
                else:
                    ir = 0.0
                z3 = da3_t[i1[:, 1], i1[:, 0]]
                good = z3 > 0.05
                uv = u0m[good]
                X = backproject(u1m[good], z3[good], Kt)
                T = solve_pnp(uv, X, Ks)
                if T is None or not valid_pose(T):
                    arm = dict(n=int(good.sum()), ir=ir, rr=False, rre=float('nan'),
                               rte=float('nan'), valid=False)
                else:
                    rre, rte = compute_T_err(gt, T)
                    arm = dict(n=int(good.sum()), ir=ir,
                               rr=bool(rre < cfg.eval.rr.r_thres and rte < cfg.eval.rr.t_thres),
                               rre=float(rre), rte=float(rte), valid=True)
                row['arms'][str(th)] = arm
            rows.append(row)
        results[ds] = rows
        for th in THRESHOLDS:
            sub = [r['arms'][str(th)] for r in rows]
            print('%-8s th %.2f  n %5d  IR %.3f  PnP %2d/%2d  RRE %6.2f  RTE %6.3f'
                  % (ds, th, int(np.mean([x['n'] for x in sub])), np.mean([x['ir'] for x in sub]),
                     sum(x['rr'] for x in sub), len(sub),
                     np.nanmean([x['rre'] for x in sub]), np.nanmean([x['rte'] for x in sub])))
    args.out.write_text(json.dumps(results, indent=1) + '\n')


if __name__ == '__main__':
    main()
