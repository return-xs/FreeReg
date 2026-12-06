"""Fuse FreeReg prune03 correspondences with MatchAnything matches and score PnP.

FreeReg edges: source RGB pixel + target DA3 3D point at the target keypoint.
MatchAnything edges: source RGB pixel + target DA3 3D point at the matched
target pixel (continuous, from the target depth image).
The union is deduplicated on rounded (source, target) pixels.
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
from experiments.freereg_geometry_fusion.pilot import RGB, DEPTH, feature_path, select_pairs
from experiments.freereg_scale_prune.scale_prune import prune_edges
from pipeline.gen_match import pipeline_match
from utils.r_eval import compute_T_err

ROOT = Path(__file__).resolve().parents[2]
THRESHOLDS = (0.05, 0.01)
MAX_PER_PAIR = 4000


def backproject(uv, z, K):
    return np.stack([(uv[:, 0] - K[0, 2]) / K[0, 0] * z,
                     (uv[:, 1] - K[1, 2]) / K[1, 1] * z, z], 1)


def solve_pnp(uv, X, K, thresh=20.0):
    if len(uv) < 6:
        return None
    cv2.setRNGSeed(0)
    ok, rv, tv, inl = cv2.solvePnPRansac(
        X, uv, K, None, iterationsCount=4000, reprojectionError=thresh,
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


def unique_by_target_pixels(tu, conf, cap):
    keys = np.round(tu).astype(np.int64)
    order = np.argsort(-conf)
    seen = set()
    keep = []
    for i in order:
        k = (int(keys[i, 0]), int(keys[i, 1]))
        if k in seen:
            continue
        seen.add(k)
        keep.append(i)
        if len(keep) >= cap:
            break
    return np.asarray(keep)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--split', choices=['development', 'confirmation'], required=True)
    ap.add_argument('--matches', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--cap', type=int, default=MAX_PER_PAIR)
    ap.add_argument('--thresholds', type=float, nargs='+', default=list(THRESHOLDS))
    ap.add_argument('--pnp-thresh', type=float, default=20.0)
    ap.add_argument('--target-geometry', choices=['da3', 'measured'], default='da3')
    args = ap.parse_args()
    enable_pose_fix()
    stag = 'dev-' if args.split == 'development' else 'confirmation-'
    results = {}
    for ds in ('3dmatch', 'kitti', 'scannet'):
        cfg = gen_config(str(ROOT / 'config' / (ds + '.yaml')))
        stage = ROOT / 'output' / 'freereg_da3' / (stag + ds)
        pairs = select_pairs(cfg, args.split)
        rows = []
        for idx, pair in enumerate(pairs):
            s, t = (torch.load(feature_path(stage, None, pair, f), map_location='cpu')
                    for f in (pair.query, pair.target))
            for item, frame in ((s, pair.query), (t, pair.target)):
                item['to_fn'] = str(feature_path(stage, None, pair, frame))
            pm = pipeline_match(cfg, RGB, DEPTH, 'se3', [1, 1])
            sf, tf = pm.feature_pca_and_aggregate(s, t, pair.query, pair.target)
            fused = [pm.feature_merge_on_kpts(sf, s, 'rgb'),
                     pm.feature_merge_on_kpts(tf, t, 'dpt')]
            pps = pm.feature_match(s, t, *fused)
            kept, _, _ = prune_edges(pps, s['rgb_kpts_xyz'], t['dpt_kpts_xyz'], tau=0.3, seed=2929)
            su = np.asarray(s['rgb_kpts_uv'])[kept[:, 0]].astype(float)
            tu = np.asarray(t['dpt_kpts_uv'])[kept[:, 1]].astype(float)
            tx = np.asarray(t['dpt_kpts_xyz'])[kept[:, 1]].astype(float)
            z = np.load(args.matches / f'{ds}-{idx:02d}.npz')
            uv0, uv1, conf = z['uv0'].astype(float), z['uv1'].astype(float), z['conf']
            if args.target_geometry == 'da3':
                da3 = np.load(t['zoe_fn']).astype(float)
                Wt, Ht = cfg.meta.dpt_size
                if da3.shape[:2] != (Ht, Wt):
                    da3 = cv2.resize(da3, (Wt, Ht), interpolation=cv2.INTER_LINEAR)
            else:
                da3 = np.array(Image.open(t['dpt_fn'])).astype(float) / cfg.meta.dpt_scale
                Ht, Wt = da3.shape[:2]
            Kt = np.asarray(cfg.meta.dpt_intrinsic, np.float64)
            Ks = np.asarray(cfg.meta.rgb_intrinsic, np.float64)
            gt = benchmark.ground_truth(pair, cfg)
            suffix = '.dense.depth.png' if cfg.meta.densify else '.depth.png'
            sfn = pair.path(pair.query, '.color.gtd.png')
            if not sfn.is_file():
                sfn = pair.path(pair.query, suffix)
            tfn = pair.path(pair.target, '.depth.gtd.png')
            if not tfn.is_file():
                tfn = pair.path(pair.target, suffix)
            gs = benchmark.read_depth(sfn, cfg.meta.dpt_scale)
            gtd = benchmark.read_depth(tfn, cfg.meta.dpt_scale)
            row = dict(pair=list(pair.key), n_fr=len(su), arms={})
            for th in args.thresholds:
                m = conf >= th
                u0, u1 = uv0[m], uv1[m]
                i1 = np.round(u1).astype(int)
                ok = ((i1[:, 0] >= 0) & (i1[:, 0] < Wt) & (i1[:, 1] >= 0) & (i1[:, 1] < Ht))
                u0, u1, i1 = u0[ok], u1[ok], i1[ok]
                zz = da3[i1[:, 1], i1[:, 0]]
                good = zz > 0.05
                u0, u1, zz = u0[good], u1[good], zz[good]
                idxs = unique_by_target_pixels(u1, conf[m][ok][good], args.cap)
                u0, u1, zz = u0[idxs], u1[idxs], zz[idxs]
                Xma = backproject(u1, zz, Kt)
                # union; keep FreeReg edges always
                U = np.vstack([su, u0])
                TU = np.vstack([tu, u1])
                X = np.vstack([tx, Xma])
                i0 = np.round(U).astype(int); j1 = np.round(TU).astype(int)
                okg = ((i0[:, 0] >= 0) & (i0[:, 0] < gs.shape[1]) & (i0[:, 1] >= 0) & (i0[:, 1] < gs.shape[0]) &
                       (j1[:, 0] >= 0) & (j1[:, 0] < gtd.shape[1]) & (j1[:, 1] >= 0) & (j1[:, 1] < gtd.shape[0]))
                zs = np.zeros(len(U)); zt = np.zeros(len(U))
                zs[okg] = gs[i0[okg, 1], i0[okg, 0]]
                zt[okg] = gtd[j1[okg, 1], j1[okg, 0]]
                ev = (zs > 0) & (zt > 0)
                if ev.any():
                    Xg = backproject(U[ev], zs[ev], Ks)
                    Yg = backproject(TU[ev], zt[ev], Kt)
                    Xg_t = Xg @ gt[:3, :3].T + gt[:3, 3]
                    tru = int((np.linalg.norm(Xg_t - Yg, axis=1) < cfg.eval.ir.thres).sum())
                    ir = tru / len(Xg)
                    nev = int(ev.sum())
                else:
                    tru, nev, ir = 0, 0, 0.0
                T = solve_pnp(U, X, Ks, args.pnp_thresh)
                if T is None or not valid_pose(T):
                    arm = dict(n_fr=len(su), n_ma=len(u0), n=len(U), ir=ir, true=tru, eval=nev, rr=False,
                               rre=float('nan'), rte=float('nan'), valid=False)
                else:
                    rre, rte = compute_T_err(gt, T)
                    arm = dict(n_fr=len(su), n_ma=len(u0), n=len(U), ir=ir, true=tru, eval=nev,
                               rr=bool(rre < cfg.eval.rr.r_thres and rte < cfg.eval.rr.t_thres),
                               rre=float(rre), rte=float(rte), valid=True)
                    # pose-consistency filter: keep edges with reprojection error < 4 px
                    Ti = np.linalg.inv(T)
                    Xs = X @ Ti[:3, :3].T + Ti[:3, 3]
                    zz2 = Xs[:, 2]
                    goodz = zz2 > 1e-6
                    pred = np.zeros_like(Xs[:, :2])
                    pred[goodz] = Xs[goodz, :2] / zz2[goodz, None]
                    pred[:, 0] = pred[:, 0] * Ks[0, 0] + Ks[0, 2]
                    pred[:, 1] = pred[:, 1] * Ks[1, 1] + Ks[1, 2]
                    errp = np.linalg.norm(pred - U, axis=1)
                    fk = goodz & (errp < 4.0)
                    if fk.sum() >= 6:
                        i0f, j1f = np.round(U[fk]).astype(int), np.round(TU[fk]).astype(int)
                        okf = ((i0f[:, 0] >= 0) & (i0f[:, 0] < gs.shape[1]) & (i0f[:, 1] >= 0) & (i0f[:, 1] < gs.shape[0]) &
                               (j1f[:, 0] >= 0) & (j1f[:, 0] < gtd.shape[1]) & (j1f[:, 1] >= 0) & (j1f[:, 1] < gtd.shape[0]))
                        zsf = np.zeros(int(fk.sum())); ztf = np.zeros(int(fk.sum()))
                        zsf[okf] = gs[i0f[okf, 1], i0f[okf, 0]]
                        ztf[okf] = gtd[j1f[okf, 1], j1f[okf, 0]]
                        evf = (zsf > 0) & (ztf > 0)
                        if evf.any():
                            Xgf = backproject(U[fk][evf], zsf[evf], Ks)
                            Ygf = backproject(TU[fk][evf], ztf[evf], Kt)
                            Xgf_t = Xgf @ gt[:3, :3].T + gt[:3, 3]
                            irf = float((np.linalg.norm(Xgf_t - Ygf, axis=1) < cfg.eval.ir.thres).mean())
                        else:
                            irf = 0.0
                        Tf = solve_pnp(U[fk], X[fk], Ks, args.pnp_thresh)
                        if Tf is not None and valid_pose(Tf):
                            rref, rtef = compute_T_err(gt, Tf)
                            arm['filter'] = dict(n=int(fk.sum()), ir=irf,
                                                 rr=bool(rref < cfg.eval.rr.r_thres and rtef < cfg.eval.rr.t_thres),
                                                 rre=float(rref), rte=float(rtef), valid=True)
                        else:
                            arm['filter'] = dict(n=int(fk.sum()), ir=irf, rr=False,
                                                 rre=float('nan'), rte=float('nan'), valid=False)
                row['arms'][str(th)] = arm
            rows.append(row)
        results[ds] = rows
        for th in args.thresholds:
            sub = [r['arms'][str(th)] for r in rows]
            print('%-8s th %.2f  nFR %4d + nMA %4d  IR %.3f (true %d / eval %d)  PnP %2d/%2d  RRE %6.2f  RTE %6.3f'
                  % (ds, th, int(np.mean([x['n_fr'] for x in sub])),
                     int(np.mean([x['n_ma'] for x in sub])), np.mean([x['ir'] for x in sub]),
                     int(np.mean([x['true'] for x in sub])), int(np.mean([x['eval'] for x in sub])),
                     sum(x['rr'] for x in sub), len(sub),
                     np.nanmean([x['rre'] for x in sub]), np.nanmean([x['rte'] for x in sub])))
            fs = [x.get('filter', dict(n=0, ir=0.0, rr=False)) for x in sub]
            print('  filter<4px: n %4d  IR %.3f  PnP %2d/%2d'
                  % (int(np.mean([x['n'] for x in fs])), np.mean([x['ir'] for x in fs]),
                     sum(x['rr'] for x in fs), len(fs)))
    args.out.write_text(json.dumps(results, indent=1) + '\n')


if __name__ == '__main__':
    main()
