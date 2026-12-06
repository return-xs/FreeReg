"""Strict-setting three-arm comparison (no target RGB).

Arms, all with the same measured target geometry, PnP solver and budget:
  fr    - FreeReg tau=0.3 pruned correspondences
  ma    - MatchAnything (sensor-depth render) conf>=0.05, target-pixel dedup, cap
  fuse  - union of the two
GT pose is used only for scoring; IR applies the GT transform before comparing
source and target 3D points.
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


def solve_pnp(uv, X, K, thresh=20.0, iters=2000):
    if len(uv) < 6:
        return None
    cv2.setRNGSeed(0)
    ok, rv, tv, inl = cv2.solvePnPRansac(
        X, uv, K, None, iterationsCount=int(iters), reprojectionError=float(thresh),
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


def target_pixel_dedup(tu, conf, cap):
    keys = np.round(tu).astype(np.int64)
    order = np.argsort(-conf)
    seen, keep = set(), []
    for i in order:
        k = (int(keys[i, 0]), int(keys[i, 1]))
        if k in seen:
            continue
        seen.add(k)
        keep.append(i)
        if len(keep) >= cap:
            break
    return np.asarray(keep, dtype=np.int64)


def score_arm(cfg, gt, s_uv, t_uv, t_xyz, gs, gtd, Ks, Kt, thresh, iters):
    T = solve_pnp(s_uv, t_xyz, Ks, thresh, iters)
    i0 = np.round(s_uv).astype(int)
    i1 = np.round(t_uv).astype(int)
    ok = ((i0[:, 0] >= 0) & (i0[:, 0] < gs.shape[1]) & (i0[:, 1] >= 0) & (i0[:, 1] < gs.shape[0]) &
          (i1[:, 0] >= 0) & (i1[:, 0] < gtd.shape[1]) & (i1[:, 1] >= 0) & (i1[:, 1] < gtd.shape[0]))
    zs = np.zeros(len(s_uv)); zt = np.zeros(len(s_uv))
    zs[ok] = gs[i0[ok, 1], i0[ok, 0]]
    zt[ok] = gtd[i1[ok, 1], i1[ok, 0]]
    ev = (zs > 0) & (zt > 0)
    if ev.any():
        Xs = backproject(s_uv[ev], zs[ev], Ks)
        Xt = backproject(t_uv[ev], zt[ev], Kt)
        Xs_t = Xs @ gt[:3, :3].T + gt[:3, 3]
        tru = int((np.linalg.norm(Xs_t - Xt, axis=1) < cfg.eval.ir.thres).sum())
        ir = tru / int(ev.sum())
    else:
        tru, ir = 0, 0.0
    out = dict(n=len(s_uv), true=tru, eval=int(ev.sum()), ir=ir,
               rr=False, rre=float('nan'), rte=float('nan'), valid=False)
    if T is not None and valid_pose(T):
        rre, rte = compute_T_err(gt, T)
        out.update(rr=bool(rre < cfg.eval.rr.r_thres and rte < cfg.eval.rr.t_thres),
                   rre=float(rre), rte=float(rte), valid=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--split', choices=['development', 'confirmation', 'novel', 'tune', 'holdout'], required=True)
    ap.add_argument('--matches', type=Path, required=True)
    ap.add_argument('--cap', type=int, default=500)
    ap.add_argument('--conf', type=float, default=0.05)
    ap.add_argument('--pnp-thresh', type=float, default=20.0)
    ap.add_argument('--iters', type=int, default=2000)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    enable_pose_fix()
    results = {}
    for ds in ('3dmatch', 'kitti', 'scannet'):
        cfg = gen_config(str(ROOT / 'config' / (ds + '.yaml')))
        stage = ROOT / STAGES[(ds, args.split)]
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
            fr_s = np.asarray(s['rgb_kpts_uv'])[kept[:, 0]].astype(float)
            fr_t = np.asarray(t['dpt_kpts_uv'])[kept[:, 1]].astype(float)
            fr_x = np.asarray(t['dpt_kpts_xyz'])[kept[:, 1]].astype(float)
            z = np.load(args.matches / f'{ds}-{idx:02d}.npz')
            uv0, uv1, conf = z['uv0'].astype(float), z['uv1'].astype(float), z['conf']
            m = conf >= args.conf
            u0, u1, cc = uv0[m], uv1[m], conf[m]
            dpt = np.array(Image.open(t['dpt_fn'])).astype(float) / cfg.meta.dpt_scale
            Ht, Wt = dpt.shape[:2]
            i1 = np.round(u1).astype(int)
            ok = ((i1[:, 0] >= 0) & (i1[:, 0] < Wt) & (i1[:, 1] >= 0) & (i1[:, 1] < Ht))
            u0, u1, cc, i1 = u0[ok], u1[ok], cc[ok], i1[ok]
            zz = dpt[i1[:, 1], i1[:, 0]]
            good = zz > 0.05
            u0, u1, cc, zz = u0[good], u1[good], cc[good], zz[good]
            sel = target_pixel_dedup(u1, cc, args.cap)
            u0, u1, zz = u0[sel], u1[sel], zz[sel]
            Ks = np.asarray(cfg.meta.rgb_intrinsic, np.float64)
            Kt = np.asarray(cfg.meta.dpt_intrinsic, np.float64)
            ma_x = backproject(u1, zz, Kt)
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
            row = dict(pair=list(pair.key), arms={})
            row['arms']['fr'] = score_arm(cfg, gt, fr_s, fr_t, fr_x, gs, gtd, Ks, Kt,
                                          args.pnp_thresh, args.iters)
            row['arms']['ma'] = score_arm(cfg, gt, u0, u1, ma_x, gs, gtd, Ks, Kt,
                                          args.pnp_thresh, args.iters)
            U = np.vstack([fr_s, u0]); TU = np.vstack([fr_t, u1]); X = np.vstack([fr_x, ma_x])
            row['arms']['fuse'] = score_arm(cfg, gt, U, TU, X, gs, gtd, Ks, Kt,
                                            args.pnp_thresh, args.iters)
            rows.append(row)
        if not rows:
            continue
        results[ds] = rows
        for arm in ('fr', 'ma', 'fuse'):
            sub = [r['arms'][arm] for r in rows]
            print('%-8s %-4s RR %2d/%2d IR %.3f true %4d eval %4d RRE %6.2f RTE %.3f'
                  % (ds, arm, sum(x['rr'] for x in sub), len(sub),
                     np.mean([x['ir'] for x in sub]),
                     int(np.mean([x['true'] for x in sub])), int(np.mean([x['eval'] for x in sub])),
                     np.nanmean([x['rre'] for x in sub]), np.nanmean([x['rte'] for x in sub])))
    args.out.write_text(json.dumps(results, indent=1) + '\n')


if __name__ == '__main__':
    main()
