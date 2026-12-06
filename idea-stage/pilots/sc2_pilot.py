"""SC2 filtering pilot on the FreeReg mutual-nearest-neighbor edges.

Compares no filtering, the scale-prune baseline (tau=0.3), and SC2 spectral
selection at the same retained-edge count, scoring both correspondence inlier
rate and PnP success. Ground truth is used only for scoring.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from config import gen_config
from freereg_anchor import benchmark
from freereg_da3.pose_fix import enable as enable_pose_fix, valid_pose
from freereg_geometry_fusion.pilot import RGB, DEPTH, feature_path, select_pairs
from freereg_pnp_hier.solve import solve_hier
from freereg_sc2.official import run_official
from freereg_sc2.sc2 import sc2_scores, select_threshold, select_top
from freereg_scale_prune.scale_prune import prune_edges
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
}


def edge_ir_eval(idx, s, t, gs, gtd, Ks, Kt, gt, thres):
    """Inlier ratio using evaluation depths, same definition as the arm scoring."""
    if len(idx) == 0:
        return 0.0, 0
    u = np.asarray(s['rgb_kpts_uv'])[idx[:, 0]].astype(np.float64)
    v = np.asarray(t['dpt_kpts_uv'])[idx[:, 1]].astype(np.float64)
    i0 = np.round(u).astype(int); i1 = np.round(v).astype(int)
    ok = ((i0[:, 0] >= 0) & (i0[:, 0] < gs.shape[1]) & (i0[:, 1] >= 0) & (i0[:, 1] < gs.shape[0]) &
          (i1[:, 0] >= 0) & (i1[:, 0] < gtd.shape[1]) & (i1[:, 1] >= 0) & (i1[:, 1] < gtd.shape[0]))
    zs = np.zeros(len(idx)); zt = np.zeros(len(idx))
    zs[ok] = gs[i0[ok, 1], i0[ok, 0]]
    zt[ok] = gtd[i1[ok, 1], i1[ok, 0]]
    ev = (zs > 0) & (zt > 0)
    if not ev.any():
        return 0.0, 0
    Xs = np.stack([(u[ev, 0] - Ks[0, 2]) / Ks[0, 0] * zs[ev],
                   (u[ev, 1] - Ks[1, 2]) / Ks[1, 1] * zs[ev], zs[ev]], 1)
    Xt = np.stack([(v[ev, 0] - Kt[0, 2]) / Kt[0, 0] * zt[ev],
                   (v[ev, 1] - Kt[1, 2]) / Kt[1, 1] * zt[ev], zt[ev]], 1)
    Xs_t = Xs @ gt[:3, :3].T + gt[:3, 3]
    true = int((np.linalg.norm(Xs_t - Xt, axis=1) < thres).sum())
    return true / float(ev.sum()), true


def score_edges(idx, s, t, gt, K, cfg, gs, gtd, Ks, Kt):
    idx = np.asarray(idx, dtype=np.int64).reshape(-1, 2) if np.size(idx) else np.zeros((0, 2), np.int64)
    if len(idx) == 0:
        return dict(n=0, ir=0.0, true=0, rr=False, rre=float('nan'), rte=float('nan'))
    ir, true = edge_ir_eval(idx, s, t, gs, gtd, Ks, Kt, gt, cfg.eval.ir.thres)
    uv = np.asarray(s['rgb_kpts_uv'])[idx[:, 0]].astype(np.float64)
    X = np.asarray(t['dpt_kpts_xyz'])[idx[:, 1]].astype(np.float64)
    T, info = solve_hier(uv, X, K, stages=(20.0, 10.0, 5.0), iters=2000)
    if T is None or not valid_pose(T):
        return dict(n=len(idx), ir=ir, true=true, rr=False, rre=float('nan'), rte=float('nan'))
    rre, rte = compute_T_err(gt, T)
    return dict(n=len(idx), ir=ir, true=true,
                rr=bool(rre < cfg.eval.rr.r_thres and rte < cfg.eval.rr.t_thres),
                rre=float(rre), rte=float(rte))


def score_pose(T, gt, cfg):
    if T is None or not np.isfinite(T).all() or not valid_pose(T):
        return dict(n=0, ir=0.0, true=0, rr=False, rre=float('nan'), rte=float('nan'))
    rre, rte = compute_T_err(gt, T)
    return dict(n=0, ir=0.0, true=0,
                rr=bool(rre < cfg.eval.rr.r_thres and rte < cfg.eval.rr.t_thres),
                rre=float(rre), rte=float(rte))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--split', choices=['development', 'confirmation'], required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    enable_pose_fix()
    out = {}
    for ds in ('3dmatch', 'kitti', 'scannet'):
        cfg = gen_config(str(ROOT / 'config' / (ds + '.yaml')))
        stage = ROOT / STAGES[(ds, args.split)]
        rows = []
        for idx, pair in enumerate(select_pairs(cfg, args.split)):
            s, t = (torch.load(feature_path(stage, None, pair, f), map_location='cpu')
                    for f in (pair.query, pair.target))
            for item, frame in ((s, pair.query), (t, pair.target)):
                item['to_fn'] = str(feature_path(stage, None, pair, frame))
            pm = pipeline_match(cfg, RGB, DEPTH, 'se3', [1, 1])
            sf, tf = pm.feature_pca_and_aggregate(s, t, pair.query, pair.target)
            fused = [pm.feature_merge_on_kpts(sf, s, 'rgb'),
                     pm.feature_merge_on_kpts(tf, t, 'dpt')]
            pps = pm.feature_match(s, t, *fused)
            K = np.asarray(cfg.meta.rgb_intrinsic, np.float64)
            gt = benchmark.ground_truth(pair, cfg)
            src = np.asarray(s['rgb_kpts_xyz'])[pps[:, 0]].astype(np.float64)
            tgt = np.asarray(t['dpt_kpts_xyz'])[pps[:, 1]].astype(np.float64)
            kept, scale, stats = prune_edges(pps, s['rgb_kpts_xyz'], t['dpt_kpts_xyz'],
                                             tau=0.3, seed=2929)
            k = len(kept)
            scores, _ = sc2_scores(src, tgt, scale=scale, second_order=True)
            scores1, _ = sc2_scores(src, tgt, scale=scale, second_order=False)
            top = select_top(scores, k)
            top1 = select_top(scores1, k)
            thr = select_threshold(scores, 1.0)
            top05 = select_top(sc2_scores(src, tgt, ratio=0.05, scale=scale)[0], k)
            top20 = select_top(sc2_scores(src, tgt, ratio=0.20, scale=scale)[0], k)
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
            args_score = (s, t, gt, K, cfg, gs, gtd, Ks, Kt)
            variants = {}
            variants['raw'] = score_edges(pps, *args_score)
            variants['prune03'] = score_edges(kept, *args_score)
            variants['sc2_2nd'] = score_edges(pps[top], *args_score)
            variants['sc2_1st'] = score_edges(pps[top1], *args_score)
            variants['sc2_r05'] = score_edges(pps[top05], *args_score)
            variants['sc2_r20'] = score_edges(pps[top20], *args_score)
            variants['sc2_thr'] = score_edges(pps[thr], *args_score)
            union = np.unique(np.vstack([kept, pps[top]]), axis=0)
            inter = np.array([e for e in kept if any((e == f).all() for f in pps[top])])
            variants['sc2_union'] = score_edges(union, *args_score)
            variants['sc2_inter'] = score_edges(inter, *args_score)
            thr_official = 1.2 if ds == 'kitti' else 0.1
            T_sc2, dist = run_official(src, tgt, scale=scale,
                                       inlier_threshold=thr_official)
            variants['official_pose'] = score_pose(T_sc2, gt, cfg)
            top_o = np.argsort(dist)[:k]
            variants['official_topK'] = score_edges(pps[top_o], *args_score)
            inl_o = np.where(dist < thr_official)[0]
            variants['official_inl'] = score_edges(pps[inl_o], *args_score)
            rows.append(dict(pair=list(pair.key), n_pps=len(pps), n_prune=k,
                             scale=float(scale), variants=variants))
            print('%-8s %-28s n %4d prune %3d sc2 %3d/%3d  ' %
                  (ds, str(pair.key), len(pps), k, len(top), len(thr)) +
                  '  '.join('%s:%s' % (name, 'OK' if v['rr'] else 'xx')
                            for name, v in variants.items()), flush=True)
        out[ds] = rows
    args.out.write_text(json.dumps(out, indent=1) + '\n')


if __name__ == '__main__':
    main()
