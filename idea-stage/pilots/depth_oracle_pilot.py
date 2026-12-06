"""Addendum pilot: is the residual failure in the depth prior or in the matches?

For GT-true original mutual edges, solve the pose twice:
  (a) with the pipeline's own 3D points (source from ZoeDepth, target measured depth)
  (b) with evaluation 3D points (source from GT/completed depth)
If (b) succeeds where (a) fails, the source pseudo-depth is the bottleneck.
Also report the dispersion of per-edge pairwise distance ratios.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from config import gen_config
from freereg_anchor import benchmark
from pipeline.gen_eval import pipeline_eval
from pipeline.gen_match import pipeline_match
from freereg_neighborhood_audit.audit import load_frame, squared_distances, mutual_edges
from freereg_neighborhood_audit.cohorts import COHORTS
from utils.r_eval import compute_T_err

RGB, DEPTH = ['rgb_df', 'rgb_gf'], ['dpt_df', 'dpt_gf']


def pair_inputs(cfg, stage, pair):
    s = load_frame(stage, pair.scene.name, pair.query)
    t = load_frame(stage, pair.scene.name, pair.target)
    suffix = '.dense.depth.png' if cfg.meta.densify else '.depth.png'
    for item, frame, side, label in ((s, pair.query, 'rgb', '.color.gtd.png'),
                                     (t, pair.target, 'dpt', '.depth.gtd.png')):
        fn = pair.path(frame, label)
        item[side + '_gtd'] = benchmark.read_depth(
            fn if fn.is_file() else pair.path(frame, suffix), cfg.meta.dpt_scale)
    scorer = pipeline_eval(cfg, [RGB, DEPTH, [1, 1], 'se3'])
    src_xyz, src_eval = scorer.eval_mask('rgb', s)
    dst_xyz, dst_eval = scorer.eval_mask('dpt', t)
    gt = benchmark.ground_truth(pair, cfg)
    predicted = src_xyz @ gt[:3, :3].T + gt[:3, 3]
    base = pipeline_match(cfg, RGB, DEPTH, 'se3', [1, 1])
    return dict(s=s, t=t, gt=gt, src_xyz=src_xyz, dst_xyz=dst_xyz, src_eval=src_eval,
                dst_eval=dst_eval, predicted=predicted,
                smask=base.match_mask('rgb', s), tmask=base.match_mask('dpt', t), base=base)


def solve(base, s, t, pps):
    if pps.shape[0] < 5:
        from utils.utils import random_se3
        return random_se3()
    _, T = base.processor.run(s['rgb_kpts_xyz'], t['dpt_kpts_xyz'], pps, base.scaling)
    return T


def scale_dispersion(q, p):
    n = len(q)
    ratios = []
    for i in range(n):
        for k in range(i + 1, n):
            dq = np.linalg.norm(q[i] - q[k])
            dp = np.linalg.norm(p[i] - p[k])
            if dq > 1e-6:
                ratios.append(dp / dq)
    r = np.array(ratios)
    return float(np.median(r)), float(np.percentile(r, 75) - np.percentile(r, 25))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--seed', type=int, default=20261130)
    args = ap.parse_args()
    args.out = args.out.resolve()
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.mkdir(parents=True)
    result = {}
    for cohort, groups in COHORTS.items():
        rows = []
        for dataset, stage, metrics, keys in groups:
            cfg = gen_config(str(ROOT / 'config' / (dataset + '.yaml')))
            index = {p.key: p for p in benchmark.pairs(cfg)}
            for scene, qid, tid in keys:
                pair = index[(scene, qid, tid)]
                d = pair_inputs(cfg, ROOT / stage, pair)
                sf, tf = d['base'].feature_pca_and_aggregate(d['s'], d['t'], pair.query, pair.target)
                fused = [d['base'].feature_merge_on_kpts(sf, d['s'], 'rgb'),
                         d['base'].feature_merge_on_kpts(tf, d['t'], 'dpt')]
                scores = squared_distances(fused[0][d['smask']], fused[1][d['tmask']])
                nn_t, mutual = mutual_edges(scores)
                edges = [(int(i), int(d['tmask'][nn_t[i]])) for i in np.where(mutual.numpy())[0]]
                thres = cfg.eval.ir.thres
                good = [(i, j) for i, j in edges
                        if d['src_eval'][i] and d['dst_eval'][j] and
                        np.linalg.norm(d['predicted'][i] - d['dst_xyz'][j]) < thres]
                out = dict(dataset=dataset, scene=scene, query=qid, target=tid,
                           edges=len(edges), true_edges=len(good))
                pps = np.array(good, dtype=np.int32)
                if len(pps) >= 5:
                    np.random.seed(args.seed)
                    T = solve(d['base'], d['s'], d['t'], pps)
                    rre, rte = map(float, compute_T_err(d['gt'], T))
                    out['pose_pipeline_xyz'] = dict(
                        rre_deg=rre, rte_m=rte,
                        success=bool(rre < cfg.eval.rr.r_thres and rte < cfg.eval.rr.t_thres))
                    # (b) evaluation 3D points: same solve, oracle depth.
                    _, T2 = d['base'].processor.run(d['src_xyz'], d['dst_xyz'], pps, d['base'].scaling)
                    rre2, rte2 = map(float, compute_T_err(d['gt'], T2))
                    out['pose_eval_xyz'] = dict(
                        rre_deg=rre2, rte_m=rte2,
                        success=bool(rre2 < cfg.eval.rr.r_thres and rte2 < cfg.eval.rr.t_thres))
                    # scale dispersion on pipeline points of true edges
                    med, iqr = scale_dispersion(d['s']['rgb_kpts_xyz'][pps[:, 0]],
                                                d['t']['dpt_kpts_xyz'][pps[:, 1]])
                    out['distance_ratio'] = dict(median=med, iqr=iqr)
                rows.append(out)
                print(out, flush=True)
        result[cohort] = rows
    (args.out / 'pilot.json').write_text(json.dumps(result, indent=1) + '\n')


if __name__ == '__main__':
    main()
