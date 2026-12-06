"""Cheap pilots for the pivoted idea search (read-only, saved features).

P1: coverage headroom - is a GT-true target among the top-K descriptor
    candidates for each evaluable source keypoint, for growing K?
P2: pose headroom - hand only GT-true original mutual edges to the original
    pose solver; if the pose still fails, matching is not the only bottleneck.

Ground truth is used only to label/select matches for this diagnostic pilot,
never inside a deployable method.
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
KS = (1, 10, 20, 50, 100, 200)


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
    smask, tmask = base.match_mask('rgb', s), base.match_mask('dpt', t)
    return dict(s=s, t=t, scorer=scorer, gt=gt, src_xyz=src_xyz, dst_xyz=dst_xyz,
                src_eval=src_eval, dst_eval=dst_eval, predicted=predicted,
                smask=smask, tmask=tmask, base=base)


def solve(base, s, t, pps):
    if pps.shape[0] < 5:
        from utils.utils import random_se3
        return random_se3()
    _, T = base.processor.run(s['rgb_kpts_xyz'], t['dpt_kpts_xyz'], pps, base.scaling)
    return T


def run_pair(cfg, stage, pair, seed):
    d = pair_inputs(cfg, stage, pair)
    sf, tf = d['base'].feature_pca_and_aggregate(d['s'], d['t'], pair.query, pair.target)
    fused = [d['base'].feature_merge_on_kpts(sf, d['s'], 'rgb'),
             d['base'].feature_merge_on_kpts(tf, d['t'], 'dpt')]
    scores = squared_distances(fused[0][d['smask']], fused[1][d['tmask']])
    thres = cfg.eval.ir.thres
    k_max = min(max(KS), scores.shape[1])
    top = scores.topk(k_max, dim=1, largest=False)
    coverage = {}
    for k in KS:
        found = 0
        evaluable = 0
        top1_true = 0
        for i in range(scores.shape[0]):
            if not d['src_eval'][i]:
                continue
            evaluable += 1
            hits = []
            for j in top.indices[i, :min(k, scores.shape[1])].tolist():
                jj = d['tmask'][j]
                if d['dst_eval'][jj]:
                    hits.append(np.linalg.norm(d['predicted'][i] - d['dst_xyz'][jj]) < thres)
            if any(hits):
                found += 1
            if hits and hits[0]:
                top1_true += 1
        coverage[str(k)] = dict(evaluable=evaluable, with_true=found, top1_true=top1_true,
                                fraction=found / evaluable if evaluable else 0.0)

    # P2: original mutual edges, GT-labelled, then pose from true ones only.
    nn_t, mutual = mutual_edges(scores)
    edges = [(int(i), int(d['tmask'][nn_t[i]])) for i in np.where(mutual.numpy())[0]]
    good = [(i, j) for i, j in edges
            if d['src_eval'][i] and d['dst_eval'][j] and
            np.linalg.norm(d['predicted'][i] - d['dst_xyz'][j]) < thres]
    pose_out = {}
    for name, pps in (('all_edges', np.array(edges, dtype=np.int32)),
                      ('true_edges', np.array(good, dtype=np.int32))):
        if len(pps) < 5:
            pose_out[name] = dict(edges=len(pps), skipped=True)
            continue
        np.random.seed(seed)
        T = solve(d['base'], d['s'], d['t'], pps)
        rre, rte = map(float, compute_T_err(d['gt'], T))
        pose_out[name] = dict(edges=len(pps), rre_deg=rre, rte_m=rte,
                              success=bool(rre < cfg.eval.rr.r_thres and rte < cfg.eval.rr.t_thres))
    return dict(coverage=coverage, mutual_edges=len(edges), true_mutual_edges=len(good),
                pose=pose_out)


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
        records = []
        for dataset, stage, metrics, keys in groups:
            cfg = gen_config(str(ROOT / 'config' / (dataset + '.yaml')))
            index = {p.key: p for p in benchmark.pairs(cfg)}
            for scene, q, t in keys:
                row = run_pair(cfg, ROOT / stage, index[(scene, q, t)], args.seed)
                row.update(dataset=dataset, scene=scene, query=q, target=t)
                records.append(row)
                c = row['coverage'][str(max(KS))]
                print(f"{dataset} {scene} {q}->{t}: coverage@200={c['fraction']:.3f} "
                      f"mutual={row['mutual_edges']} true={row['true_mutual_edges']} "
                      f"pose_all={row['pose']['all_edges']} pose_true={row['pose']['true_edges']}",
                      flush=True)
        result[cohort] = records
    (args.out / 'pilot.json').write_text(json.dumps(result, indent=1) + '\n')


if __name__ == '__main__':
    main()
