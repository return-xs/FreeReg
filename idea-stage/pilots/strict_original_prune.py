"""DA3 + scale pruning + strict target, with the ORIGINAL FreeReg solver/eval.

No candidate pool, no multi-seed selection, no determinant-corrected SVD, no
weighted RANSAC. For every pair:
  features (DA3 strict stage) -> original mutual NN -> prune tau=0.3
  -> original pipeline processor (se3) -> one pose
Evaluation follows the original pipeline_eval (GT depth at matched pixels),
plus the benchmark ground truth for RR/RRE/RTE.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from config import gen_config
from freereg_anchor import benchmark
from freereg_geometry_fusion.pilot import RGB, DEPTH, select_pairs
from freereg_scale_prune.scale_prune import prune_edges
from pipeline.gen_eval import pipeline_eval
from pipeline.gen_match import pipeline_match
from utils.r_eval import compute_T_err
from utils.utils import random_se3

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--split', default='full')
    ap.add_argument('--tau', type=float, default=0.3)
    ap.add_argument('--seed', type=int, default=2929)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    cfg = gen_config(str(ROOT / 'config' / (args.dataset + '.yaml')))
    stage = ROOT / f'output/freereg_da3/strict-{args.split}-{args.dataset}'
    pairs = list(select_pairs(cfg, args.split))
    pm = pipeline_match(cfg, RGB, DEPTH, 'se3', [1, 1])
    ev = pipeline_eval(cfg, [RGB, DEPTH, [1, 1], 'se3'])
    rows = []
    for idx, pair in enumerate(pairs):
        s = torch.load(stage / pair.scene.name / 'feat' / (pair.query + '.feat.pth'),
                       map_location='cpu')
        t = torch.load(stage / pair.scene.name / 'feat' / (pair.target + '.feat.pth'),
                       map_location='cpu')
        s['to_fn'] = str(stage / pair.scene.name / 'feat' / (pair.query + '.feat.pth'))
        t['to_fn'] = str(stage / pair.scene.name / 'feat' / (pair.target + '.feat.pth'))
        sf, tf = pm.feature_pca_and_aggregate(s, t, pair.query, pair.target)
        fused = [pm.feature_merge_on_kpts(sf, s, 'rgb'),
                 pm.feature_merge_on_kpts(tf, t, 'dpt')]
        pps = pm.feature_match(s, t, *fused)
        kept, _, _ = prune_edges(pps, s['rgb_kpts_xyz'], t['dpt_kpts_xyz'],
                                 tau=args.tau, seed=2929)
        if len(kept) < 5:
            T = random_se3()
        else:
            np.random.seed(args.seed + idx)
            _, T = pm.processor.run(s['rgb_kpts_xyz'], t['dpt_kpts_xyz'], kept, pm.scaling)
        suffix = '.dense.depth.png' if cfg.meta.densify else '.depth.png'
        for item, frame, side, label in ((s, pair.query, 'rgb', '.color.gtd.png'),
                                         (t, pair.target, 'dpt', '.depth.gtd.png')):
            fn = pair.path(frame, label)
            item[side + '_gtd'] = benchmark.read_depth(
                fn if fn.is_file() else pair.path(frame, suffix), cfg.meta.dpt_scale)
        gt = benchmark.ground_truth(pair, cfg)
        if len(kept):
            a, b = ev.eval_pair('rgb', 'dpt', s, t, kept)
            dist = np.linalg.norm(a @ gt[:3, :3].T + gt[:3, 3] - b, axis=1)
            ir = float((dist < cfg.eval.ir.thres).mean()) if len(a) else 0.0
            correct = int((dist < cfg.eval.ir.thres).sum())
        else:
            ir, correct = 0.0, 0
        rre, rte = compute_T_err(gt, T)
        rows.append(dict(pair=list(pair.key), edges=int(len(kept)), matched=int(len(pps)),
                         ir=ir, correct=correct,
                         fmr=bool(ir > 0.05),
                         rr=bool(rre < cfg.eval.rr.r_thres and rte < cfg.eval.rr.t_thres),
                         rre=float(rre), rte=float(rte)))
        if idx % 50 == 0:
            print(args.dataset, idx, len(pairs), flush=True)
    succ = [r for r in rows if r['rr']]
    summary = dict(pairs=len(rows), rr=len(succ), rr_rate=len(succ) / len(rows),
                   ir=float(np.mean([r['ir'] for r in rows])),
                   inl=float(np.mean([r['correct'] for r in rows])),
                   fmr=float(np.mean([r['fmr'] for r in rows])),
                   rre=float(np.mean([r['rre'] for r in succ])) if succ else None,
                   rte=float(np.mean([r['rte'] for r in succ])) if succ else None)
    (ROOT / args.out).write_text(json.dumps(dict(summary=summary, rows=rows), indent=1) + '\n')
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
