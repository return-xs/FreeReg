"""Measure the cost of candidate generation and render scoring against a single
FreeReg solve, on cached edges (matcher forward passes are not included).

This answers the "within 3x FreeReg" budget question for the selection stage.
"""
import argparse
import pickle
import time
from pathlib import Path

import numpy as np
import torch

from config import gen_config
from experiments.freereg_da3.pose_fix import enable as enable_pose_fix
from experiments.freereg_geometry_fusion.pilot import select_pairs
from experiments.freereg_renderverify.candidates import pair_candidates, solve, sparse_score
from experiments.freereg_renderverify.render_score import improved_score, load_cloud

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--split', default='novel')
    ap.add_argument('--dataset', default='scannet')
    ap.add_argument('--pair', required=True, help='scene:q:t')
    ap.add_argument('--seeds', type=int, default=4)
    args = ap.parse_args()
    enable_pose_fix()
    with open(ROOT / f'output/matchanything/strict_{args.split}_cache_roma.pkl', 'rb') as f:
        roma = pickle.load(f)
    with open(ROOT / f'output/matchanything/strict_{args.split}_cache_eloftr.pkl', 'rb') as f:
        eloftr = pickle.load(f)
    scene, q, t = args.pair.split(':')
    r = [x for x in roma[args.dataset] if tuple(x['pair']) == (scene, q, t)][0]
    rr = [x for x in eloftr[args.dataset] if tuple(x['pair']) == (scene, q, t)][0]
    cfg = gen_config(str(ROOT / 'config' / (args.dataset + '.yaml')))
    pair = [p for p in select_pairs(cfg, args.split)
            if p.scene.name == scene and p.query == q and p.target == t][0]
    stage = ROOT / f'output/freereg_da3/strict-{args.split}-{args.dataset}'
    s = torch.load(stage / scene / 'feat' / (q + '.feat.pth'), map_location='cpu')
    tt = torch.load(stage / scene / 'feat' / (t + '.feat.pth'), map_location='cpu')
    K = np.asarray(r['K'], np.float64)
    zs = np.load(s['zoe_fn']).astype(np.float64)
    cloud = load_cloud(tt['dpt_fn'].replace('.dense.depth.png', '.depth.png'),
                       np.asarray(cfg.meta.dpt_intrinsic), cfg.meta.dpt_scale)

    best = 1e9
    for _ in range(3):
        t0 = time.perf_counter()
        T = solve(r['su'], r['tx'], K, np.ones(len(r['su'])), 0, 2000, False)
        sparse_score(T, r['su'], r['tx'], K, np.ones(len(r['su'])))
        best = min(best, time.perf_counter() - t0)
    fr_solve = best

    t0 = time.perf_counter()
    cands = pair_candidates(r, r, rr, list(range(args.seeds)), 2000)
    gen = time.perf_counter() - t0

    t0 = time.perf_counter()
    scores = []
    for c in cands:
        sc = improved_score(c['T'], cloud, K, zs, grid=2, tiles=4, margin=0.10,
                            viol_w=0.0, visible_only=False)['score']
        scores.append(sc)
    render = time.perf_counter() - t0

    t0 = time.perf_counter()
    load_cloud(tt['dpt_fn'].replace('.dense.depth.png', '.depth.png'),
               np.asarray(cfg.meta.dpt_intrinsic), cfg.meta.dpt_scale)
    cloud_build = time.perf_counter() - t0

    total = gen + render + cloud_build
    print(f'pair {pair.key} candidates {len(cands)}')
    print(f'FreeReg single solve          {fr_solve*1000:8.1f} ms  (ratio 1.00x)')
    print(f'multi-arm candidate generation {gen*1000:8.1f} ms  (ratio {gen/fr_solve:5.1f}x)')
    print(f'render scoring {len(cands)} poses {render*1000:8.1f} ms  (ratio {render/fr_solve:5.1f}x)')
    print(f'target cloud build            {cloud_build*1000:8.1f} ms  (ratio {cloud_build/fr_solve:5.1f}x)')
    print(f'selection stage total         {total*1000:8.1f} ms  (ratio {total/fr_solve:5.1f}x)')


if __name__ == '__main__':
    main()
