"""Pilot: per-pair dynamic fusion budget vs the frozen global budget.

The frozen fusion gives the matcher edges a fixed weight budget. Here the
budget is scaled by the pair's cross-source support fraction (how many matcher
edges agree with a FreeReg edge): low support -> smaller matcher budget, high
support -> full budget. Both variants use the same edges, seeds and render
selector; only the budget rule differs.
"""
import argparse
import json
import pickle
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from config import gen_config
from freereg_anchor import benchmark
from freereg_da3.pose_fix import enable as enable_pose_fix, valid_pose
from freereg_fuse2match.fuse import (build_weights, cross_source_support,
                                     pose_matrix, weighted_ransac)
from freereg_geometry_fusion.pilot import select_pairs
from freereg_pnp_hier.solve import refine_stages, refine_stages_weighted
from freereg_renderverify.candidates import matcher_edges, sparse_score
from freereg_renderverify.render_score import improved_score, load_cloud
from freereg_roma_fuse.pipeline import CONFIG as TUNED
from utils.r_eval import compute_T_err

ROOT = Path(__file__).resolve().parents[2]
CACHE = None
INDEX = {}
CFG = {}
PAIRS = {}


def init(cache_path, split, datasets):
    global CACHE, INDEX
    enable_pose_fix()
    CACHE = pickle.load(open(cache_path, 'rb'))
    INDEX = {(ds, tuple(r['pair'])): r for ds, rows in CACHE.items() for r in rows}
    for ds in datasets:
        cfg = gen_config(str(ROOT / 'config' / (ds + '.yaml')))
        CFG[ds] = cfg
        for p in select_pairs(cfg, split):
            PAIRS[f'{ds}|{p.scene.name}|{p.query}|{p.target}'] = p


def solve(uv, X, K, w, seed, weighted_refine, iters=2000):
    raw, _ = weighted_ransac(uv, X, K, w, thresh=20.0, iters=iters, seed=seed)
    if raw is None:
        return None
    if weighted_refine:
        rv, tv, _ = refine_stages_weighted(uv, X, K, raw[0], raw[1], w, stages=(10.0, 5.0))
    else:
        rv, tv, _ = refine_stages(uv, X, K, raw[0], raw[1], stages=(10.0, 5.0))
    return pose_matrix(rv, tv)


def work(key):
    ds = key.split('|')[0]
    p, cfg = PAIRS[key], CFG[ds]
    rec = INDEX[(ds, tuple(key.split('|')[1:]))]
    par = TUNED['roma']
    u0, u1, Xma, cc = matcher_edges(rec, 'roma', par['conf'], par['cap'])
    if len(u0) < 6:
        return None
    support = cross_source_support(rec['su'], rec['tu'], u0, u1,
                                   r_src=par['r_src'], r_tgt=par['r_tgt'])
    sup_frac = float(np.mean(support))
    X = np.vstack([rec['tx'], Xma])
    variants = {}
    for name, budget in (('global', par['budget']),
                         ('dynamic', par['budget'] * (0.25 + 0.75 * sup_frac))):
        uv, tu, w, _ = build_weights(rec['su'], rec['tu'], u0, u1, cc, support,
                                     bonus=par['bonus'], penalty=par['penalty'],
                                     budget=budget,
                                     support_gamma=par['support_gamma'])
        if w[len(rec['su']):].sum() <= 0:
            uv, w, Xu = rec['su'], np.ones(len(rec['su'])), rec['tx']
        else:
            Xu = X
        Ts = [solve(uv, Xu, rec['K'], w, s, par['weighted_refine']) for s in range(4)]
        variants[name] = [T for T in Ts if T is not None and valid_pose(T)]
    gt = benchmark.ground_truth(p, cfg)
    rr = (cfg.eval.rr.r_thres, cfg.eval.rr.t_thres)
    stage = ROOT / f'output/freereg_da3/strict-full-{ds}'
    s = torch.load(stage / p.scene.name / 'feat' / (p.query + '.feat.pth'), map_location='cpu')
    tt = torch.load(stage / p.scene.name / 'feat' / (p.target + '.feat.pth'), map_location='cpu')
    zs = np.load(s['zoe_fn']).astype(np.float64)
    K = np.asarray(cfg.meta.rgb_intrinsic, np.float64)
    cloud = load_cloud(tt['dpt_fn'].replace('.dense.depth.png', '.depth.png'),
                       np.asarray(cfg.meta.dpt_intrinsic), cfg.meta.dpt_scale)
    out = dict(key=key, ds=ds, sup_frac=sup_frac)
    for name, Ts in variants.items():
        if not Ts:
            out[name] = dict(render_ok=False, oracle_ok=False, best_render=1.0)
            continue
        scores = [improved_score(T, cloud, K, zs, grid=2, tiles=4, margin=0.10,
                                 viol_w=0.0)['score'] for T in Ts]
        best = int(np.argmin(scores))
        rre, rte = compute_T_err(gt, Ts[best])
        oracle = False
        for T in Ts:
            e1, e2 = compute_T_err(gt, T)
            oracle = oracle or (e1 < rr[0] and e2 < rr[1])
        out[name] = dict(render_ok=bool(rre < rr[0] and rte < rr[1]),
                         oracle_ok=bool(oracle), best_render=float(scores[best]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cache', required=True)
    ap.add_argument('--split', default='full')
    ap.add_argument('--datasets', default='scannet,kitti')
    ap.add_argument('--limit', type=int, default=600)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    dss = args.datasets.split(',')
    # use the same pair ordering as the cache
    import pickle
    data = pickle.load(open(args.cache, 'rb'))
    pick = []
    for ds in dss:
        rows = data[ds]
        stride = max(1, len(rows) // max(1, args.limit // len(dss)))
        pick += [f"{ds}|{r['pair'][0]}|{r['pair'][1]}|{r['pair'][2]}" for r in rows[::stride]]
    pick = pick[:args.limit]
    with Pool(args.workers, initializer=init,
              initargs=(args.cache, args.split, dss)) as pool:
        rows = [r for r in pool.map(work, pick, chunksize=4) if r]
    Path(args.out).write_text(json.dumps(rows) + '\n')
    for name in ('global', 'dynamic'):
        ok = np.mean([r[name]['render_ok'] for r in rows])
        orc = np.mean([r[name]['oracle_ok'] for r in rows])
        print(name, 'render %.4f oracle %.4f' % (ok, orc))
    for ds in dss:
        sub = [r for r in rows if r['ds'] == ds]
        print(ds, 'n', len(sub), {name: round(float(np.mean([r[name]['render_ok'] for r in sub])), 4)
                                  for name in ('global', 'dynamic')})


if __name__ == '__main__':
    main()
