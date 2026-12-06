"""Grid-search the fusion hyperparameters on an independent development split.

Candidates (FreeReg edges + matcher edges) are cached per pair; each grid point
reuses them. Ground truth is used only for scoring, never for selection inside
the solver.
"""
import argparse
import itertools
import json
import pickle
from pathlib import Path

import cv2
import numpy as np

from config import gen_config
from freereg_anchor import benchmark
from freereg_da3.pose_fix import enable as enable_pose_fix, valid_pose
from freereg_fuse2match.fuse import (build_weights, cross_source_support,
                                     pose_matrix, weighted_ransac)
from freereg_geometry_fusion.pilot import select_pairs
from freereg_matchanything.edges import build_fused
from freereg_pnp_hier.solve import (refine_stages, refine_stages_weighted,
                                   refine_weighted, reproj_errors)
from utils.r_eval import compute_T_err

ROOT = Path(__file__).resolve().parents[2]
STAGES = {
    ('3dmatch', 'tune'): 'output/freereg_da3/tune-3dmatch',
    ('kitti', 'tune'): 'output/freereg_da3/tune-kitti',
    ('scannet', 'tune'): 'output/freereg_da3/strict-tune-scannet',
    ('3dmatch', 'holdout'): 'output/freereg_da3/holdout-3dmatch',
    ('kitti', 'holdout'): 'output/freereg_da3/holdout-kitti',
    ('scannet', 'holdout'): 'output/freereg_da3/strict-holdout-scannet',
    ('3dmatch', 'novel'): 'output/freereg_da3/strict-novel-3dmatch',
    ('kitti', 'novel'): 'output/freereg_da3/novel-kitti',
    ('scannet', 'novel'): 'output/freereg_da3/strict-novel-scannet',
    ('scannet', 'full'): 'output/freereg_da3/strict-full-scannet',
    ('kitti', 'full'): 'output/freereg_da3/strict-full-kitti',
}


def load_candidates(split, matches, matcher, cache_path, cap=500):
    if cache_path.is_file():
        with cache_path.open('rb') as f:
            return pickle.load(f)
    data = {}
    for ds in ('3dmatch', 'kitti', 'scannet'):
        cfg = gen_config(str(ROOT / 'config' / (ds + '.yaml')))
        if (ds, split) not in STAGES:
            continue
        stage = ROOT / STAGES[(ds, split)]
        rows = []
        for idx, pair in enumerate(select_pairs(cfg, split)):
            e = build_fused(cfg, stage, pair, idx, matches, ds,
                            cap=cap, conf_th=0.0, geometry='measured')
            gt = benchmark.ground_truth(pair, cfg)
            rows.append(dict(pair=list(pair.key), su=e['su'], tu=e['tu'], tx=e['tx'],
                             u0=e['u0'], u1=e['u1'], Xma=e['Xma'], conf=e['conf'],
                             gt=gt, K=np.asarray(cfg.meta.rgb_intrinsic, np.float64),
                             rr=(cfg.eval.rr.r_thres, cfg.eval.rr.t_thres)))
        if rows:
            data[ds] = rows
    with cache_path.open('wb') as f:
        pickle.dump(data, f)
    return data


def select_ma(u0, u1, Xma, conf, cap, conf_th):
    m = conf >= conf_th
    u0, u1, Xma, conf = u0[m], u1[m], Xma[m], conf[m]
    if len(conf) > cap:
        keep = np.argsort(-conf)[:cap]
        u0, u1, Xma, conf = u0[keep], u1[keep], Xma[keep], conf[keep]
    return u0, u1, Xma, conf


def pose_score(T, uv, X, K, w, th=5.0):
    Tts = np.linalg.inv(T)
    rv, _ = cv2.Rodrigues(Tts[:3, :3])
    err = reproj_errors(uv, X, K, rv, Tts[:3, 3])
    keep = err < th
    return float(w[keep].sum())


def evaluate(data, p, iters=None, collect=False):
    it = int(iters or p['iters'])
    total = 0
    n = 0
    rre = []
    rte = []
    out_rows = []
    for ds, rows in data.items():
        for r in rows:
            u0, u1, Xma, cc = select_ma(r['u0'], r['u1'], r['Xma'], r['conf'],
                                        p['cap'], p['conf'])
            support = cross_source_support(r['su'], r['tu'], u0, u1,
                                           r_src=p['r_src'], r_tgt=p['r_tgt'])
            uv, tu, w, src = build_weights(r['su'], r['tu'], u0, u1, cc, support,
                                           bonus=p['bonus'], penalty=p['penalty'],
                                           budget=p['budget'],
                                           support_gamma=p['support_gamma'],
                                           support_floor=p['support_floor'])
            X = np.vstack([r['tx'], Xma])
            if len(u0) and w[len(r['su']):].sum() <= 0:
                uv = np.asarray(r['su'], np.float64)
                tu = np.asarray(r['tu'], np.float64)
                X = np.asarray(r['tx'], np.float64)
                w = np.ones(len(r['su']), np.float64)
                src = np.zeros(len(r['su']), int)
            seeds = [p['seed'] + k for k in range(int(p.get('ensemble', 1)))]
            best = None
            for sd in seeds:
                raw, info = weighted_ransac(uv, X, r['K'], w, thresh=20.0, iters=it,
                                            seed=sd)
                if raw is None:
                    continue
                if p['weighted_refine']:
                    rv, tv, _ = refine_stages_weighted(uv, X, r['K'], raw[0], raw[1],
                                                       w, stages=(10.0, 5.0))
                else:
                    rv, tv, _ = refine_stages(uv, X, r['K'], raw[0], raw[1],
                                              stages=(10.0, 5.0))
                T = pose_matrix(rv, tv)
                if not np.isfinite(T).all():
                    continue
                sc = pose_score(T, uv, X, r['K'], w)
                if best is None or sc > best[0]:
                    best = (sc, T)
            n += 1
            if best is None:
                if collect:
                    out_rows.append(dict(dataset=ds, pair=list(r['pair']), rr=False))
                continue
            T = best[1]
            if not valid_pose(T):
                if collect:
                    out_rows.append(dict(dataset=ds, pair=list(r['pair']), rr=False))
                continue
            e1, e2 = compute_T_err(r['gt'], T)
            ok = e1 < r['rr'][0] and e2 < r['rr'][1]
            if ok:
                total += 1
                rre.append(e1)
                rte.append(e2)
            if collect:
                out_rows.append(dict(dataset=ds, pair=list(r['pair']), rr=bool(ok),
                                     rre=float(e1), rte=float(e2)))
    mean_rre = float(np.mean(rre)) if rre else 0.0
    mean_rte = float(np.mean(rte)) if rte else 0.0
    out = dict(rr=total, n=n, rre=mean_rre, rte=mean_rte)
    if collect:
        out['rows'] = out_rows
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--split', choices=['tune', 'holdout', 'novel'], required=True)
    ap.add_argument('--matcher', choices=['roma', 'eloftr'], required=True)
    ap.add_argument('--matches', type=Path, required=True)
    ap.add_argument('--cache', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--stage', choices=['coarse', 'fine', 'conf', 'cap', 'around', 'final'], required=True)
    ap.add_argument('--ensemble', type=int, default=1, help='number of RANSAC seeds per pair')
    ap.add_argument('--cache-cap', type=int, default=500)
    ap.add_argument('--init', type=Path, default=None, help='JSON from a previous stage; use its best params')
    args = ap.parse_args()
    enable_pose_fix()
    data = load_candidates(args.split, args.matches, args.matcher, args.cache,
                           cap=getattr(args, 'cache_cap', 500))
    base = dict(r_src=12.0, r_tgt=15.0, bonus=1.5, penalty=0.7, budget=1.0, support_gamma=0.0,
                support_floor=0.0, cap=500, conf=0.05, iters=800,
                weighted_refine=False, seed=0)
    if args.init is not None:
        best = json.loads(args.init.read_text())[0]['params']
        base.update({k: v for k, v in best.items() if k in base})
    base['ensemble'] = args.ensemble
    results = []
    if args.stage == 'coarse':
        grid = dict(r_src=[6.0, 8.0, 12.0, 16.0], r_tgt=[8.0, 10.0, 15.0, 20.0],
                    budget=[0.5, 0.75, 1.0], support_gamma=[0.0, 0.5, 1.0],
                    bonus=[1.5], penalty=[0.7], cap=[500], conf=[0.05],
                    support_floor=[0.0], iters=[800], weighted_refine=[False], seed=[0])
        # keep radii paired
        combos = [dict(base, r_src=a, r_tgt=b, budget=c, support_gamma=d)
                  for (a, b), c, d in itertools.product(
                      [(6, 8), (8, 10), (12, 15), (16, 20)],
                      grid['budget'], grid['support_gamma'])]
    elif args.stage == 'fine':
        combos = []
        for (a, b) in [(8, 10), (12, 15), (16, 20)]:
            for gamma in (0.5, 1.0):
                for budget in (0.75, 1.0):
                    for bonus in (1.5, 2.0):
                        for penalty in (0.5, 0.7):
                            for wr in (False, True):
                                combos.append(dict(base, r_src=a, r_tgt=b,
                                                   support_gamma=gamma, budget=budget,
                                                   bonus=bonus, penalty=penalty,
                                                   weighted_refine=wr, iters=600))
    elif args.stage == 'around':
        combos = [dict(base, r_src=a, r_tgt=b, bonus=bon, penalty=pen, iters=1000)
                  for (a, b) in [(16, 20), (20, 25), (24, 30)]
                  for bon in (2.0, 3.0) for pen in (0.7, 0.9)]
    elif args.stage == 'cap':
        confs = [0.03, 0.05, 0.08] if args.matcher == 'roma' else [0.01, 0.02, 0.03]
        combos = [dict(base, conf=c, cap=cap, iters=1000)
                  for c in confs for cap in (500, 1000)]
    elif args.stage == 'conf':
        confs = [0.01, 0.02, 0.05, 0.1] if args.matcher == 'eloftr' else [0.05, 0.1, 0.2, 0.3]
        combos = [dict(base, conf=c, cap=cap, iters=800)
                  for c in confs for cap in (200, 500)]
    else:
        combos = [dict(base, seed=s, iters=2000)
                  for s in (0, 1, 2)]
    for p in combos:
        r = evaluate(data, p)
        results.append(dict(params=p, **r))
    results.sort(key=lambda x: (-x['rr'], x['rre'], x['rte']))
    args.out.write_text(json.dumps(results[:50], indent=1) + '\n')
    if args.stage == 'final' and results:
        all_rows = []
        for x in results:
            r = evaluate(data, x['params'], collect=True)
            all_rows.append(dict(seed=x['params']['seed'], rr=r['rr'], n=r['n'],
                                 rre=r['rre'], rte=r['rte'], rows=r['rows']))
        args.out.with_name(args.out.stem + '_rows.json').write_text(
            json.dumps(all_rows, indent=1) + '\n')
    for x in results[:10]:
        print(x['rr'], '/', x['n'], 'RRE %.2f RTE %.3f' % (x['rre'], x['rte']),
              {k: x['params'][k] for k in ('r_src', 'r_tgt', 'budget', 'support_gamma',
                                           'bonus', 'penalty', 'cap', 'conf',
                                           'weighted_refine', 'iters', 'seed')})


if __name__ == '__main__':
    main()
