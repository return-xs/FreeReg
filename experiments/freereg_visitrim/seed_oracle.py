"""Does the pool-missing gap come from too few RANSAC seeds?

For every pair where the frozen 24-candidate pool has no success, re-solve the
same stored edge sets with more seeds (8 per arm) and check whether any new
pose succeeds. Arms: FreeReg tau=0.3, tau=0.2, RoMa, EfficientLoFTR.

If more seeds recover a meaningful fraction, the pool is seed-limited; if not,
the stored edges themselves are insufficient.
"""
import argparse
import json
import pickle
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from config import gen_config  # noqa: E402
from experiments.freereg_anchor import benchmark  # noqa: E402
from experiments.freereg_geometry_fusion.pilot import select_pairs  # noqa: E402
from experiments.freereg_fuse2match.fuse import weighted_ransac, pose_matrix  # noqa: E402
from experiments.freereg_pnp_hier.solve import refine_stages  # noqa: E402
from utils.r_eval import compute_T_err  # noqa: E402


def solve(uv, X, K, w, seed, iters, weighted_refine):
    raw, _ = weighted_ransac(uv, X, K, w, thresh=20.0, iters=iters, seed=seed)
    if raw is None:
        return None
    rv, tv, _ = refine_stages(uv, X, K, raw[0], raw[1], stages=(10.0, 5.0))
    return pose_matrix(rv, tv)

STAGE = {'3dmatch': 'output/freereg_da3/strict-full-3dmatch',
         'scannet': 'output/freereg_da3/strict-full-scannet',
         'kitti': 'output/freereg_da3/strict-full-kitti'}
CACHE = {'3dmatch': ('output/matchanything/full_cache_roma_3dmatch.pkl',
                     'output/matchanything/full_cache_eloftr_3dmatch.pkl'),
         'scannet': ('output/matchanything/full_cache_roma_scannet.pkl',
                     'output/matchanything/full_cache_eloftr_scannet.pkl'),
         'kitti': ('output/matchanything/full_cache_roma_kitti.pkl',
                   'output/matchanything/full_cache_eloftr_kitti.pkl')}
RR = {'3dmatch': (20.0, 0.5), 'scannet': (20.0, 0.5), 'kitti': (10.0, 4.0)}
# tuned_config.json (2026-12-01): roma conf/cap, eloftr conf/cap
TUNED = {'roma': {'conf': 0.1, 'cap': 500}, 'eloftr': {'conf': 0.05, 'cap': 200}}

_ROMA, _ELO = {}, {}


def matcher_edges(r, name, conf, cap):
    m = r['conf'] >= conf
    u0, X = r['u0'][m], r['Xma'][m]
    if len(u0) > cap:
        idx = np.random.default_rng(0).choice(len(u0), cap, replace=False)
        u0, X = u0[idx], X[idx]
    return np.asarray(u0, float), np.asarray(X, float)


def work(task):
    key, ds, arm, nseeds = task
    r = _ROMA[ds][key]
    e = _ELO[ds][key]
    if arm == 'fr':
        uv, X = np.asarray(r['su'], float), np.asarray(r['tx'], float)
    elif arm == 'fr02':
        uv, X = np.asarray(r['su02'], float), np.asarray(r['tx02'], float)
    elif arm == 'roma':
        p = TUNED['roma']
        uv, X = matcher_edges(r, 'roma', p['conf'], p['cap'])
    elif arm == 'eloftr':
        p = TUNED['eloftr']
        uv, X = matcher_edges(e, 'eloftr', p['conf'], p['cap'])
    else:
        raise ValueError(arm)
    K = np.asarray(r['K'], float)
    gt = np.asarray(r['gt'], float)
    if len(uv) < 5:
        return key, ds, arm, 0, len(uv), 0
    best = 0
    for seed in range(nseeds):
        T = solve(uv, X, K, np.ones(len(uv)), seed, 1500, False)
        if T is None:
            continue
        rre, rte = compute_T_err(gt, T)
        if rre < RR[ds][0] and rte < RR[ds][1]:
            best = 1
            break
    return key, ds, arm, best, len(uv), 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--datasets', default='3dmatch,scannet')
    ap.add_argument('--seeds', type=int, default=8)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    rows = []
    for f in ('output/matchanything/three_expert_rows_disp.json',
              'output/matchanything/three_expert_rows_3d_disp.json'):
        rows += json.loads((ROOT / f).read_text())
    fails = [r for r in rows if r['ds'] in args.datasets.split(',') and not any(r['ok'])]
    tasks = [(r['key'], r['ds'], a, args.seeds) for r in fails
             for a in ('fr', 'fr02', 'roma', 'eloftr')]
    if args.limit:
        tasks = tasks[:args.limit]
    for ds in args.datasets.split(','):
        with open(ROOT / CACHE[ds][0], 'rb') as f:
            _ROMA[ds] = {f"{ds}|{x['pair'][0]}|{x['pair'][1]}|{x['pair'][2]}": x
                         for x in pickle.load(f)[ds]}
        with open(ROOT / CACHE[ds][1], 'rb') as f:
            _ELO[ds] = {f"{ds}|{x['pair'][0]}|{x['pair'][1]}|{x['pair'][2]}": x
                        for x in pickle.load(f)[ds]}
    print('pairs', len(fails), 'tasks', len(tasks), flush=True)
    ctx = get_context('fork')
    with ctx.Pool(args.workers) as pool:
        res = pool.map(work, tasks, chunksize=4)
    out = {}
    for key, ds, arm, ok, n, _ in res:
        d = out.setdefault(ds, {}).setdefault(arm, dict(pairs=set(), ok=set(), edges=[]))
        d['pairs'].add(key)
        d['edges'].append(n)
        if ok:
            d['ok'].add(key)
    summary = {}
    for ds, arms in out.items():
        summary[ds] = {}
        for arm, d in arms.items():
            summary[ds][arm] = dict(pairs=len(d['pairs']), solved=len(d['ok']),
                                    median_edges=float(np.median(d['edges'])))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=1) + '\n')
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
