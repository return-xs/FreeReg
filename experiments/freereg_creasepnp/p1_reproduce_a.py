"""P1: reproduce the clean A arm from the frozen holdout cache.

Input : output/matchanything/strict_holdout_cache_roma.pkl
        (24 ScanNet holdout pairs; FreeReg edges + RoMa matches + GT for scoring)
Config: experiments/freereg_roma_fuse/tuned_config.json ("roma", frozen 2026-12-01)
Output: output/freereg_creasepnp/p1_reproduce_a.json

The cache is GT-free except the 'gt' field, which is used only by compute_T_err.
No matching model is run here; this checks that the solver + cache reproduce
the historical 24/24, 2.68 deg / 0.107 m (mean over 3 seeds, success-only).
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, '.')
from experiments.freereg_fuse2match.fuse import fuse_solve  # noqa: E402
from utils.r_eval import compute_T_err  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / 'output/matchanything/strict_holdout_cache_roma.pkl'
CFG = json.loads((ROOT / 'experiments/freereg_roma_fuse/tuned_config.json').read_text())
OUT = ROOT / 'output/freereg_creasepnp'
OUT.mkdir(parents=True, exist_ok=True)


def run_seed(data, seed):
    p = dict(CFG['roma'])
    p['seed'] = seed
    rows = []
    for e in data['scannet']:
        T, info = fuse_solve(
            e['su'], e['tu'], e['tx'], e['u0'], e['u1'], e['Xma'], e['conf'], e['K'],
            thresh=20.0, iters=p['iters'], seed=seed, weighted=True,
            stages=(10.0, 5.0), bonus=p['bonus'], penalty=p['penalty'],
            budget=p['budget'], r_src=p['r_src'], r_tgt=p['r_tgt'],
            support_gamma=p['support_gamma'], weighted_refine=p['weighted_refine'])
        if T is None:
            rows.append(dict(pair=e['pair'], ok=False, rre=None, rte=None))
            continue
        rre, rte = compute_T_err(e['gt'], T)
        ok = bool(rre < e['rr'][0] and rte < e['rr'][1])
        rows.append(dict(pair=e['pair'], ok=ok, rre=float(rre), rte=float(rte),
                         n_fr=len(e['su']), n_ma=len(e['u0'])))
    ok = [r for r in rows if r['ok']]
    return dict(seed=seed, n=len(rows), rr=len(ok),
                rre=float(np.mean([r['rre'] for r in ok])) if ok else None,
                rte=float(np.mean([r['rte'] for r in ok])) if ok else None,
                rows=rows)


def main():
    data = pickle.load(open(CACHE, 'rb'))
    out = [run_seed(data, s) for s in (0, 1, 2)]
    for o in out:
        print('seed %d  %d/%d  RRE %.2f  RTE %.3f' %
              (o['seed'], o['rr'], o['n'], o['rre'] or -1, o['rte'] or -1))
    hist = json.load(open(ROOT / 'output/matchanything/strict_holdout_roma_final_rows.json'))
    h_ok = [h for h in hist if h['rr']]
    print('historical seeds: ' + '  '.join(
        f"{h['seed']}:{h['rr']}/{h['n']} {h['rre']:.2f}/{h['rte']:.3f}" for h in hist))
    json.dump(dict(reproduced=out, historical=hist), open(OUT / 'p1_reproduce_a.json', 'w'), indent=1)
    print('saved', OUT / 'p1_reproduce_a.json')


if __name__ == '__main__':
    main()
