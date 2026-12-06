"""Independent scoring of saved PnP-pilot poses.

Reads the per-pair `.npz` files written by `pnp_pilot.py --save-dir`, loads each
pair's dataset ground truth, and recomputes success / RRE / RTE from the saved
pose matrices only. This is the save -> reload -> score check for the module.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from config import gen_config
from freereg_anchor import benchmark
from freereg_da3.pose_fix import enable as enable_pose_fix, valid_pose
from freereg_geometry_fusion.pilot import select_pairs
from utils.r_eval import compute_T_err

ROOT = Path(__file__).resolve().parents[2]


def score_Ts(Ts, gt, cfg):
    ok, rres, rtes = 0, [], []
    for T in Ts:
        if not np.isfinite(T).all() or not valid_pose(T):
            continue
        rre, rte = compute_T_err(gt, T)
        rres.append(rre)
        rtes.append(rte)
        ok += bool(rre < cfg.eval.rr.r_thres and rte < cfg.eval.rr.t_thres)
    return dict(runs=len(Ts), valid=len(rres), ok=ok,
                rr=ok >= len(Ts) // 2 + 1,
                rre=float(np.median(rres)) if rres else float('nan'),
                rte=float(np.median(rtes)) if rtes else float('nan'))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--saved-dir', type=Path, required=True)
    ap.add_argument('--split', choices=['development', 'confirmation'], default='development')
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    enable_pose_fix()
    results = {}
    for ds in ('3dmatch', 'kitti', 'scannet'):
        cfg = gen_config(str(ROOT / 'config' / (ds + '.yaml')))
        by_key = {tuple(p.key): p for p in select_pairs(cfg, args.split)}
        rows = []
        for fn in sorted((args.saved_dir / args.split).glob(ds + '-*.npz')):
            z = np.load(fn, allow_pickle=False)
            key = tuple(str(x) for x in z['pair'])
            pair = by_key[key]
            gt = benchmark.ground_truth(pair, cfg)
            row = dict(file=fn.name, pair=list(key), kept=int(len(z['kept'])),
                       thresh=float(z['thresh'][0]), repeats=int(z['repeats'][0]),
                       ir=float(z['ir'][0]), eval_matches=int(z['eval_matches'][0]))
            for arm, key_T in (('three', 'T_three'), ('pnp', 'T_pnp')):
                row[arm] = score_Ts(z[key_T], gt, cfg)
            rows.append(row)
        results[ds] = rows
        for arm in ('three', 'pnp'):
            print('%-8s %-4s RR %2d/%2d RRE %.2f RTE %.3f'
                  % (ds, arm, sum(r[arm]['rr'] for r in rows), len(rows),
                     np.nanmean([r[arm]['rre'] for r in rows]),
                     np.nanmean([r[arm]['rte'] for r in rows])))
    args.out.write_text(json.dumps(results, indent=1) + '\n')


if __name__ == '__main__':
    main()
