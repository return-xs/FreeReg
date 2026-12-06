"""Turn saved per-selector picks into per-pair success flags.

Reads the candidate file and the picks written by consensus_select, resolves
each picked arm/seed to its pose, and returns whether the pose passes the
dataset RR thresholds. Used to compute flips for selectors that evaluate.py
does not cover (consensus, combo).
"""
import argparse
import json
from pathlib import Path

import numpy as np

from config import gen_config
from experiments.freereg_anchor import benchmark
from experiments.freereg_da3.pose_fix import enable as enable_pose_fix, valid_pose
from experiments.freereg_geometry_fusion.pilot import select_pairs
from utils.r_eval import compute_T_err

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--split', default='full')
    ap.add_argument('--candidates', type=Path, required=True)
    ap.add_argument('--picks', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    enable_pose_fix()
    cand = json.loads(args.candidates.read_text())
    picks = json.loads(args.picks.read_text())
    pairs = {}
    for ds in ('3dmatch', 'kitti', 'scannet'):
        cfg = gen_config(str(ROOT / 'config' / (ds + '.yaml')))
        for p in select_pairs(cfg, args.split):
            pairs[f'{ds}|{p.scene.name}|{p.query}|{p.target}'] = (p, cfg)
    out = {}
    for key, sel in picks.items():
        p, cfg = pairs[key]
        gt = benchmark.ground_truth(p, cfg)
        rec = cand.get(key, {'candidates': []})
        row = {}
        for name, pick in sel.items():
            hit = [c for c in rec['candidates']
                   if c['arm'] == pick['arm'] and c['seed'] == pick['seed']]
            if not hit:
                row[name] = False
                continue
            T = np.asarray(hit[0]['T'], np.float64)
            if not valid_pose(T):
                row[name] = False
                continue
            rre, rte = compute_T_err(gt, T)
            row[name] = bool(rre < cfg.eval.rr.r_thres and rte < cfg.eval.rr.t_thres)
        out[key] = row
    args.out.write_text(json.dumps(out) + '\n')
    print({m: sum(r.get(m, False) for r in out.values())
           for m in ('render', 'consensus', 'combo')})


if __name__ == '__main__':
    main()
