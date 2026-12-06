"""Reference IR/IN/FMR on the raw mutual-NN match set (before scale pruning).

This is the quantity comparable to FreeReg's Table 1: the paper reports IR/IN
on its full matched set, not on a pruned subset. Sampling every k-th pair keeps
it cheap; the number is a dataset-level reference, not a selector result.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from config import gen_config
from experiments.freereg_anchor import benchmark
from experiments.freereg_geometry_fusion.pilot import select_pairs

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--split', default='full')
    ap.add_argument('--stage', required=True)
    ap.add_argument('--limit', type=int, default=300)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    cfg = gen_config(str(ROOT / 'config' / (args.dataset + '.yaml')))
    pairs = list(select_pairs(cfg, args.split))
    stride = max(1, len(pairs) // args.limit)
    stage = ROOT / args.stage
    irs, ins, ns = [], [], []
    for p in pairs[::stride][:args.limit]:
        fn = stage / 'da3' / p.scene.name / (p.query + '-' + p.target + '.trans.npz')
        if not fn.is_file():
            continue
        pps = np.load(fn, allow_pickle=True)['pps']
        s = torch.load(stage / p.scene.name / 'feat' / (p.query + '.feat.pth'), map_location='cpu')
        t = torch.load(stage / p.scene.name / 'feat' / (p.target + '.feat.pth'), map_location='cpu')
        su = np.round(np.asarray(s['rgb_kpts_uv'])[pps[:, 0]]).astype(int)
        tu = np.round(np.asarray(t['dpt_kpts_uv'])[pps[:, 1]]).astype(int)
        row = benchmark.scores(p, cfg, None, su, tu)
        irs.append(row['ir'])
        ins.append(row['ir'] * row['matched_with_gt'])
        ns.append(len(pps))
    out = dict(dataset=args.dataset, pairs=len(irs), sampled_from=len(pairs),
               ir=float(np.mean(irs)), ir_median=float(np.median(irs)),
               inl=float(np.mean(ins)), n_matches=float(np.mean(ns)),
               fmr=float(np.mean(np.array(irs) > 0.05)))
    args.out.write_text(json.dumps(out, indent=1) + '\n')
    print(out)


if __name__ == '__main__':
    main()
