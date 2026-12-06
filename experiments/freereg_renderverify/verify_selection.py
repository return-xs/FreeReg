"""Independent evaluation of saved selections.

Reads the poses written by `consensus_select.py --out-poses`, recomputes the
pose error against the benchmark ground truth in a fresh process, and reports
success counts and success-only means. The denominator is a frozen pair list:
for `full` it comes from the manifest, otherwise from the datasets present in
the selection. A pair with no saved pose counts as a failure.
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
    ap.add_argument('--split', choices=['tune', 'holdout', 'novel', 'full'], required=True)
    ap.add_argument('--poses', type=Path, required=True)
    ap.add_argument('--datasets', default='scannet,kitti',
                    help='datasets in the frozen full-pair denominator')
    ap.add_argument('--out', type=Path, default=None)
    args = ap.parse_args()
    enable_pose_fix()
    sel = json.loads(args.poses.read_text())
    by_key = {}
    for key, rec in sel.items():
        k = f"{rec['dataset']}|{rec['pair'][0]}|{rec['pair'][1]}|{rec['pair'][2]}"
        by_key[k] = rec
    datasets = args.datasets.split(',')
    pairs = {}
    for ds in datasets:
        cfg = gen_config(str(ROOT / 'config' / (ds + '.yaml')))
        for p in select_pairs(cfg, args.split):
            pairs[f'{ds}|{p.scene.name}|{p.query}|{p.target}'] = (p, cfg)
    from experiments.freereg_renderverify import pairset
    if args.split == 'full' and pairset.MANIFEST.is_file():
        m = pairset.load()
        in_manifest = [ds for ds in datasets if ds in m]
        expected = pairset.keys(m, in_manifest)
        expected += [k for k in pairs if k.split('|')[0] not in m]
    else:
        used = {k.split('|')[0] for k in by_key}
        expected = [k for k in pairs if k.split('|')[0] in used]
    rows, errs, missing = {}, [], []
    for key in expected:
        rec = by_key.get(key)
        if rec is None:
            missing.append(key)
            rows[key] = dict(rr=False, rre=None, rte=None)
            continue
        p, cfg = pairs[key]
        T = np.asarray(rec['T'], np.float64)
        if not valid_pose(T):
            rows[key] = dict(rr=False, rre=None, rte=None)
            continue
        gt = benchmark.ground_truth(p, cfg)
        rre, rte = compute_T_err(gt, T)
        ok = bool(rre < cfg.eval.rr.r_thres and rte < cfg.eval.rr.t_thres)
        rows[key] = dict(rr=ok, rre=float(rre), rte=float(rte))
        if ok:
            errs.append((rre, rte))
    summary = dict(rr=sum(r['rr'] for r in rows.values()), n=len(rows),
                   rre=float(np.mean([e[0] for e in errs])) if errs else None,
                   rte=float(np.mean([e[1] for e in errs])) if errs else None)
    print(summary, 'missing', len(missing))
    if args.out is not None:
        args.out.write_text(json.dumps(dict(summary=summary, rows=rows), indent=1) + '\n')


if __name__ == '__main__':
    main()
