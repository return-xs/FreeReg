"""Summary of the corrected outdoor re-check (v2).

Per dataset and per frame offset: success counts for fusion/plain/norm/sparse,
paired win/loss between fusion and sparse, oracle upper bound, identity
baseline, and selection timing (wall time is supplied by the caller).
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from config import gen_config
from freereg_anchor import benchmark
from freereg_da3.pose_fix import enable as enable_pose_fix, valid_pose
from freereg_geometry_fusion.pilot import select_pairs
from utils.r_eval import compute_T_err

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--candidates', required=True)
    ap.add_argument('--picks', required=True)
    ap.add_argument('--datasets', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--dump-seconds', type=float, default=0.0)
    ap.add_argument('--apply-seconds', type=float, default=0.0)
    args = ap.parse_args()
    enable_pose_fix()
    datasets = args.datasets.split(',')
    cand = json.loads((ROOT / args.candidates).read_text())
    pick_dir = Path(args.picks).parent / (Path(args.picks).name + '_picks')
    methods = ['fusion', 'plain', 'norm', 'sparse']
    picks = {m: json.loads((ROOT / pick_dir / f'picks_{m}.json').read_text()) for m in methods}
    out = {}
    for ds in datasets:
        cfg = gen_config(str(ROOT / 'config' / (ds + '.yaml')))
        pairs = list(select_pairs(cfg, 'full'))
        per = {m: [] for m in methods}
        oracle = 0
        identity = 0
        offsets = defaultdict(lambda: {m: [] for m in methods})
        for p in pairs:
            key = f'{ds}|{p.scene.name}|{p.query}|{p.target}'
            gt = benchmark.ground_truth(p, cfg)
            re, te = compute_T_err(gt, np.eye(4))
            identity += int(re < cfg.eval.rr.r_thres and te < cfg.eval.rr.t_thres)
            rec = cand.get(key)
            by_arm = {}
            if rec:
                for c in rec['candidates']:
                    if valid_pose(np.asarray(c['T'])):
                        by_arm[(c['arm'], int(c['seed']))] = c
            ok_any = False
            if rec:
                for c in rec['candidates']:
                    Tc = np.asarray(c['T'], float)
                    if not valid_pose(Tc):
                        continue
                    rrec, rtec = compute_T_err(gt, Tc)
                    if rrec < cfg.eval.rr.r_thres and rtec < cfg.eval.rr.t_thres:
                        ok_any = True
                        break
            off = int(p.target) - int(p.query)
            for m in methods:
                src = picks[m].get(key)
                hit = by_arm.get((src['arm'], int(src['seed']))) if src else None
                if hit is None:
                    val = dict(rr=False, rre=None, rte=None)
                else:
                    rre, rte = compute_T_err(gt, np.asarray(hit['T'], float))
                    val = dict(rr=bool(rre < cfg.eval.rr.r_thres and rte < cfg.eval.rr.t_thres),
                               rre=float(rre), rte=float(rte))
                per[m].append(val)
                offsets[off][m].append(val)
            oracle += int(ok_any)
        summary = {}
        for m in methods:
            succ = [r for r in per[m] if r['rr']]
            summary[m] = dict(
                n=len(per[m]), rr=len(succ), rate=len(succ) / max(1, len(per[m])),
                rre=float(np.mean([r['rre'] for r in succ])) if succ else None,
                rte=float(np.mean([r['rte'] for r in succ])) if succ else None)
        fusion_only = sum(1 for a, b in zip(per['fusion'], per['sparse'])
                          if a['rr'] and not b['rr'])
        sparse_only = sum(1 for a, b in zip(per['fusion'], per['sparse'])
                          if b['rr'] and not a['rr'])
        by_off = {}
        for off in sorted(offsets):
            by_off[off] = {m: int(sum(r['rr'] for r in offsets[off][m]))
                           for m in methods}
            by_off[off]['n'] = len(offsets[off][methods[0]])
        out[ds] = dict(summary=summary, fusion_only=fusion_only,
                       sparse_only=sparse_only, oracle=oracle, n=len(pairs),
                       identity=identity, by_offset=by_off)
        print(ds, 'n', len(pairs), {m: summary[m]['rr'] for m in methods},
              'fusion_only', fusion_only, 'sparse_only', sparse_only,
              'oracle', oracle, 'identity', identity, 'by_offset', by_off)
    if args.dump_seconds:
        out['timing'] = dict(dump_seconds=args.dump_seconds,
                             apply_seconds=args.apply_seconds,
                             pairs=sum(out[d]['n'] for d in datasets))
    (ROOT / args.out).write_text(json.dumps(out, indent=1) + '\n')


if __name__ == '__main__':
    main()
