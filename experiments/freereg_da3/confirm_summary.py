"""Apply the frozen confirmation gates to DA3 vs DA3+prune03 on the confirmation split."""
import argparse
import json
from pathlib import Path

import numpy as np

GATES = dict(ir_drop=0.02, fmr_drop=0.08, catastrophic_baseline=0.10,
             catastrophic_after=0.05, module_seconds=0.5, total_ratio=3.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=Path('output/freereg_da3'))
    ap.add_argument('--datasets', nargs='+', default=['3dmatch', 'kitti', 'scannet'])
    ap.add_argument('--prefix', default='confirm-combine')
    args = ap.parse_args()
    rows, checks = [], []
    missing = [d for d in args.datasets
               if not (args.root / f'{args.prefix}-{d}' / 'metrics.json').is_file()]
    checks.append(('all datasets present', not missing))
    ir_wins = 0
    for ds in args.datasets:
        mpath = args.root / f'{args.prefix}-{ds}' / 'metrics.json'
        if not mpath.is_file():
            continue
        m = json.loads(mpath.read_text())
        base, new = m['summary']['da3'], m['summary']['prune03']
        ir_wins += int(new['ir'] > base['ir'])
        b = {tuple(r['pair']): r for r in m['samples']['da3']}
        n = {tuple(r['pair']): r for r in m['samples']['prune03']}
        if set(b) != set(n):
            checks.append((ds + ' same pair set', False))
        cat = [dict(pair=k, before=b[k]['ir'], after=n[k]['ir']) for k in b
               if b[k]['ir'] >= GATES['catastrophic_baseline'] and n[k]['ir'] < GATES['catastrophic_after']]
        invalid = [k for k in b if not b[k]['valid_pose'] or not n[k]['valid_pose']]
        records = m.get('records', [])
        module = [r['seconds']['prune03'] for r in records if 'seconds' in r]
        ratios = []
        for r in records:
            if 'seconds' not in r:
                continue
            s = r['seconds']
            base_total = s['match'] + s['solve']['da3']
            new_total = s['match'] + s['prune03'] + s['solve']['prune03']
            ratios.append(new_total / base_total if base_total > 0 else np.inf)
        rows.append(dict(dataset=ds, base=base, new=new, catastrophic=cat, invalid=invalid,
                         module_median=float(np.median(module)) if module else None,
                         ratio_median=float(np.median(ratios)) if ratios else None))
        print(f"{ds:8s} RR {base['rr']:.2f}->{new['rr']:.2f} IR {base['ir']:.3f}->{new['ir']:.3f} "
              f"FMR {base['fmr']:.2f}->{new['fmr']:.2f} RRE {base['rre_deg']:.2f}->{new['rre_deg']:.2f} "
              f"RTE {base['rte_m']:.3f}->{new['rte_m']:.3f} correct {base['correct']}->{new['correct']}")
        print(f"  module_median={rows[-1]['module_median']} total_ratio_median={rows[-1]['ratio_median']}")
        for c in cat:
            print('  catastrophic', c)
        for k in invalid:
            print('  invalid pose', k)
    for r in rows:
        checks.append((r['dataset'] + ' RR', r['new']['rr'] >= r['base']['rr']))
        checks.append((r['dataset'] + ' FMR', r['new']['fmr'] >= r['base']['fmr'] - GATES['fmr_drop']))
        checks.append((r['dataset'] + ' no catastrophe', not r['catastrophic']))
        checks.append((r['dataset'] + ' valid poses', not r['invalid']))
        checks.append((r['dataset'] + ' module <0.5s',
                       r['module_median'] is not None and r['module_median'] < GATES['module_seconds']))
        checks.append((r['dataset'] + ' total <3x',
                       r['ratio_median'] is not None and r['ratio_median'] < GATES['total_ratio']))
    lost = [r for r in rows if r['new']['ir'] <= r['base']['ir']]
    checks.append(('IR wins >= 2', ir_wins >= 2))
    checks.append(('IR drop <= 2 points',
                   all(r['new']['ir'] >= r['base']['ir'] - GATES['ir_drop'] for r in lost)))
    print('GATES')
    for name, ok in checks:
        print(' ', 'PASS' if ok else 'FAIL', name)
    verdict = 'CONFIRMED' if all(ok for _, ok in checks) else 'NOT CONFIRMED'
    print('VERDICT', verdict)
    return 0 if verdict == 'CONFIRMED' else 1


if __name__ == '__main__':
    raise SystemExit(main())
