"""Summarize the 48-pair UniCorrn pilot per repeat (no fractional averaging)."""
import json
import sys
from pathlib import Path

p = Path(sys.argv[1] if len(sys.argv) > 1 else
         'output/freereg_unicorrn/eval_48.json')
rows = json.loads(p.read_text())
reps = len(rows[0]['arms']['A']['reps'])

for ds in ['3dmatch', 'scannet', 'kitti']:
    sub = [r for r in rows if r['ds'] == ds]
    if not sub:
        continue
    print(f'== {ds} ({len(sub)} pairs)')
    for arm in ['A', 'B', 'C', 'Aw']:
        per = [sum(r['arms'][arm]['reps'][k]['ok'] for r in sub) for k in range(reps)]
        print(f'  {arm}: per-rep {per}')
    for arm in ['B', 'C', 'Aw']:
        for k in range(reps):
            rec = sum(1 for r in sub if r['arms'][arm]['reps'][k]['ok'] and not r['arms']['A']['reps'][k]['ok'])
            lose = sum(1 for r in sub if r['arms']['A']['reps'][k]['ok'] and not r['arms'][arm]['reps'][k]['ok'])
            print(f'  {arm}-A rep{k}: recover {rec} lose {lose} net {rec-lose}')
    for k in range(reps):
        rec = sum(1 for r in sub if r['arms']['C']['reps'][k]['ok'] and not r['arms']['B']['reps'][k]['ok'])
        lose = sum(1 for r in sub if r['arms']['B']['reps'][k]['ok'] and not r['arms']['C']['reps'][k]['ok'])
        print(f'  C-B rep{k}: recover {rec} lose {lose} net {rec-lose}')
    for k in range(reps):
        rec = sum(1 for r in sub if r['arms']['C']['reps'][k]['ok'] and not r['arms']['Aw']['reps'][k]['ok'])
        lose = sum(1 for r in sub if r['arms']['Aw']['reps'][k]['ok'] and not r['arms']['C']['reps'][k]['ok'])
        print(f'  C-Aw rep{k}: recover {rec} lose {lose} net {rec-lose}')
    # controls vs hard
    for label in ['baseline_success', 'pool_missing']:
        lab = [r for r in sub if r['label'] == label]
        if not lab:
            continue
        print(f'  [{label} n={len(lab)}]')
        for arm in ['A', 'B', 'C', 'Aw']:
            per = [sum(r['arms'][arm]['reps'][k]['ok'] for r in lab) for k in range(reps)]
            print(f'    {arm}: {per}')
