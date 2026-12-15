"""Summarize A/B/C/D/E rows: pass counts, median RRE, failure modes."""
import glob
import json

import numpy as np

rows = []
for f in sorted(glob.glob('idea-stage/pilots/e9_fje_pair*.json')):
    rows += json.load(open(f))

print('rows', len(rows))
for cfg in 'ABCDE':
    sub = [r for r in rows if r['cfg'] == cfg]
    ok = 0
    rres = []
    fails = {'few': 0, 'match': 0, 'pnp': 0}
    for r in sub:
        if r.get('fail'):
            fails[r['fail']] = fails.get(r['fail'], 0) + 1
            continue
        if r.get('rre') is None:
            fails['pnp'] += 1
            continue
        rres.append(r['rre'])
        if r['rre'] <= 5 and r.get('rte_t', 9) <= 0.1:
            ok += 1
    med = float(np.median(rres)) if rres else float('nan')
    print(f'{cfg}: ok {ok}/{len(sub)} | median RRE {med:.2f} | fails {fails}')

print('\nper view:')
for v in ('gt', 'rotx5', 'roty5', 't0_0.1'):
    line = []
    for cfg in 'ABCDE':
        sub = [r for r in rows if r['cfg'] == cfg and r['view'] == v]
        ok = sum(1 for r in sub if r.get('rre') is not None
                 and r['rre'] <= 5 and r.get('rte_t', 9) <= 0.1)
        line.append(f'{cfg}:{ok}/{len(sub)}')
    print(v, ' '.join(line))
