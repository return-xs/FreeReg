"""Summarize A vs A+L (point-line constraint)."""
import glob
import json

import numpy as np

rows = []
for f in sorted(glob.glob('idea-stage/pilots/e9_pointline_pair*.json')):
    rows += json.load(open(f))
print('rows', len(rows))
for cfg in ('A', 'A+L'):
    sub = [r for r in rows if r['cfg'] == cfg]
    ok = sum(1 for r in sub if r.get('rre') is not None
             and r['rre'] <= 5 and r.get('rte_t', 9) <= 0.1)
    rres = [r['rre'] for r in sub if r.get('rre') is not None]
    rtes = [r['rte_t'] for r in sub if r.get('rte_t') is not None]
    print(f'{cfg}: ok {ok}/{len(sub)} | median RRE {np.median(rres):.2f} '
          f'| median RTE {np.median(rtes):.3f}')

print('\nper view:')
for v in ('gt', 'rotx5', 'roty5', 't0_0.1'):
    line = []
    for cfg in ('A', 'A+L'):
        sub = [r for r in rows if r['cfg'] == cfg and r['view'] == v]
        ok = sum(1 for r in sub if r.get('rre') is not None
                 and r['rre'] <= 5 and r.get('rte_t', 9) <= 0.1)
        line.append(f'{cfg}:{ok}/{len(sub)}')
    print(v, ' '.join(line))

# per pair GT view comparison
print('\nGT view per pair:')
for pi in range(7):
    try:
        r = json.load(open(f'idea-stage/pilots/e9_pointline_pair{pi}.json'))
    except FileNotFoundError:
        continue
    g = {x['cfg']: x for x in r if x['view'] == 'gt'}
    def s(x):
        if not x or x.get('rre') is None:
            return 'n/a'
        return f"{x['rre']:.2f}°/{x['rte_t']:.3f}m"
    print(pi, 'A', s(g.get('A')), '| A+L', s(g.get('A+L')),
          '| line_frac', round(g.get('A+L', {}).get('line_frac', 0), 2))
