"""Summarize corrected E10 (2 association protocols x 3 seeds).

A cell = (pair, view, config). stable = >=2/3 seeds pass; strict = 3/3.
"""
import glob
import json
import re

import numpy as np

by = {}
prots = set()
for f in glob.glob('experiments/freereg_sparse_match/e10_pair*_seed*_*.json'):
    m = re.search(r'e10_pair(\d+)_seed(\d+)_(\w+)\.json', f)
    pi, sd, proto = int(m.group(1)), int(m.group(2)), m.group(3)
    prots.add(proto)
    for r in json.load(open(f)):
        by.setdefault((proto, pi, r['view'], r['cfg']), {})[sd] = r
seeds = [0, 1, 2]

for proto in sorted(prots):
    print(f'\n== protocol {proto} ==')
    for cfg in ('A_LoFTR', 'B_RoMa'):
        for tag, rk, tk in (('raw', 'rre', 'rte_t'), ('refit', 'rre_ref', 'rte_t_ref'),
                            ('refit+line', 'rre_L', 'rte_t_L')):
            cells = [d for (p, pi, v, c), d in by.items() if p == proto and c == cfg]
            strict = stable = 0
            vals = []
            for d in cells:
                oks = []
                for sd in seeds:
                    r = d.get(sd)
                    if r is None or r.get(rk) is None:
                        oks.append(False)
                    else:
                        oks.append(r[rk] <= 5 and r.get(tk, 9) <= 0.1)
                        vals.append((r[rk], r.get(tk)))
                strict += all(oks); stable += sum(oks) >= 2
            rre = np.median([v[0] for v in vals]) if vals else float('nan')
            rte = np.median([v[1] for v in vals]) if vals else float('nan')
            print(f'{cfg:8s} {tag:11s} strict {strict:2d} stable {stable:2d}/28 '
                  f'| median {rre:5.2f}/{rte:.3f}')

    print('per view, B_RoMa refit stable /7:')
    for v in ('gt', 'rotx5', 'roty5', 't0_0.1'):
        cells = [(pi, d) for (p, pi, vv, c), d in by.items()
                 if p == proto and c == 'B_RoMa' and vv == v]
        n = 0
        for pi, d in cells:
            oks = [bool(d.get(sd)) and d[sd].get('rre_ref') is not None
                   and d[sd]['rre_ref'] <= 5 and d[sd].get('rte_t_ref', 9) <= 0.1
                   for sd in seeds]
            n += sum(oks) >= 2
        print(v, f'{n}/{len(cells)}')

print('\nGT view per pair, B_RoMa refit (median RRE/RTE, seeds passing):')
for proto in sorted(prots):
    print(f'-- {proto}')
    for pi in range(7):
        cells = [d for (p, pp, v, c), d in by.items()
                 if p == proto and pp == pi and v == 'gt' and c == 'B_RoMa']
        if not cells:
            continue
        d = cells[0]
        vals = [(d[sd]['rre_ref'], d[sd]['rte_t_ref']) for sd in seeds
                if sd in d and d[sd].get('rre_ref') is not None]
        if vals:
            print(pi, f"{np.median([x[0] for x in vals]):5.1f}/"
                     f"{np.median([x[1] for x in vals]):.3f}",
                  sum(1 for x in vals if x[0] <= 5 and x[1] <= 0.1), '/3 seeds')
        else:
            print(pi, 'n/a')
