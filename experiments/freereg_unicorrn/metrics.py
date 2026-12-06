"""Aggregate RRE/RTE, solved counts and common-success errors from eval_48.json."""
import json
import sys
from pathlib import Path

import numpy as np

p = Path(sys.argv[1] if len(sys.argv) > 1 else 'output/freereg_unicorrn/eval_48.json')
rows = json.loads(p.read_text())
reps = len(rows[0]['arms']['A']['reps'])

for ds in ['3dmatch', 'scannet', 'kitti']:
    sub = [r for r in rows if r['ds'] == ds]
    if not sub:
        continue
    print(f'== {ds} ({len(sub)})')
    for arm in ['A', 'B', 'C', 'Aw']:
        rre, rte, solved = [], [], 0
        for r in sub:
            for k in range(reps):
                x = r['arms'][arm]['reps'][k]
                if x['solved']:
                    solved += 1
                    if x['rre'] is not None:
                        rre.append(x['rre']); rte.append(x['rte'])
        # common success with A per repeat
        cr, ct, ncom = [], [], 0
        for r in sub:
            for k in range(reps):
                a = r['arms']['A']['reps'][k]
                b = r['arms'][arm]['reps'][k]
                if a['ok'] and b['ok'] and a['rre'] is not None and b['rre'] is not None:
                    cr.append(b['rre']); ct.append(b['rte']); ncom += 1
        print(f'  {arm}: solved {solved}/{len(sub)*reps} '
              f'RRE_solved {np.mean(rre) if rre else float("nan"):.2f} '
              f'RTE_solved {np.mean(rte) if rte else float("nan"):.3f} '
              f'common_n {ncom} RRE_common {np.mean(cr) if cr else float("nan"):.2f} '
              f'RTE_common {np.mean(ct) if ct else float("nan"):.3f}')
