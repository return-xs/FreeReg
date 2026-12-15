"""P0: finite-crease applicability over the 24 ScanNet holdout pairs.

Uses the same connected-patch operator as p0_connected_creases.py, on the
target measured depth of every cached A-arm pair. No GT in the probe.
Output: output/freereg_creasepnp/p0_holdout_creases.json
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, '.')
from experiments.freereg_creasepnp.p0_connected_creases import creases_from_components  # noqa: E402

ROOT = Path('.').resolve()
OUT = ROOT / 'output/freereg_creasepnp'
K_DPT = np.array([[574.541, 0, 322.522], [0, 577.584, 238.559], [0, 0, 1]], float)


def main():
    data = pickle.load(open(ROOT / 'output/matchanything/strict_holdout_cache_roma.pkl', 'rb'))
    rows = []
    for e in data['scannet']:
        scene, src, tgt = e['pair']
        dp = ROOT / 'data/scannet' / scene / 'query' / f'{tgt}.dense.depth.png'
        D = np.array(Image.open(dp)).astype(np.float32) / 1000.0
        D[D < 0.05] = 0
        D[D > 80] = 0
        try:
            cr, comps, C = creases_from_components(D, K_DPT)
        except Exception as ex:  # noqa: BLE001
            print('ERR', scene, tgt, repr(ex), flush=True)
            continue
        axes = len({tuple(np.round(np.abs(c['dir']), 1)) for c in cr})
        length = float(sum(c['length'] for c in cr))
        row = dict(scene=scene, src=src, tgt=tgt,
                   n_components=len(comps), finite_creases=len(cr), axes=axes,
                   length=round(length, 2),
                   both_side_ok=sum(1 for c in cr if min(c['side_a'], c['side_b']) >= 20),
                   applicable=bool(axes >= 4 and length >= 3.0),
                   med_rms=round(float(np.median([c['rms'] for c in cr])) if cr else -1, 3),
                   creases=[{k: c[k] for k in ('labels', 'ang', 'length', 'rms', 'side_a', 'side_b')} for c in cr])
        rows.append(row)
        print(json.dumps({k: row[k] for k in ('scene', 'src', 'tgt', 'n_components',
                                              'finite_creases', 'axes', 'length', 'applicable')}), flush=True)
    json.dump(rows, open(OUT / 'p0_holdout_creases.json', 'w'), indent=1)
    n = len(rows)
    na = sum(r['applicable'] for r in rows)
    print(f'applicable {na}/{n} = {na/max(n,1):.2f}')
    print('saved', OUT / 'p0_holdout_creases.json')


if __name__ == '__main__':
    main()
