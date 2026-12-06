"""Frozen pair lists for a split, so every scorer uses the same denominator."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / 'output/matchanything/full_pairs.json'


def build(split, datasets=('scannet', 'kitti', '3dmatch')):
    sys.path.insert(0, str(ROOT))
    from config import gen_config
    from experiments.freereg_anchor import benchmark
    out = {}
    for ds in datasets:
        cfg = gen_config(str(ROOT / 'config' / (ds + '.yaml')))
        out[ds] = [dict(pair=list(p.key), dataset=ds) for p in benchmark.pairs(cfg)]
    return out


def load():
    return json.loads(MANIFEST.read_text())


def keys(m, datasets):
    return [f"{ds}|{r['pair'][0]}|{r['pair'][1]}|{r['pair'][2]}"
            for ds in datasets for r in m.get(ds, [])]


def fill_missing(cand, m, datasets):
    """Return cand plus empty candidate records for every manifest pair."""
    out = dict(cand)
    for k in keys(m, datasets):
        if k not in out:
            ds, scene, q, t = k.split('|')
            out[k] = dict(pair=[scene, q, t], dataset=ds, candidates=[])
    return out


if __name__ == '__main__':
    m = build('full')
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(m, indent=1) + '\n')
    for ds in m:
        print(ds, len(m[ds]))
