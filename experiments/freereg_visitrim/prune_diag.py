"""Diagnostic: does tau=0.3 pruning remove true correspondences on pool-missing pairs?

For every pair, at the ground-truth pose, back-project the source pixels of the
stored FreeReg edges with the source monocular depth and count correspondences
whose 3D distance to the target point is below the dataset IR threshold.
Compare the tau=0.3 edge set (su/tx) with the tau=0.2 set (su02/tx02).

If tau=0.2 has many more true edges, pruning is a candidate bottleneck;
if both sets are already poor, the bottleneck is the matcher, not the prune.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from config import gen_config  # noqa: E402
from experiments.freereg_anchor import benchmark  # noqa: E402
from experiments.freereg_geometry_fusion.pilot import select_pairs  # noqa: E402

STAGE = {'3dmatch': 'output/freereg_da3/strict-full-3dmatch',
         'scannet': 'output/freereg_da3/strict-full-scannet',
         'kitti': 'output/freereg_da3/strict-full-kitti'}
CACHE = {'3dmatch': 'output/matchanything/full_cache_roma_3dmatch.pkl',
         'scannet': 'output/matchanything/full_cache_roma_scannet.pkl',
         'kitti': 'output/matchanything/full_cache_roma_kitti.pkl'}
THRES = {'3dmatch': 0.3, 'scannet': 0.3, 'kitti': 3.0}


def true_count(uv, tx, zs, K, gt, th):
    if uv is None or len(uv) < 3:
        return 0, 0
    ui = np.round(uv[:, 0]).astype(int)
    vi = np.round(uv[:, 1]).astype(int)
    H, W = zs.shape
    ok = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
    ui, vi, tx = ui[ok], vi[ok], tx[ok]
    z = zs[vi, ui]
    valid = z > 0
    ui, vi, tx, z = ui[valid], vi[valid], tx[valid], z[valid]
    Xs = np.stack([(ui - K[0, 2]) / K[0, 0] * z,
                   (vi - K[1, 2]) / K[1, 1] * z, z], 1)
    Xs_t = Xs @ gt[:3, :3].T + gt[:3, 3]
    d = np.linalg.norm(Xs_t - tx, axis=1)
    return int((d < th).sum()), len(d)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--datasets', default='3dmatch,scannet')
    ap.add_argument('--good-sample', type=int, default=200)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    out = []
    for ds in args.datasets.split(','):
        cfg = gen_config(str(ROOT / 'config' / (ds + '.yaml')))
        pairs = {f'{ds}|{p.scene.name}|{p.query}|{p.target}': p for p in select_pairs(cfg, 'full')}
        import pickle
        cache = pickle.load(open(ROOT / CACHE[ds], 'rb'))[ds]
        cache = {f"{ds}|{x['pair'][0]}|{x['pair'][1]}|{x['pair'][2]}": x for x in cache}
        rows = []
        for f in ('output/matchanything/three_expert_rows_disp.json',
                  'output/matchanything/three_expert_rows_3d_disp.json'):
            rows += json.loads((ROOT / f).read_text())
        rows = [r for r in rows if r['ds'] == ds]
        fails = [r for r in rows if not any(r['ok'])]
        goods = [r for r in rows if any(r['ok'])]
        rng = np.random.default_rng(0)
        take = rng.choice(len(goods), min(args.good_sample, len(goods)), replace=False)
        rows = fails + [goods[i] for i in take]
        if args.limit:
            rows = rows[:args.limit]
        print(ds, 'fails', len(fails), 'goods sampled', len(take), flush=True)
        for r in rows:
            key = r['key']
            if key not in pairs or key not in cache:
                continue
            p, c = pairs[key], cache[key]
            q = torch.load(ROOT / STAGE[ds] / p.scene.name / 'feat' / (p.query + '.feat.pth'),
                           map_location='cpu')
            zs = np.load(q['zoe_fn']).astype(np.float64)
            K = np.asarray(cfg.meta.rgb_intrinsic, np.float64)
            gt = benchmark.ground_truth(p, cfg)
            n3, m3 = true_count(np.asarray(c['su'], float), np.asarray(c['tx'], float),
                                zs, K, gt, THRES[ds])
            n2, m2 = (0, 0)
            if c.get('su02') is not None:
                n2, m2 = true_count(np.asarray(c['su02'], float), np.asarray(c['tx02'], float),
                                    zs, K, gt, THRES[ds])
            out.append(dict(key=key, ds=ds, group=('good' if any(r['ok']) else 'fail'),
                            n3=n3, m3=m3, n2=n2, m2=m2))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out) + '\n')
    for ds in sorted(set(x['ds'] for x in out)):
        for g in ('good', 'fail'):
            S = [x for x in out if x['ds'] == ds and x['group'] == g]
            if not S:
                continue
            print(ds, g, 'n', len(S),
                  'tau0.3 true/edges med', float(np.median([x['n3'] for x in S])),
                  float(np.median([x['m3'] for x in S])),
                  'tau0.2 true/edges med', float(np.median([x['n2'] for x in S])),
                  float(np.median([x['m2'] for x in S])),
                  'tau0.2 extra true med', float(np.median([x['n2'] - x['n3'] for x in S])))


if __name__ == '__main__':
    main()
