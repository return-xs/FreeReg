"""Full-pool comparison: current hybrid selector vs plain-trim render score.

For every frozen pair, re-score the saved candidates with a plain truncated
render cost (ignore both tails, scale fitted once per candidate), then compare
three selectors on the same candidate pool and the same ground-truth labels:

  hybrid      reproduced current rule (rank fusion with the saved scores)
  trim_top1   lowest plain-trim score
  trim_sparse trim + sparse rank fusion (near: trim only; far: 0.5/0.5 - support)

Output: per-dataset success counts, recover/lose, and pool-oracle breakdown.
CPU only; parallel over pairs.
"""
import argparse
import json
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from config import gen_config  # noqa: E402
from experiments.freereg_anchor import benchmark  # noqa: E402
from experiments.freereg_geometry_fusion.pilot import select_pairs  # noqa: E402
from experiments.freereg_renderverify.render_score import load_cloud, project_render, zbuffer  # noqa: E402
from experiments.freereg_hybrid_weight.hybrid import DEFAULT, hybrid_pick  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

TAU = 0.15
GRID = 2
TILES = 4
MIN_PTS = 8
MIN_TILES = 4

STAGE = {'scannet': 'output/freereg_da3/strict-full-scannet',
         'kitti': 'output/freereg_da3/strict-full-kitti',
         '3dmatch': 'output/freereg_da3/strict-full-3dmatch',
         'kitti_odom00': 'output/freereg_da3/strict-full-kitti_odom00',
         'kitti_odom05': 'output/freereg_da3/strict-full-kitti_odom05',
         'kitti_odom07': 'output/freereg_da3/strict-full-kitti_odom07'}

ROWS = ['output/matchanything/three_expert_rows_disp.json',
        'output/matchanything/three_expert_rows_3d_disp.json',
        'output/matchanything/three_expert_rows_kitti_odom2_disp.json']
CANDS = {'scannet': 'output/matchanything/full_cand.json',
         'kitti': 'output/matchanything/full_cand.json',
         '3dmatch': 'output/matchanything/full_cand_3dmatch.json',
         'kitti_odom00': 'output/matchanything/full_cand_kitti_odom2.json',
         'kitti_odom05': 'output/matchanything/full_cand_kitti_odom2.json',
         'kitti_odom07': 'output/matchanything/full_cand_kitti_odom2.json'}

_CFGS, _PAIRS, _CANDS = {}, {}, {}


def _init():
    global _CFGS, _PAIRS, _CANDS
    for ds, stage in STAGE.items():
        _CFGS[ds] = gen_config(str(ROOT / 'config' / (ds + '.yaml')))
        _CANDS[ds] = json.loads((ROOT / CANDS[ds]).read_text())
        for p in select_pairs(_CFGS[ds], 'full'):
            _PAIRS[f'{ds}|{p.scene.name}|{p.query}|{p.target}'] = p


def _score_one(T, cloud, K, zs):
    z = zs[::GRID, ::GRID]
    Ks = np.array([[K[0, 0] / GRID, 0, K[0, 2] / GRID],
                   [0, K[1, 1] / GRID, K[1, 2] / GRID], [0, 0, 1.0]])
    u, zz = project_render(T, cloud, Ks)
    rend, _ = zbuffer(u, zz, Ks, z.shape)
    both = np.isfinite(rend) & (z > 0) & (rend > 0)
    if both.sum() < 50:
        return 10.0
    s = float(np.median(z[both] / rend[both]))
    mask = both
    for _ in range(5):
        e = np.abs(np.log(np.maximum(rend * s, 1e-9) / np.maximum(z, 1e-9)))
        mask = both & (e < TAU)
        if mask.sum() < 50:
            break
        s = float(np.median(z[mask] / rend[mask]))
    e = np.abs(np.log(np.maximum(rend * s, 1e-9) / np.maximum(z, 1e-9)))
    cost = np.minimum(e, TAU)
    H, W = z.shape
    th, tw = max(1, H // TILES), max(1, W // TILES)
    vals = []
    for iy in range(TILES):
        for ix in range(TILES):
            sl = both[iy * th:(iy + 1) * th, ix * tw:(ix + 1) * tw]
            if sl.sum() < MIN_PTS:
                continue
            vals.append(float(np.median(cost[iy * th:(iy + 1) * th, ix * tw:(ix + 1) * tw][sl])))
    if len(vals) < MIN_TILES:
        return 10.0
    return float(np.mean(vals))


def _work(key):
    ds = key.split('|')[0]
    p = _PAIRS[key]
    cfg = _CFGS[ds]
    stage = ROOT / STAGE[ds]
    q = torch.load(stage / p.scene.name / 'feat' / (p.query + '.feat.pth'), map_location='cpu')
    t = torch.load(stage / p.scene.name / 'feat' / (p.target + '.feat.pth'), map_location='cpu')
    zs = np.load(q['zoe_fn']).astype(np.float64)
    K = np.asarray(cfg.meta.rgb_intrinsic, np.float64)
    cloud = load_cloud(t['dpt_fn'].replace('.dense.depth.png', '.depth.png'),
                       np.asarray(cfg.meta.dpt_intrinsic, np.float64), cfg.meta.dpt_scale)
    out = []
    for c in _CANDS[ds].get(key, {}).get('candidates', []):
        out.append(_score_one(np.asarray(c['T'], float), cloud, K, zs))
    return key, out


def ranks(v, lower=True):
    x = np.asarray(v, float)
    if not lower:
        x = -x
    return rankdata(x, method='average') - 1.0


def pick(score, sparse):
    return int(np.lexsort((np.arange(len(sparse)), -np.asarray(sparse, float), np.asarray(score, float)))[0])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--workers', type=int, default=24)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--datasets', default='scannet,kitti,3dmatch,kitti_odom00,kitti_odom05,kitti_odom07')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    rows = []
    for f in ROWS:
        rows += json.loads((ROOT / f).read_text())
    keep = set(args.datasets.split(','))
    rows = [r for r in rows if r['ds'] in keep]
    if args.limit:
        rows = rows[:args.limit]
    keys = [r['key'] for r in rows]
    print('pairs', len(keys), flush=True)

    ctx = get_context('fork')
    with ctx.Pool(args.workers, initializer=_init) as pool:
        scored = dict(pool.map(_work, keys, chunksize=8))

    out = []
    for r in rows:
        key = r['key']
        sc = scored.get(key)
        if sc is None or len(sc) != len(r['ok']):
            continue
        trim = np.asarray(sc, float)
        sparse = np.asarray(r['sparse'], float)
        sup = np.asarray(r['sup'], float)
        ok = np.asarray(r['ok'], bool)
        try:
            hyb, _ = hybrid_pick(r, dict(DEFAULT, support_w=0.02))
        except Exception:
            continue
        i_trim = pick(trim, sparse)
        if r['log_depth'] < 1.2:
            fused = ranks(trim, True)
        else:
            fused = 0.5 * ranks(trim, True) + 0.5 * ranks(sparse, False) - 0.02 * np.log1p(sup)
        i_fuse = pick(fused, sparse)
        out.append(dict(key=key, ds=r['ds'], n=len(ok), oracle=bool(ok.any()),
                        hybrid=int(ok[hyb]), trim=int(ok[i_trim]), fuse=int(ok[i_fuse]),
                        hybrid_idx=hyb, trim_idx=i_trim, fuse_idx=i_fuse))
    summ = {}
    for ds in sorted(set(x['ds'] for x in out)):
        S = [x for x in out if x['ds'] == ds]
        n = len(S)
        summ[ds] = dict(n=n,
                        hybrid=sum(x['hybrid'] for x in S),
                        trim=sum(x['trim'] for x in S),
                        fuse=sum(x['fuse'] for x in S),
                        oracle=sum(x['oracle'] for x in S),
                        trim_recover=sum(1 for x in S if x['trim'] and not x['hybrid']),
                        trim_lose=sum(1 for x in S if x['hybrid'] and not x['trim']),
                        fuse_recover=sum(1 for x in S if x['fuse'] and not x['hybrid']),
                        fuse_lose=sum(1 for x in S if x['hybrid'] and not x['fuse']))
    total = dict(n=sum(v['n'] for v in summ.values()),
                 hybrid=sum(v['hybrid'] for v in summ.values()),
                 trim=sum(v['trim'] for v in summ.values()),
                 fuse=sum(v['fuse'] for v in summ.values()),
                 oracle=sum(v['oracle'] for v in summ.values()),
                 trim_recover=sum(v['trim_recover'] for v in summ.values()),
                 trim_lose=sum(v['trim_lose'] for v in summ.values()),
                 fuse_recover=sum(v['fuse_recover'] for v in summ.values()),
                 fuse_lose=sum(v['fuse_lose'] for v in summ.values()))
    payload = dict(params=dict(tau=TAU, grid=GRID, tiles=TILES, min_pts=MIN_PTS, min_tiles=MIN_TILES),
                   total=total, per_dataset=summ, rows=out)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=1) + '\n')
    print(json.dumps(dict(total=total, per_dataset=summ), indent=1))


if __name__ == '__main__':
    main()
