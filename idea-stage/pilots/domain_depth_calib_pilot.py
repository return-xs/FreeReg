"""Read-only pilot: does a frozen domain-level depth calibration improve the
render expert's candidate ranking?

Protocol
  fit   : one monotone curve ratio(d_mono/d_lidar) per domain, from the
          existing same-frame depth-ratio bins (80 frames per domain).
  test  : recompute the normalised render score on the saved candidate pools,
          once with raw source depth and once with calibrated source depth,
          and compare top-1 and the rank of the correct candidate.

The curve is fitted on domain A and tested on domain B (KITTI-DC <-> KITTI
Odometry), never per pair. This is a mechanism pilot, not a full system run.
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
from freereg_geometry_fusion.pilot import select_pairs  # noqa: E402
from freereg_renderverify.render_score import load_cloud, project_render, zbuffer  # noqa: E402
from freereg_hybrid_weight.hybrid import DEFAULT, hybrid_pick  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

GRID, TILES, MIN_PTS, MIN_TILES = 2, 4, 8, 4
BIN_CENTERS = np.array([2.5, 7.5, 15.0, 30.0, 60.0])
BIN_KEYS = ['0-5', '5-10', '10-20', '20-40', '40-80']

STAGE = {
    'kitti': 'output/freereg_da3/strict-full-kitti',
    'kitti_odom00': 'output/freereg_da3/strict-full-kitti_odom00',
    'kitti_odom05': 'output/freereg_da3/strict-full-kitti_odom05',
    'kitti_odom07': 'output/freereg_da3/strict-full-kitti_odom07',
}
CANDS = {
    'kitti': 'output/matchanything/full_cand.json',
    'kitti_odom00': 'output/matchanything/full_cand_kitti_odom2.json',
    'kitti_odom05': 'output/matchanything/full_cand_kitti_odom2.json',
    'kitti_odom07': 'output/matchanything/full_cand_kitti_odom2.json',
}
ROWS = ['output/matchanything/three_expert_rows_disp.json',
        'output/matchanything/three_expert_rows_kitti_odom2_disp.json']

_CFGS, _PAIRS, _CANDS = {}, {}, {}


def curve_from_bins(path):
    d = json.loads((ROOT / path).read_text())['bins']
    ys = np.array([d[k]['med'] if d[k]['med'] is not None else np.nan
                   for k in BIN_KEYS], float)
    idx = np.isfinite(ys)
    if idx.sum() < 2:
        raise SystemExit(f'not enough bins in {path}')
    return BIN_CENTERS[idx], ys[idx]


def calibrate(zs, centers, ratios):
    """d_corr = d_mono / ratio(d_mono), monotone interpolation in log depth."""
    out = zs.copy()
    v = zs > 0
    ld = np.log(np.maximum(zs[v], 1e-6))
    r = np.interp(ld, np.log(centers), ratios, left=ratios[0], right=ratios[-1])
    out[v] = zs[v] / np.maximum(r, 1e-3)
    return out


def norm_score(T, cloud, K, zs):
    z = zs[::GRID, ::GRID]
    Ks = np.array([[K[0, 0] / GRID, 0, K[0, 2] / GRID],
                   [0, K[1, 1] / GRID, K[1, 2] / GRID], [0, 0, 1.0]])
    u, zz = project_render(T, cloud, Ks)
    rend, _ = zbuffer(u, zz, Ks, z.shape)
    both = np.isfinite(rend) & (z > 0) & (rend > 0)
    if both.sum() < 50:
        return 10.0
    s = float(np.median(z[both] / rend[both]))
    zr = rend * s
    H, W = z.shape
    th, tw = max(1, H // TILES), max(1, W // TILES)
    errs = []
    for iy in range(TILES):
        for ix in range(TILES):
            sl = both[iy * th:(iy + 1) * th, ix * tw:(ix + 1) * tw]
            if sl.sum() < MIN_PTS:
                continue
            e = np.abs(np.log(np.maximum(zr[iy * th:(iy + 1) * th,
                                            ix * tw:(ix + 1) * tw][sl], 1e-6) /
                              np.maximum(z[iy * th:(iy + 1) * th,
                                           ix * tw:(ix + 1) * tw][sl], 1e-6)))
            errs.append(float(np.median(e)))
    if len(errs) < MIN_TILES:
        return 10.0
    arr = np.sort(errs)
    return float(np.mean(arr[:max(1, int(0.8 * len(arr)))]))


def ranks(v):
    return rankdata(np.asarray(v, float), method='average') - 1.0


def pick(score, sparse):
    return int(np.lexsort((np.arange(len(sparse)), -np.asarray(sparse, float),
                           np.asarray(score, float)))[0])


def _init(fit_centers, fit_ratios):
    global _FIT_CENTERS, _FIT_RATIOS
    _FIT_CENTERS, _FIT_RATIOS = fit_centers, fit_ratios
    for ds, stage in STAGE.items():
        _CFGS[ds] = gen_config(str(ROOT / 'config' / (ds + '.yaml')))
        _CANDS[ds] = json.loads((ROOT / CANDS[ds]).read_text())
        for p in select_pairs(_CFGS[ds], 'full'):
            _PAIRS[f'{ds}|{p.scene.name}|{p.query}|{p.target}'] = p


def _work(item):
    key, row = item
    ds = row['ds']
    p = _PAIRS[key]
    stage = ROOT / STAGE[ds]
    q = torch.load(stage / p.scene.name / 'feat' / (p.query + '.feat.pth'),
                   map_location='cpu')
    t = torch.load(stage / p.scene.name / 'feat' / (p.target + '.feat.pth'),
                   map_location='cpu')
    zs = np.load(q['zoe_fn']).astype(np.float64)
    zc = calibrate(zs, _FIT_CENTERS, _FIT_RATIOS)
    K = np.asarray(_CFGS[ds].meta.rgb_intrinsic, np.float64)
    cloud = load_cloud(t['dpt_fn'].replace('.dense.depth.png', '.depth.png'),
                       np.asarray(_CFGS[ds].meta.dpt_intrinsic, np.float64),
                       _CFGS[ds].meta.dpt_scale)
    raw, cal = [], []
    for c in _CANDS[ds].get(key, {}).get('candidates', []):
        T = np.asarray(c['T'], float)
        raw.append(norm_score(T, cloud, K, zs))
        cal.append(norm_score(T, cloud, K, zc))
    return key, np.asarray(raw), np.asarray(cal)


def correct_rank(score, ok):
    order = np.argsort(np.asarray(score, float))
    for r, i in enumerate(order):
        if ok[i]:
            return r
    return len(ok)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--fit', choices=['kitti', 'odom'], required=True)
    ap.add_argument('--test', choices=['kitti', 'odom'], required=True)
    ap.add_argument('--workers', type=int, default=24)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    fit_path = {'kitti': 'output/matchanything/depth_scale_kitti.json',
                'odom': 'output/matchanything/depth_scale_odom.json'}[args.fit]
    centers, ratios = curve_from_bins(fit_path)

    rows = []
    for f in ROWS:
        rows += json.loads((ROOT / f).read_text())
    if args.test == 'kitti':
        rows = [r for r in rows if r['ds'] == 'kitti']
    else:
        rows = [r for r in rows if r['ds'].startswith('kitti_odom')]
    if args.limit:
        rows = rows[:args.limit]
    print(f'fit={args.fit} test={args.test} pairs={len(rows)}', flush=True)

    items = [(r['key'], r) for r in rows]
    ctx = get_context('fork')
    with ctx.Pool(args.workers, initializer=_init, initargs=(centers, ratios)) as pool:
        scored = {k: (r, c) for k, r, c in pool.map(_work, items, chunksize=8)}

    out = []
    for r in rows:
        key = r['key']
        if key not in scored:
            continue
        raw, cal = scored[key]
        ok = np.asarray(r['ok'], bool)
        sparse = np.asarray(r['sparse'], float)
        sup = np.asarray(r['sup'], float)
        hyb, _ = hybrid_pick(r, dict(DEFAULT, support_w=0.02))
        near = r['log_depth'] < 1.2
        fr = lambda s: ranks(s) if near else 0.5 * ranks(s) + 0.5 * ranks(sparse) - 0.02 * np.log1p(sup)
        rec = dict(key=key, ds=r['ds'], near=bool(near), n=len(ok), oracle=bool(ok.any()),
                   hybrid=int(ok[hyb]), hybrid_idx=int(hyb),
                   raw_norm=int(ok[pick(raw, sparse)]), cal_norm=int(ok[pick(cal, sparse)]),
                   raw_fuse=int(ok[pick(fr(raw), sparse)]), cal_fuse=int(ok[pick(fr(cal), sparse)]),
                   raw_rank=correct_rank(raw, ok), cal_rank=correct_rank(cal, ok))
        out.append(rec)

    def summarize(S):
        return dict(n=len(S), oracle=sum(x['oracle'] for x in S),
                    hybrid=sum(x['hybrid'] for x in S),
                    raw_norm=sum(x['raw_norm'] for x in S),
                    cal_norm=sum(x['cal_norm'] for x in S),
                    raw_fuse=sum(x['raw_fuse'] for x in S),
                    cal_fuse=sum(x['cal_fuse'] for x in S),
                    cal_recover_norm=sum(1 for x in S if x['cal_norm'] and not x['raw_norm']),
                    cal_lose_norm=sum(1 for x in S if x['raw_norm'] and not x['cal_norm']),
                    cal_recover_fuse=sum(1 for x in S if x['cal_fuse'] and not x['raw_fuse']),
                    cal_lose_fuse=sum(1 for x in S if x['raw_fuse'] and not x['cal_fuse']),
                    raw_rank_med=float(np.median([x['raw_rank'] for x in S])),
                    cal_rank_med=float(np.median([x['cal_rank'] for x in S])))
    payload = dict(fit=args.fit, test=args.test,
                   curve=dict(centers=centers.tolist(), ratios=ratios.tolist()),
                   total=summarize(out),
                   per_dataset={ds: summarize([x for x in out if x['ds'] == ds])
                                for ds in sorted(set(x['ds'] for x in out))},
                   rows=out)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=1) + '\n')
    print(json.dumps(dict(total=payload['total'], per_dataset=payload['per_dataset']), indent=1))


if __name__ == '__main__':
    main()
