"""GT-pose render diagnostic for pairs where no candidate succeeds.

Question: are the remaining failures (a) a search/matching problem -- some
pose explains the source depth but no candidate reaches it -- or (b) a data /
visibility problem -- even the ground-truth pose cannot explain the source
depth (occlusion, depth error, dynamic content)?

For every requested pair this computes, under the ground-truth pose:
  score      improved tile-equal log-depth error (same scorer as the method)
  norm_score scale-normalised variant
  cov        fraction of source pixels covered by the rendered cloud
  occ        fraction of covered pixels behind the source depth (possible occlusion)
  viol       fraction in front of the source depth (free-space violation)
  gt_sparse  reprojection inliers (5 px) of the stored correspondences at GT

Read-only, CPU only, uses stored features and depths. Ground truth is used for
diagnosis only, never inside a deployable method.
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
from freereg_anchor import benchmark  # noqa: E402
from freereg_geometry_fusion.pilot import select_pairs  # noqa: E402
from freereg_renderverify.render_score import (  # noqa: E402
    improved_score, load_cloud, project_render, zbuffer)

STAGE = {ds: f'output/freereg_da3/strict-full-{ds}'
         for ds in ('3dmatch', 'scannet', 'kitti')}


def gt_sparse_inliers(T, uv, X, K, th=5.0):
    if uv is None or len(uv) < 5:
        return 0
    Ti = np.linalg.inv(T)
    Xs = X @ Ti[:3, :3].T + Ti[:3, 3]
    z = Xs[:, 2]
    ok = z > 1e-3
    u = np.stack([Xs[:, 0] / np.maximum(z, 1e-9) * K[0, 0] + K[0, 2],
                  Xs[:, 1] / np.maximum(z, 1e-9) * K[1, 1] + K[1, 2]], 1)
    err = np.linalg.norm(u - uv, axis=1)
    return int(np.sum((err < th) & ok))


def norm_score(T, cloud, K, zs, grid=2, tiles=4, min_pts=8):
    g = grid
    z = zs[::g, ::g]
    Ks = np.array([[K[0, 0] / g, 0, K[0, 2] / g],
                   [0, K[1, 1] / g, K[1, 2] / g], [0, 0, 1.0]])
    u, zz = project_render(T, cloud, Ks)
    rend, _ = zbuffer(u, zz, Ks, z.shape)
    both = np.isfinite(rend) & (z > 0) & (rend > 0)
    if both.sum() < 50:
        return 10.0
    scale = float(np.median(z[both] / rend[both]))
    zr = rend * scale
    H, W = z.shape
    th, tw = max(1, H // tiles), max(1, W // tiles)
    errs = []
    for iy in range(tiles):
        for ix in range(tiles):
            sl = both[iy * th:(iy + 1) * th, ix * tw:(ix + 1) * tw]
            if sl.sum() < min_pts:
                continue
            e = np.abs(np.log(np.maximum(zr[iy * th:(iy + 1) * th, ix * tw:(ix + 1) * tw][sl], 1e-6) /
                              np.maximum(z[iy * th:(iy + 1) * th, ix * tw:(ix + 1) * tw][sl], 1e-6)))
            errs.append(float(np.median(e)))
    if len(errs) < 2:
        return 10.0
    arr = np.sort(errs)
    return float(np.mean(arr[:max(1, int(0.8 * len(arr)))]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--rows', default='output/matchanything/three_expert_rows_3d_disp.json,'
                                      'output/matchanything/three_expert_rows_disp.json')
    ap.add_argument('--datasets', default='3dmatch,scannet')
    ap.add_argument('--mode', choices=['fail', 'good', 'all'], default='fail')
    ap.add_argument('--good-sample', type=int, default=200, help='controls sampled from good pairs')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    cfgs, stages, pairs, caches = {}, {}, {}, {}
    for ds in args.datasets.split(','):
        cfgs[ds] = gen_config(str(ROOT / 'config' / (ds + '.yaml')))
        stages[ds] = ROOT / STAGE[ds]
        for p in select_pairs(cfgs[ds], 'full'):
            pairs[f'{ds}|{p.scene.name}|{p.query}|{p.target}'] = p
        cpath = ROOT / f'output/matchanything/full_cache_roma_{ds}.pkl'
        caches[ds] = {}
        if cpath.is_file():
            import pickle
            raw = pickle.load(cpath.open('rb')).get(ds, [])
            for x in raw:
                caches[ds][f"{ds}|{x['pair'][0]}|{x['pair'][1]}|{x['pair'][2]}"] = x

    rows = []
    for f in args.rows.split(','):
        rows += json.loads(Path(f).read_text())
    rows = [r for r in rows if r['ds'] in cfgs]
    fail = [r for r in rows if not any(r['ok'])]
    good = [r for r in rows if any(r['ok'])]
    rng = np.random.default_rng(0)
    if args.mode == 'fail':
        todo = fail
    elif args.mode == 'good':
        todo = list(rng.choice(len(good), min(args.good_sample, len(good)), replace=False))
        todo = [good[i] for i in todo]
    else:
        take = list(rng.choice(len(good), min(args.good_sample, len(good)), replace=False))
        todo = fail + [good[i] for i in take]
    if args.limit:
        todo = todo[:args.limit]

    out = []
    for n, r in enumerate(todo):
        ds = r['ds']
        p = pairs[r['key']]
        cfg, stage = cfgs[ds], stages[ds]
        gt = benchmark.ground_truth(p, cfg)
        rr = (cfg.eval.rr.r_thres, cfg.eval.rr.t_thres)
        q = torch.load(stage / p.scene.name / 'feat' / (p.query + '.feat.pth'),
                       map_location='cpu')
        t = torch.load(stage / p.scene.name / 'feat' / (p.target + '.feat.pth'),
                       map_location='cpu')
        zs = np.load(q['zoe_fn']).astype(np.float64)
        K = np.asarray(cfg.meta.rgb_intrinsic, np.float64)
        dpt_fn = t['dpt_fn'].replace('.dense.depth.png', '.depth.png')
        cloud = load_cloud(dpt_fn, np.asarray(cfg.meta.dpt_intrinsic, np.float64),
                           cfg.meta.dpt_scale)
        sc = improved_score(gt, cloud, K, zs, grid=2, tiles=4)
        ns = norm_score(gt, cloud, K, zs)
        c = caches[ds].get(r['key'])
        gs = gt_sparse_inliers(gt, None if c is None else np.asarray(c['su'], float),
                               None if c is None else np.asarray(c['tx'], float), K)
        out.append(dict(key=r['key'], ds=ds, group=('fail' if not any(r['ok']) else 'good'),
                        log_depth=float(r['log_depth']),
                        gt_score=float(sc['score']), gt_norm=float(ns),
                        gt_cov=float(sc['cov']), gt_occ=float(sc['occ']),
                        gt_viol=float(sc['viol']), gt_tiles=int(sc['tiles_ok']),
                        best_plain=float(min(r['plain'])) if r['plain'] else 10.0,
                        best_norm=float(min(r['norm'])) if r['norm'] else 10.0,
                        max_sparse=int(max(r['sparse'])) if r['sparse'] else 0,
                        gt_sparse=gs))
        if (n + 1) % 50 == 0:
            print(n + 1, 'done', flush=True)
    Path(args.out).write_text(json.dumps(out, indent=1) + '\n')
    print('wrote', args.out, len(out))


if __name__ == '__main__':
    main()
