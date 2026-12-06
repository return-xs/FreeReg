"""Is the render score penalising the correct pose by counting occluded pixels?

For every pair listed by a previous gt_render_diag run, recompute the
ground-truth-pose score under three variants:

  blind   current scale-normalised tile score (all covered pixels count)
  robust  scale and tiles fitted only on pixels consistent within +-15%;
          occluded pixels (rendered behind source depth) are ignored
  carve   robust plus an explicit free-space violation penalty (rendered
          surface in front of observed depth), the space-carving constraint

Read-only diagnostic; ground truth only for diagnosis.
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
from freereg_renderverify.render_score import load_cloud, project_render, zbuffer  # noqa: E402

STAGE = {ds: f'output/freereg_da3/strict-full-{ds}'
         for ds in ('3dmatch', 'scannet', 'kitti')}


def render(T, cloud, K, zs, grid=2):
    g = grid
    z = zs[::g, ::g]
    Ks = np.array([[K[0, 0] / g, 0, K[0, 2] / g],
                   [0, K[1, 1] / g, K[1, 2] / g], [0, 0, 1.0]])
    u, zz = project_render(T, cloud, Ks)
    rend, _ = zbuffer(u, zz, Ks, z.shape)
    return z, rend


def tile_median_error(z, rend, mask, tiles=4, min_pts=8):
    H, W = z.shape
    th, tw = max(1, H // tiles), max(1, W // tiles)
    errs = []
    for iy in range(tiles):
        for ix in range(tiles):
            sl = mask[iy * th:(iy + 1) * th, ix * tw:(ix + 1) * tw]
            if sl.sum() < min_pts:
                continue
            e = np.abs(np.log(np.maximum(rend[iy * th:(iy + 1) * th, ix * tw:(ix + 1) * tw][sl], 1e-6) /
                              np.maximum(z[iy * th:(iy + 1) * th, ix * tw:(ix + 1) * tw][sl], 1e-6)))
            errs.append(float(np.median(e)))
    if len(errs) < 2:
        return 10.0, 0
    arr = np.sort(np.asarray(errs))
    return float(np.mean(arr[:max(1, int(0.8 * len(arr)))])), len(errs)


def score_variants(T, cloud, K, zs, margin=0.15):
    z, rend = render(T, cloud, K, zs)
    both = np.isfinite(rend) & (z > 0) & (rend > 0)
    out = dict(cov=float(both.mean()))
    if both.sum() < 50:
        out.update(blind=10.0, robust=10.0, carve=10.0, occ=0.0, viol=0.0, tiles=0)
        return out
    zr, zd = rend[both], z[both]
    # blind: current behaviour, scale from all covered pixels
    s0 = float(np.median(zd / zr))
    blind, _ = tile_median_error(z, rend * s0, both)
    # robust: iterate scale on consistent pixels, score on them only
    mask = both.copy()
    s = s0
    for _ in range(4):
        ratio = np.abs(np.log(np.maximum(rend * s, 1e-6) / np.maximum(z, 1e-6)))
        mask = both & (ratio < margin)
        if mask.sum() < 50:
            break
        s = float(np.median(z[mask] / rend[mask]))
    robust, tiles = tile_median_error(z, rend * s, mask)
    viol_rate = float((zr * s < zd * (1 - margin)).mean())
    occ_rate = float((zr * s > zd * (1 + margin)).mean())
    carve = robust + 1.0 * viol_rate
    out.update(blind=blind, robust=robust, carve=carve, occ=occ_rate,
               viol=viol_rate, tiles=tiles, scale=s)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--diag', required=True, help='gt_render_diag json with keys')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    prev = json.loads(Path(args.diag).read_text())
    cfgs, stages, pairs = {}, {}, {}
    for ds in sorted(set(r['ds'] for r in prev)):
        cfgs[ds] = gen_config(str(ROOT / 'config' / (ds + '.yaml')))
        stages[ds] = ROOT / STAGE[ds]
        for p in select_pairs(cfgs[ds], 'full'):
            pairs[f'{ds}|{p.scene.name}|{p.query}|{p.target}'] = p

    out = []
    for n, r in enumerate(prev):
        ds, p = r['ds'], pairs[r['key']]
        cfg, stage = cfgs[ds], stages[ds]
        gt = benchmark.ground_truth(p, cfg)
        q = torch.load(stage / p.scene.name / 'feat' / (p.query + '.feat.pth'),
                       map_location='cpu')
        t = torch.load(stage / p.scene.name / 'feat' / (p.target + '.feat.pth'),
                       map_location='cpu')
        zs = np.load(q['zoe_fn']).astype(np.float64)
        K = np.asarray(cfg.meta.rgb_intrinsic, np.float64)
        cloud = load_cloud(t['dpt_fn'].replace('.dense.depth.png', '.depth.png'),
                           np.asarray(cfg.meta.dpt_intrinsic, np.float64),
                           cfg.meta.dpt_scale)
        v = score_variants(gt, cloud, K, zs)
        out.append(dict(key=r['key'], ds=ds, group=r['group'],
                        gt_norm=r['gt_norm'], best_norm=r['best_norm'],
                        log_depth=r['log_depth'], **v))
        if (n + 1) % 100 == 0:
            print(n + 1, 'done', flush=True)
    Path(args.out).write_text(json.dumps(out, indent=1) + '\n')
    print('wrote', args.out, len(out))


if __name__ == '__main__':
    main()
