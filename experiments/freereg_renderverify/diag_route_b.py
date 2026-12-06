"""Route B diagnostic: why does the render score pick the wrong candidate?

Print per-tile log-depth errors, support and visibility stats for every saved
candidate of a pair, together with the ground-truth error (diagnostic only).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from config import gen_config
from experiments.freereg_anchor import benchmark
from experiments.freereg_da3.pose_fix import enable as enable_pose_fix, valid_pose
from experiments.freereg_geometry_fusion.pilot import select_pairs
from experiments.freereg_renderverify.render_score import load_cloud, project_render, zbuffer
from utils.r_eval import compute_T_err

ROOT = Path(__file__).resolve().parents[2]


def tile_errors(T, cloud, K, zs, grid=2, tiles=4, margin=0.1, min_pts=8):
    """Diagnostic that mirrors the frozen scorer: sensor depth, all covered
    pixels (no visibility mask), 4x4 tiles, no violation weight."""
    g = grid
    zs = zs[::g, ::g]
    Ks = np.array([[K[0, 0] / g, 0, K[0, 2] / g],
                   [0, K[1, 1] / g, K[1, 2] / g], [0, 0, 1.0]])
    u, z = project_render(T, cloud, Ks)
    rend, _ = zbuffer(u, z, Ks, zs.shape)
    both = np.isfinite(rend) & (zs > 0)
    zr, zd = rend[both], zs[both]
    free = zr < zd * (1 - margin)
    occ = zr > zd * (1 + margin)
    sel_mask = both   # frozen scorer keeps all covered pixels
    H, W = zs.shape
    th, tw = max(1, H // tiles), max(1, W // tiles)
    errs = np.full(tiles * tiles, np.nan)
    for iy in range(tiles):
        for ix in range(tiles):
            sl = sel_mask[iy * th:(iy + 1) * th, ix * tw:(ix + 1) * tw]
            if sl.sum() < min_pts:
                continue
            r = np.abs(np.log(np.maximum(rend[iy * th:(iy + 1) * th, ix * tw:(ix + 1) * tw][sl], 1e-6) /
                              np.maximum(zs[iy * th:(iy + 1) * th, ix * tw:(ix + 1) * tw][sl], 1e-6)))
            errs[iy * tiles + ix] = float(np.median(r))
    valid = ~np.isnan(errs)
    return dict(errs=errs, n_tiles=int(valid.sum()),
                viol=float(free.mean()), occ=float(occ.mean()),
                cover=float(both.sum()) / float((zs > 0).sum()))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--split', default='novel')
    ap.add_argument('--dataset', default='scannet')
    ap.add_argument('--pair', required=True)
    ap.add_argument('--candidates', type=Path, required=True)
    args = ap.parse_args()
    enable_pose_fix()
    scene, q, tt = args.pair.split(':')
    cfg = gen_config(str(ROOT / 'config' / (args.dataset + '.yaml')))
    pair = [p for p in select_pairs(cfg, args.split)
            if p.scene.name == scene and p.query == q and p.target == tt][0]
    gt = benchmark.ground_truth(pair, cfg)
    stage = ROOT / f'output/freereg_da3/strict-{args.split}-{args.dataset}'
    s = torch.load(stage / scene / 'feat' / (q + '.feat.pth'), map_location='cpu')
    t = torch.load(stage / scene / 'feat' / (tt + '.feat.pth'), map_location='cpu')
    K = np.asarray(cfg.meta.rgb_intrinsic, np.float64)
    Kt = np.asarray(cfg.meta.dpt_intrinsic, np.float64)
    zs = np.load(s['zoe_fn']).astype(np.float64)
    cloud = load_cloud(t['dpt_fn'].replace('.dense.depth.png', '.depth.png'),
                       Kt, cfg.meta.dpt_scale)
    cand = json.loads(args.candidates.read_text())
    rec = cand[f'{args.dataset}|{scene}|{q}|{tt}']
    rows = []
    for c in rec['candidates']:
        T = np.asarray(c['T'])
        if not valid_pose(T):
            continue
        rre, rte = compute_T_err(gt, T)
        te = tile_errors(T, cloud, K, zs, tiles=4)
        e = te['errs']
        v = e[~np.isnan(e)]
        rows.append(dict(arm=c['arm'], seed=c['seed'], rre=float(rre), rte=float(rte),
                         ok=bool(rre < cfg.eval.rr.r_thres and rte < cfg.eval.rr.t_thres),
                         mean=float(np.mean(v)) if len(v) else 99,
                         median=float(np.median(v)) if len(v) else 99,
                         p90=float(np.percentile(v, 90)) if len(v) else 99,
                         max=float(np.max(v)) if len(v) else 99,
                         frac005=float((v < 0.05).mean()) if len(v) else 0,
                         tiles=te['n_tiles'], viol=te['viol'], occ=te['occ'],
                         cover=te['cover']))
    rows.sort(key=lambda x: x['median'])
    print('pair', pair.key, 'candidates', len(rows))
    for r in rows:
        print('%-12s s%d ok=%d RRE %6.1f RTE %5.2f med %.3f mean %.3f p90 %.3f max %.3f '
              'f<5%% %.2f tiles %2d viol %.2f occ %.2f cov %.3f' %
              (r['arm'], r['seed'], r['ok'], r['rre'], r['rte'], r['median'],
               r['mean'], r['p90'], r['max'], r['frac005'], r['tiles'],
               r['viol'], r['occ'], r['cover']))
    print('--- by GT ok ---')
    for ok in (True, False):
        sub = [r for r in rows if r['ok'] == ok]
        if sub:
            print('ok' if ok else 'bad', len(sub), 'median', [round(r['median'], 3) for r in sub[:6]])


if __name__ == '__main__':
    main()
