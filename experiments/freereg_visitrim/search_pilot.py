"""Cheap correspondence-free search pilot on pool-missing pairs.

For each pair, enumerate a coarse rotation grid (yaw 20 deg, pitch/roll -10/0/10),
estimate translation from depth median / centroid, score the hypothesis with
the plain-trim render cost, and check whether the best hypothesis succeeds.
No local refinement; this only asks whether the right basin is reachable.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation as Rot

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from config import gen_config  # noqa: E402
from experiments.freereg_anchor import benchmark  # noqa: E402
from experiments.freereg_geometry_fusion.pilot import select_pairs  # noqa: E402
from experiments.freereg_renderverify.render_score import load_cloud, project_render, zbuffer  # noqa: E402
from utils.r_eval import compute_T_err  # noqa: E402

STAGE = {'3dmatch': 'output/freereg_da3/strict-full-3dmatch',
         'scannet': 'output/freereg_da3/strict-full-scannet'}
TAU = 0.15
GRID = 2
TILES = 4
MIN_PTS = 8
MIN_TILES = 4
RR = {'3dmatch': (20.0, 0.5), 'scannet': (20.0, 0.5)}


def score(T, cloud, K, zs):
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
    return 10.0 if len(vals) < MIN_TILES else float(np.mean(vals))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--datasets', default='3dmatch,scannet')
    ap.add_argument('--per-dataset', type=int, default=10)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    rows = []
    for f in ('output/matchanything/three_expert_rows_disp.json',
              'output/matchanything/three_expert_rows_3d_disp.json'):
        rows += json.loads((ROOT / f).read_text())
    out = []
    for ds in args.datasets.split(','):
        cfg = gen_config(str(ROOT / 'config' / (ds + '.yaml')))
        pairs = {f'{ds}|{p.scene.name}|{p.query}|{p.target}': p for p in select_pairs(cfg, 'full')}
        fails = [r for r in rows if r['ds'] == ds and not any(r['ok'])]
        rng = np.random.default_rng(0)
        take = rng.choice(len(fails), min(args.per_dataset, len(fails)), replace=False)
        for r in [fails[i] for i in take]:
            p = pairs[r['key']]
            q = torch.load(ROOT / STAGE[ds] / p.scene.name / 'feat' / (p.query + '.feat.pth'),
                           map_location='cpu')
            t = torch.load(ROOT / STAGE[ds] / p.scene.name / 'feat' / (p.target + '.feat.pth'),
                           map_location='cpu')
            zs = np.load(q['zoe_fn']).astype(np.float64)
            K = np.asarray(cfg.meta.rgb_intrinsic, np.float64)
            cloud = load_cloud(t['dpt_fn'].replace('.dense.depth.png', '.depth.png'),
                               np.asarray(cfg.meta.dpt_intrinsic, np.float64), cfg.meta.dpt_scale)
            gt = benchmark.ground_truth(p, cfg)
            med_src = float(np.median(zs[zs > 0]))
            best = (10.0, None)
            for yaw in range(0, 360, 20):
                for pitch in (-10, 0, 10):
                    for roll in (-10, 0, 10):
                        R = Rot.from_euler('xyz', (pitch, yaw, roll), degrees=True).as_matrix()
                        Y = cloud @ R.T
                        med = float(np.median(Y[:, 2]))
                        for tr in (np.array([0, 0, med_src - med]),
                                   np.array([-np.mean(Y[:, 0]), -np.mean(Y[:, 1]), med_src - med])):
                            T = np.eye(4); T[:3, :3] = R; T[:3, 3] = tr
                            sc = score(T, cloud, K, zs)
                            if sc < best[0]:
                                best = (sc, T)
            rre, rte = compute_T_err(gt, best[1]) if best[1] is not None else (999, 999)
            ok = bool(rre < RR[ds][0] and rte < RR[ds][1])
            out.append(dict(key=r['key'], ds=ds, best_score=float(best[0]),
                            rre=float(rre), rte=float(rte), ok=ok))
            print(ds, r['key'][-20:], 'score', round(best[0], 3), 'rre', round(rre, 1), 'rte', round(rte, 2), ok, flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1) + '\n')
    for ds in sorted(set(x['ds'] for x in out)):
        S = [x for x in out if x['ds'] == ds]
        print(ds, 'solved', sum(x['ok'] for x in S), '/', len(S))


if __name__ == '__main__':
    main()
