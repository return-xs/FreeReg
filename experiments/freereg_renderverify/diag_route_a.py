"""Route A diagnostic: can extra candidate sources rescue pairs with no correct candidate?

For one pair, sweep FreeReg pruning tau, matcher confidence thresholds and the
number of RANSAC seeds, then ask (a) whether any candidate is correct (oracle)
and (b) whether the frozen render score selects it. Ground truth is diagnostic
only.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from config import gen_config
from experiments.freereg_anchor import benchmark
from experiments.freereg_da3.pose_fix import enable as enable_pose_fix, valid_pose
from experiments.freereg_fuse2match.fuse import (build_weights, cross_source_support,
                                     pose_matrix, weighted_ransac)
from experiments.freereg_geometry_fusion.pilot import RGB, DEPTH, select_pairs
from experiments.freereg_pnp_hier.solve import refine_stages, refine_stages_weighted
from experiments.freereg_renderverify.render_score import improved_score, load_cloud
from experiments.freereg_scale_prune.scale_prune import prune_edges
from pipeline.gen_match import pipeline_match
from utils.r_eval import compute_T_err

ROOT = Path(__file__).resolve().parents[2]
STAGE = 'output/freereg_da3/strict-{split}-{ds}'


def solve(uv, X, K, w, seed, weighted_refine=False, iters=2000):
    raw, _ = weighted_ransac(uv, X, K, w, thresh=20.0, iters=iters, seed=seed)
    if raw is None:
        return None
    if weighted_refine:
        rv, tv, _ = refine_stages_weighted(uv, X, K, raw[0], raw[1], w, stages=(10.0, 5.0))
    else:
        rv, tv, _ = refine_stages(uv, X, K, raw[0], raw[1], stages=(10.0, 5.0))
    return pose_matrix(rv, tv)


def matcher_cloud(depth_path, Kt, scale, conf, cap, uv0, uv1, cc):
    m = cc >= conf
    u0, u1, c = uv0[m], uv1[m], cc[m]
    from PIL import Image
    d = np.array(Image.open(depth_path)).astype(np.float64) / float(scale)
    H, W = d.shape[:2]
    i1 = np.round(u1).astype(int)
    ok = (i1[:, 0] >= 0) & (i1[:, 0] < W) & (i1[:, 1] >= 0) & (i1[:, 1] < H)
    u0, u1, c, i1 = u0[ok], u1[ok], c[ok], i1[ok]
    z = d[i1[:, 1], i1[:, 0]]
    good = z > 0.05
    u0, u1, c, z = u0[good], u1[good], c[good], z[good]
    keys = np.round(u1).astype(np.int64)
    order = np.argsort(-c)
    seen, keep = set(), []
    for i in order:
        k = (int(keys[i, 0]), int(keys[i, 1]))
        if k in seen:
            continue
        seen.add(k)
        keep.append(i)
        if len(keep) >= cap:
            break
    keep = np.asarray(keep, dtype=np.int64)
    u0, u1, c, z = u0[keep], u1[keep], c[keep], z[keep]
    X = np.stack([(u1[:, 0] - Kt[0, 2]) / Kt[0, 0] * z,
                  (u1[:, 1] - Kt[1, 2]) / Kt[1, 1] * z, z], 1)
    return u0, u1, X, c


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--split', default='novel')
    ap.add_argument('--dataset', default='scannet')
    ap.add_argument('--pair', required=True, help='scene:q:t')
    ap.add_argument('--seeds', type=int, default=4)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    enable_pose_fix()
    scene, q, tt = args.pair.split(':')
    cfg = gen_config(str(ROOT / 'config' / (args.dataset + '.yaml')))
    pair = [p for p in select_pairs(cfg, args.split)
            if p.scene.name == scene and p.query == q and p.target == tt][0]
    stage = ROOT / STAGE.format(split=args.split, ds=args.dataset)
    s = torch.load(stage / scene / 'feat' / (q + '.feat.pth'), map_location='cpu')
    t = torch.load(stage / scene / 'feat' / (tt + '.feat.pth'), map_location='cpu')
    gt = benchmark.ground_truth(pair, cfg)
    rr = (cfg.eval.rr.r_thres, cfg.eval.rr.t_thres)
    K = np.asarray(cfg.meta.rgb_intrinsic, np.float64)
    Kt = np.asarray(cfg.meta.dpt_intrinsic, np.float64)
    zs = np.load(s['zoe_fn']).astype(np.float64)
    cloud = load_cloud(t['dpt_fn'].replace('.dense.depth.png', '.depth.png'),
                       Kt, cfg.meta.dpt_scale)
    pm = pipeline_match(cfg, RGB, DEPTH, 'se3', [1, 1])
    sf, tf = pm.feature_pca_and_aggregate(s, t, pair.query, pair.target)
    fused = [pm.feature_merge_on_kpts(sf, s, 'rgb'),
             pm.feature_merge_on_kpts(tf, t, 'dpt')]
    pps = pm.feature_match(s, t, *fused)
    # locate index by pair list
    idx = None
    for i, p in enumerate(select_pairs(cfg, args.split)):
        if p.key == pair.key:
            idx = i
    roma = np.load(ROOT / 'output/matchanything/novel_cnd_roma_raw' / f'scannet-{idx:02d}.npz')
    elo = np.load(ROOT / 'output/matchanything/novel_cnd_eloftr' / f'scannet-{idx:02d}.npz')
    rows = []

    def add(tag, uv, X, w, weighted_refine=False, seeds=range(4)):
        for sd in seeds:
            T = solve(uv, X, K, w, sd, weighted_refine)
            if T is None or not valid_pose(T):
                continue
            e1, e2 = compute_T_err(gt, T)
            sc = improved_score(T, cloud, K, zs, grid=2, tiles=4, margin=0.10,
                                viol_w=0.0, visible_only=False)
            rows.append(dict(variant=tag, seed=sd, rre=float(e1), rte=float(e2),
                             ok=bool(e1 < rr[0] and e2 < rr[1]),
                             score=sc['score'], support=sc['tiles_ok'],
                             n_edges=len(uv)))
    for tau in (0.2, 0.3, 0.4, 0.5):
        kept, scale, _ = prune_edges(pps, s['rgb_kpts_xyz'], t['dpt_kpts_xyz'],
                                     tau=tau, seed=2929)
        su = np.asarray(s['rgb_kpts_uv'])[kept[:, 0]].astype(float)
        tx = np.asarray(t['dpt_kpts_xyz'])[kept[:, 1]].astype(float)
        add(f'fr_tau{tau}', su, tx, np.ones(len(su)), seeds=range(args.seeds))
    for name, npz, confs in (('roma', roma, (0.03, 0.05, 0.1)),
                             ('eloftr', elo, (0.01, 0.02, 0.05))):
        uv0, uv1, cc = npz['uv0'].astype(float), npz['uv1'].astype(float), npz['conf']
        for conf in confs:
            u0, u1, X, c = matcher_cloud(
                t['dpt_fn'].replace('.dense.depth.png', '.depth.png'), Kt, cfg.meta.dpt_scale,
                                         conf, 500, uv0, uv1, cc)
            add(f'{name}_conf{conf}', u0, X, np.ones(len(u0)), seeds=range(args.seeds))
    out = dict(pair=pair.key, rows=rows)
    args.out.write_text(json.dumps(out, indent=1) + '\n')
    any_ok = any(r['ok'] for r in rows)
    best = min(rows, key=lambda r: r['score']) if rows else None
    print('pair', pair.key, 'variants', len(rows), 'any_ok', any_ok,
          'best_score_ok', best['ok'] if best else None, 'best', best)
    for r in sorted(rows, key=lambda x: x['score'])[:10]:
        print(' ', r['variant'], 's', r['seed'], 'ok', r['ok'], 'RRE %.1f' % r['rre'],
              'score %.3f' % r['score'], 'n', r['n_edges'])


if __name__ == '__main__':
    main()
