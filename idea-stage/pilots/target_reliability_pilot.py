"""Step 1 pilot: target-dependent reliability features and expert outcomes.

For every sampled pair this computes, from inference-time quantities only:
  - render / sparse expert picks and success (GT is label only)
  - target-side cues: measured-depth valid fraction, render coverage,
    per-tile error dispersion, free-space violation, occlusion rate
  - sparse geometry: inlier count on the union edge set, inlier 3D covariance
    eigen-ratio (planarity), inlier spatial spread
  - depth scale, score margins, cross-source support

The dataset is written per pair so the model can be evaluated with a
source-image-disjoint split (GroupKFold by query image).
"""
import argparse
import json
import pickle
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from config import gen_config
from freereg_anchor import benchmark
from freereg_da3.pose_fix import enable as enable_pose_fix, valid_pose
from freereg_dynamic.scene_profile import fair_sparse_scores, fair_sparse_inliers
from freereg_geometry_fusion.pilot import select_pairs
from freereg_renderverify.candidates import matcher_edges
from freereg_renderverify.render_score import improved_score, load_cloud, project_render, zbuffer
from freereg_roma_fuse.pipeline import CONFIG as TUNED
from utils.r_eval import compute_T_err

ROOT = Path(__file__).resolve().parents[2]
CAND = None
PAIRS = None
CFG = {}
INDEX = {}


def pose_dist(Ta, Tb):
    D = np.linalg.inv(Ta) @ Tb
    ang = np.degrees(np.arccos(np.clip((np.trace(D[:3, :3]) - 1) / 2, -1, 1)))
    return ang, float(np.linalg.norm(D[:3, 3]))


def tile_stats(T, cloud, K, zs, grid=2, tiles=4, margin=0.10, min_pts=8):
    g = grid
    z = zs[::g, ::g]
    Ks = np.array([[K[0, 0] / g, 0, K[0, 2] / g],
                   [0, K[1, 1] / g, K[1, 2] / g], [0, 0, 1.0]])
    u, zz = project_render(T, cloud, Ks)
    rend, _ = zbuffer(u, zz, Ks, z.shape)
    both = np.isfinite(rend) & (z > 0)
    if both.sum() < 50:
        return dict(coverage=0.0, tile_std=1.0, tile_med=1.0, n_tiles=0,
                    free=0.0, occ=0.0)
    zr, zd = rend[both], z[both]
    free = float((zr < zd * (1 - margin)).mean())
    occ = float((zr > zd * (1 + margin)).mean())
    H, W = z.shape
    th, tw = max(1, H // tiles), max(1, W // tiles)
    errs = []
    for iy in range(tiles):
        for ix in range(tiles):
            sl = both[iy * th:(iy + 1) * th, ix * tw:(ix + 1) * tw]
            if sl.sum() < min_pts:
                continue
            r = np.abs(np.log(np.maximum(rend[iy * th:(iy + 1) * th, ix * tw:(ix + 1) * tw][sl], 1e-6) /
                              np.maximum(z[iy * th:(iy + 1) * th, ix * tw:(ix + 1) * tw][sl], 1e-6)))
            errs.append(float(np.median(r)))
    errs = np.asarray(errs)
    return dict(coverage=float(both.sum()) / max(1, int((z > 0).sum())),
                tile_std=float(np.std(errs)) if len(errs) else 1.0,
                tile_med=float(np.median(errs)) if len(errs) else 1.0,
                n_tiles=int(len(errs)), free=free, occ=occ)


def init(cand_path, split, datasets):
    global CAND, PAIRS, CFG, INDEX
    enable_pose_fix()
    CAND = json.loads(Path(cand_path).read_text())
    PAIRS = {}
    CACHE = pickle.load(open(ROOT / 'output/matchanything/strict_full_cache_roma.pkl', 'rb'))
    INDEX = {(ds, tuple(r['pair'])): r for ds, rows in CACHE.items() for r in rows}
    for ds in datasets:
        cfg = gen_config(str(ROOT / 'config' / (ds + '.yaml')))
        CFG[ds] = cfg
        for p in select_pairs(cfg, split):
            PAIRS[f'{ds}|{p.scene.name}|{p.query}|{p.target}'] = p


def work(key):
    rec = CAND.get(key)
    if not rec or not rec['candidates']:
        return None
    ds, scene, q, t = key.split('|')
    p, cfg = PAIRS[key], CFG[ds]
    gt = benchmark.ground_truth(p, cfg)
    rr = (cfg.eval.rr.r_thres, cfg.eval.rr.t_thres)
    stage = ROOT / f'output/freereg_da3/strict-full-{ds}'
    s = torch.load(stage / scene / 'feat' / (q + '.feat.pth'), map_location='cpu')
    tt = torch.load(stage / scene / 'feat' / (t + '.feat.pth'), map_location='cpu')
    zs = np.load(s['zoe_fn']).astype(np.float64)
    K = np.asarray(cfg.meta.rgb_intrinsic, np.float64)
    Kt = np.asarray(cfg.meta.dpt_intrinsic, np.float64)
    dpath = tt['dpt_fn'].replace('.dense.depth.png', '.depth.png')
    cloud = load_cloud(dpath, Kt, cfg.meta.dpt_scale)
    from PIL import Image
    raw = np.array(Image.open(dpath)).astype(np.float64)
    cs = []
    for c in rec['candidates']:
        T = np.asarray(c['T'], np.float64)
        if not valid_pose(T):
            continue
        sc = improved_score(T, cloud, K, zs, grid=2, tiles=4, margin=0.10,
                            viol_w=0.0)['score']
        rre, rte = compute_T_err(gt, T)
        cs.append(dict(T=T, arm=c['arm'], src=c.get('src', c['arm']),
                       seed=int(c['seed']), render=sc, rre=float(rre), rte=float(rte),
                       ok=bool(rre < rr[0] and rte < rr[1])))
    if len(cs) < 2:
        return None
    edge = INDEX.get((ds, (scene, q, t)))
    par = TUNED['roma']
    u0, u1, Xma, _ = matcher_edges(edge, 'roma', par['conf'], par['cap'])
    fair, inls = fair_sparse_inliers([c['T'] for c in cs], edge['su'], edge['tu'],
                                     u0, u1, edge['tx'], Xma, K)
    for c, f in zip(cs, fair):
        c['sparse'] = float(f)
    poses = [c['T'] for c in cs]
    sup = np.zeros(len(cs), int)
    for i in range(len(cs)):
        srcs = set()
        for j in range(len(cs)):
            if i == j:
                continue
            a, d = pose_dist(poses[i], poses[j])
            if a < 5.0 and d < 0.10:
                srcs.add(cs[j]['src'])
        srcs.discard(cs[i]['src'])
        sup[i] = 1 + len(srcs)
    rend = [c['render'] for c in cs]
    spars = [c['sparse'] for c in cs]
    rb, sb = int(np.argmin(rend)), int(np.argmax(spars))
    ts = tile_stats(poses[rb], cloud, K, zs)
    # sparse inlier geometry at the sparse-best pose
    uv_in, X_in = inls[sb]
    if len(X_in) >= 6:
        Xc = X_in - X_in.mean(0)
        vals = np.linalg.eigvalsh(np.cov(Xc.T))
        eig_ratio = float(vals[0] / max(vals[-1], 1e-9))
        spread = float(np.sqrt(vals[-1]))
    else:
        eig_ratio, spread = 0.0, 0.0
    # margins against the best *different* pose
    def margin(scores, best, larger):
        vals = []
        for i in range(len(cs)):
            if i == best:
                continue
            a, d = pose_dist(poses[best], poses[i])
            if a < 5.0 and d < 0.10:
                continue
            vals.append(scores[i])
        if not vals:
            return 0.0
        return float(scores[best] - max(vals)) if larger else float(min(vals) - scores[best])

    row = dict(key=key, ds=ds, scene=scene, query=q, n=len(cs),
               log_depth=float(np.log(np.median(zs[zs > 0]) + 1e-6)),
               depth_p95=float(np.percentile(zs[zs > 0], 95)),
               target_valid=float((raw > 0).mean()),
               edge_max=float(max(c['sparse'] for c in cs)),
               arm_frac=float(np.mean([c['arm'].startswith('fuse_') for c in cs])),
               render_best=float(rend[rb]), render_margin=margin(rend, rb, False),
               sparse_best=float(spars[sb]), sparse_margin=margin(spars, sb, True),
               sup_best=int(sup.max()), coverage=ts['coverage'],
               tile_std=ts['tile_std'], tile_med=ts['tile_med'],
               free=ts['free'], occ=ts['occ'], n_tiles=ts['n_tiles'],
               inl_eig=float(eig_ratio), inl_spread=float(spread),
               render_ok=cs[rb]['ok'], sparse_ok=cs[sb]['ok'],
               render_rre=cs[rb]['rre'], sparse_rre=cs[sb]['rre'],
               oracle_any=bool(any(c['ok'] for c in cs)))
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--candidates', required=True)
    ap.add_argument('--split', default='full')
    ap.add_argument('--datasets', default='scannet,kitti')
    ap.add_argument('--scannet-limit', type=int, default=1200)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    keys = list(json.loads(Path(args.candidates).read_text()))
    dss = args.datasets.split(',')
    sel = []
    for ds in dss:
        sub = [k for k in keys if k.startswith(ds + '|')]
        if ds == 'scannet' and args.scannet_limit:
            stride = max(1, len(sub) // args.scannet_limit)
            sub = sub[::stride][:args.scannet_limit]
        sel += sub
    with Pool(args.workers, initializer=init,
              initargs=(args.candidates, args.split, dss)) as pool:
        rows = [r for r in pool.map(work, sel, chunksize=4) if r]
    Path(args.out).write_text(json.dumps(rows) + '\n')
    print('rows', len(rows))


if __name__ == '__main__':
    main()
