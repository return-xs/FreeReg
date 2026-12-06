"""Step 2 pilot: do target-dependent cues track real evidence breakage?

For a sample of pairs, evaluate the render expert under controlled
interventions on the target point cloud / source depth:

  base      - original inputs
  cloud30   - keep 30% of target points (density loss)
  occlude   - zero the right 40% of the target depth image (occlusion)
  srcdepth  - distort the source monocular depth (multiplicative ramp)

The sparse expert is not re-scored (its correspondences come from the target
depth and source pixels, not from the monocular depth or the rendered cloud),
so an intervention changes which expert is actually correct. The saved rows use
the same feature names as Step 1, and a model trained on clean Step-1 rows is
applied to check whether its P(render) follows the real breakage.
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
from freereg_dynamic.scene_profile import fair_sparse_inliers
from freereg_geometry_fusion.pilot import select_pairs
from freereg_renderverify.candidates import matcher_edges
from freereg_renderverify.render_score import (improved_score, load_cloud,
                                               project_render, zbuffer)
from freereg_roma_fuse.pipeline import CONFIG as TUNED
from utils.r_eval import compute_T_err

ROOT = Path(__file__).resolve().parents[2]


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
        return dict(coverage=0.0, tile_std=1.0, tile_med=1.0, free=0.0, occ=0.0, n_tiles=0)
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
                free=free, occ=occ, n_tiles=int(len(errs)))
CAND = None
PAIRS = None
CFG = {}
INDEX = {}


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


def cloud_from_depth(d, Kt):
    vv, uu = np.nonzero(d > 0)
    zz = d[vv, uu]
    return np.stack([(uu - Kt[0, 2]) / Kt[0, 0] * zz,
                     (vv - Kt[1, 2]) / Kt[1, 1] * zz, zz], 1)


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
    zs0 = np.load(s['zoe_fn']).astype(np.float64)
    K = np.asarray(cfg.meta.rgb_intrinsic, np.float64)
    Kt = np.asarray(cfg.meta.dpt_intrinsic, np.float64)
    dpath = tt['dpt_fn'].replace('.dense.depth.png', '.depth.png')
    from PIL import Image
    raw = np.array(Image.open(dpath)).astype(np.float64) / cfg.meta.dpt_scale
    raw0 = raw.copy()
    edge = INDEX[(ds, (scene, q, t))]
    par = TUNED['roma']
    u0, u1, Xma, _ = matcher_edges(edge, 'roma', par['conf'], par['cap'])
    cs = []
    for c in rec['candidates']:
        T = np.asarray(c['T'], np.float64)
        if not valid_pose(T):
            continue
        rre, rte = compute_T_err(gt, T)
        cs.append(dict(T=T, ok=bool(rre < rr[0] and rte < rr[1]),
                       arm=c['arm'], src=c.get('src', c['arm'])))
    fair, _ = fair_sparse_inliers([c['T'] for c in cs], edge['su'], edge['tu'],
                                  u0, u1, edge['tx'], Xma, K)
    sb = int(np.argmax(fair))
    sparse_ok = cs[sb]['ok']
    out = []
    variants = {}
    variants['base'] = (raw0, zs0)
    rng = np.random.RandomState(abs(hash(key)) % (2 ** 31))
    # density loss
    variants['cloud30'] = (raw0, zs0)
    # occlusion of the right 40% of the target depth
    occ = raw0.copy()
    occ[:, int(occ.shape[1] * 0.6):] = 0
    variants['occlude'] = (occ, zs0)
    # source monocular depth distortion: brightness ramp, factor 0.6..1.6
    ramp = np.linspace(0.6, 1.6, zs0.shape[1])[None, :]
    variants['srcdepth'] = (raw0, zs0 * ramp)
    # scale ambiguity of monocular depth: push each domain into the other's range
    variants['scale2'] = (raw0, zs0 * 2.0)
    variants['scale05'] = (raw0, zs0 * 0.5)
    poses = [c['T'] for c in cs]
    # sparse-side features do not depend on the rendered cloud / monocular depth
    inls = None
    _, inls = fair_sparse_inliers(poses, edge['su'], edge['tu'], u0, u1,
                                  edge['tx'], Xma, K)
    spars = [len(uv) for uv, _ in inls]
    sb2 = int(np.argmax(spars))
    X_in = inls[sb2][1]
    if len(X_in) >= 6:
        Xc = X_in - X_in.mean(0)
        vals = np.linalg.eigvalsh(np.cov(Xc.T))
        eig, spread = float(vals[0] / max(vals[-1], 1e-9)), float(np.sqrt(vals[-1]))
    else:
        eig, spread = 0.0, 0.0
    sup = np.zeros(len(cs), int)
    for i in range(len(cs)):
        srcs = set()
        for j in range(len(cs)):
            if i == j:
                continue
            a, d = pose_dist(poses[i], poses[j])
            if a < 5 and d < 0.10:
                srcs.add('x')
        sup[i] = 1 + len(srcs)
    for name, (dv, zv) in variants.items():
        cloud = cloud_from_depth(dv, Kt)
        if name == 'cloud30':
            keep = rng.rand(len(cloud)) < 0.3
            cloud = cloud[keep]
        scores = [improved_score(c['T'], cloud, K, zv, grid=2, tiles=4,
                                 margin=0.10, viol_w=0.0)['score'] for c in cs]
        rb = int(np.argmin(scores))
        ts = tile_stats(poses[rb], cloud, K, zv)
        out.append(dict(key=key, ds=ds, scene=scene, query=q, variant=name,
                        n=len(cs),
                        render_ok=cs[rb]['ok'], sparse_ok=sparse_ok,
                        render_best=float(scores[rb]),
                        log_depth=float(np.log(np.median(zv[zv > 0]) + 1e-6)),
                        depth_p95=float(np.percentile(zv[zv > 0], 95)),
                        target_valid=float((dv > 0).mean()),
                        coverage=ts['coverage'], tile_std=ts['tile_std'],
                        tile_med=ts['tile_med'], free=ts['free'], occ=ts['occ'],
                        inl_eig=eig, inl_spread=spread,
                        sparse_best=float(spars[sb2]), sparse_margin=0.0,
                        render_margin=0.0, sup_best=int(sup.max()),
                        edge_max=float(max(spars)),
                        arm_frac=float(np.mean([c['arm'].startswith('fuse_') for c in cs]))))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--candidates', required=True)
    ap.add_argument('--rows', required=True, help='Step-1 rows for sampling')
    ap.add_argument('--limit', type=int, default=400)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    base = json.load(open(args.rows))
    # prefer informative pairs: experts disagree, plus a random rest
    dis = [r for r in base if r['render_ok'] != r['sparse_ok']]
    rest = [r for r in base if r['render_ok'] == r['sparse_ok']]
    rng = np.random.RandomState(0)
    rng.shuffle(dis)
    rng.shuffle(rest)
    keys = [r['key'] for r in dis[:args.limit // 2]] + \
           [r['key'] for r in rest[:args.limit // 2]]
    with Pool(args.workers, initializer=init,
              initargs=(args.candidates, 'full', ['scannet', 'kitti'])) as pool:
        rows = [x for chunk in pool.map(work, keys, chunksize=2) if chunk
                for x in chunk]
    Path(args.out).write_text(json.dumps(rows) + '\n')
    print('rows', len(rows))


if __name__ == '__main__':
    main()
