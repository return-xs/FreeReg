"""Step-3 sub-experiment: scale-normalised render consistency.

The render score compares the target cloud rendered into the source camera with
the source monocular depth. Monocular depth has a global scale ambiguity; a
constant scale error makes every candidate look inconsistent. Here each
candidate first estimates the scale between rendered and source depth from the
covered pixels (median ratio) and normalises before computing the tile error.

Evaluated on base and on the scale-ambiguity interventions.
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
from freereg_geometry_fusion.pilot import select_pairs
from freereg_renderverify.render_score import load_cloud, project_render, zbuffer
from utils.r_eval import compute_T_err

ROOT = Path(__file__).resolve().parents[2]
CAND = None
PAIRS = None
CFG = {}
VAR = {}


def init(cand_path, var_path, split):
    global CAND, PAIRS, CFG, VAR
    enable_pose_fix()
    CAND = json.loads(Path(cand_path).read_text())
    rows = json.loads(Path(var_path).read_text())
    VAR = {}
    for r in rows:
        VAR.setdefault(r['key'], {})[r['variant']] = r
    PAIRS = {}
    for ds in ('scannet', 'kitti'):
        cfg = gen_config(str(ROOT / 'config' / (ds + '.yaml')))
        CFG[ds] = cfg
        for p in select_pairs(cfg, split):
            PAIRS[f'{ds}|{p.scene.name}|{p.query}|{p.target}'] = p


def score_norm(T, cloud, K, zs, grid=2, tiles=4, margin=0.10, min_pts=8):
    g = grid
    z = zs[::g, ::g]
    Ks = np.array([[K[0, 0] / g, 0, K[0, 2] / g],
                   [0, K[1, 1] / g, K[1, 2] / g], [0, 0, 1.0]])
    u, zz = project_render(T, cloud, Ks)
    rend, _ = zbuffer(u, zz, Ks, z.shape)
    both = np.isfinite(rend) & (z > 0) & (rend > 0)
    if both.sum() < 50:
        return 10.0
    r = rend[both]
    s = z[both]
    scale = float(np.median(s / r))
    # scale the rendered depth onto the source depth (median ratio)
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
    if len(errs) < 4:
        return 10.0
    arr = np.sort(errs)
    return float(np.mean(arr[:max(1, int(0.8 * len(arr)))]))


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
    cloud = load_cloud(dpath, Kt, cfg.meta.dpt_scale)
    cs = []
    for c in rec['candidates']:
        T = np.asarray(c['T'], np.float64)
        if not valid_pose(T):
            continue
        rre, rte = compute_T_err(gt, T)
        cs.append(dict(T=T, ok=bool(rre < rr[0] and rte < rr[1])))
    out = {}
    for variant in ('base', 'scale2', 'scale05', 'cloud30', 'occlude'):
        zs = zs0 * {'base': 1.0, 'scale2': 2.0, 'scale05': 0.5}.get(variant, 1.0)
        cl = cloud
        if variant == 'cloud30':
            keep = np.random.RandomState(0).rand(len(cloud)) < 0.3
            cl = cloud[keep]
        scores = [score_norm(c['T'], cl, K, zs) for c in cs]
        rb = int(np.argmin(scores))
        out[variant] = cs[rb]['ok']
    return key, ds, out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--candidates', required=True)
    ap.add_argument('--intervene', required=True)
    ap.add_argument('--limit', type=int, default=400)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    keys = sorted({r['key'] for r in json.loads(Path(args.intervene).read_text())})[:args.limit]
    with Pool(args.workers, initializer=init,
              initargs=(args.candidates, args.intervene, 'full')) as pool:
        rows = [r for r in pool.map(work, keys, chunksize=4) if r]
    res = {}
    for v in ('base', 'scale2', 'scale05', 'cloud30', 'occlude'):
        for ds in ('scannet', 'kitti'):
            sub = [r[2][v] for r in rows if r[1] == ds]
            res.setdefault(v, {})[ds] = float(np.mean(sub)) if sub else None
        print(v, {k: round(x, 4) for k, x in res[v].items() if x is not None})
    json.dump(res, open(args.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
