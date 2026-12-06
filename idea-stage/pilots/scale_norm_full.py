"""Full-set evaluation of scale-normalised render consistency.

For every pair, score all candidates twice: the frozen render score and a
scale-normalised variant (median rendered/source depth ratio removed before the
tile error). Saves per-pair success of both plus the estimated scale ratio, so
a scale-error-aware rule can be tuned and evaluated offline.
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from config import gen_config
from freereg_anchor import benchmark
from freereg_da3.pose_fix import enable as enable_pose_fix, valid_pose
from freereg_geometry_fusion.pilot import select_pairs
from freereg_renderverify.render_score import improved_score, load_cloud, project_render, zbuffer
from utils.r_eval import compute_T_err

ROOT = Path(__file__).resolve().parents[2]
CAND = None
PAIRS = None
CFG = {}


def init(cand_path, split, datasets):
    global CAND, PAIRS, CFG
    enable_pose_fix()
    CAND = json.loads(Path(cand_path).read_text())
    PAIRS = {}
    for ds in datasets:
        cfg = gen_config(str(ROOT / 'config' / (ds + '.yaml')))
        CFG[ds] = cfg
        for p in select_pairs(cfg, split):
            PAIRS[f'{ds}|{p.scene.name}|{p.query}|{p.target}'] = p


def score_norm(T, cloud, K, zs, grid=2, tiles=4, min_pts=8):
    g = grid
    z = zs[::g, ::g]
    Ks = np.array([[K[0, 0] / g, 0, K[0, 2] / g],
                   [0, K[1, 1] / g, K[1, 2] / g], [0, 0, 1.0]])
    u, zz = project_render(T, cloud, Ks)
    rend, _ = zbuffer(u, zz, Ks, z.shape)
    both = np.isfinite(rend) & (z > 0) & (rend > 0)
    if both.sum() < 50:
        return 10.0, 1.0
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
    if len(errs) < 4:
        return 10.0, scale
    arr = np.sort(errs)
    return float(np.mean(arr[:max(1, int(0.8 * len(arr)))])), scale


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
    cloud = load_cloud(tt['dpt_fn'].replace('.dense.depth.png', '.depth.png'),
                       np.asarray(cfg.meta.dpt_intrinsic), cfg.meta.dpt_scale)
    ok = []
    plain, norm, scales = [], [], []
    for c in rec['candidates']:
        T = np.asarray(c['T'], np.float64)
        if not valid_pose(T):
            continue
        rre, rte = compute_T_err(gt, T)
        ok.append(bool(rre < rr[0] and rte < rr[1]))
        plain.append(improved_score(T, cloud, K, zs, grid=2, tiles=4,
                                    margin=0.10, viol_w=0.0)['score'])
        sc, scale = score_norm(T, cloud, K, zs)
        norm.append(sc)
        scales.append(scale)
    if not ok:
        return None
    ip, inorm = int(np.argmin(plain)), int(np.argmin(norm))
    return dict(key=key, ds=ds, ok_plain=ok[ip], ok_norm=ok[inorm],
                scale=float(scales[inorm]), log_depth=float(np.log(np.median(zs[zs > 0]) + 1e-6)),
                n=len(ok))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--candidates', required=True)
    ap.add_argument('--split', default='full')
    ap.add_argument('--datasets', default='scannet,kitti')
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    dss = args.datasets.split(',')
    keys = [k for k in json.loads(Path(args.candidates).read_text())
            if k.split('|')[0] in dss]
    with Pool(args.workers, initializer=init,
              initargs=(args.candidates, args.split, dss)) as pool:
        rows = [r for r in pool.map(work, keys, chunksize=4) if r]
    Path(args.out).write_text(json.dumps(rows) + '\n')
    for ds in dss + ['all']:
        sub = [r for r in rows if ds == 'all' or r['ds'] == ds]
        print(ds, 'n', len(sub), 'plain %.4f' % np.mean([r['ok_plain'] for r in sub]),
              'norm %.4f' % np.mean([r['ok_norm'] for r in sub]),
              'scale med %.3f' % np.median([r['scale'] for r in sub]))


if __name__ == '__main__':
    main()
