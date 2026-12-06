"""Dump candidate-level scores for plain render, scale-normalised render,
unified-edge sparse inliers, and cross-source support.

Saved per pair so fusion rules can be searched offline without recomputation.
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
from freereg_dynamic.scene_profile import fair_sparse_scores
from freereg_geometry_fusion.pilot import select_pairs
from freereg_renderverify.candidates import matcher_edges
from freereg_renderverify.render_score import (improved_score, load_cloud,
                                               project_render, zbuffer)
from freereg_roma_fuse.pipeline import CONFIG as TUNED
from utils.r_eval import compute_T_err

ROOT = Path(__file__).resolve().parents[2]
CAND = None
PAIRS = None
CFG = {}
INDEX = {}


def init(cand_path, split, datasets, cache_path):
    global CAND, PAIRS, CFG, INDEX
    enable_pose_fix()
    CAND = json.loads(Path(cand_path).read_text())
    PAIRS = {}
    cache = pickle.load(open(ROOT / cache_path, 'rb'))
    INDEX = {(ds, tuple(r['pair'])): r for ds, rows in cache.items() for r in rows}
    for ds in datasets:
        cfg = gen_config(str(ROOT / 'config' / (ds + '.yaml')))
        CFG[ds] = cfg
        for p in select_pairs(cfg, split):
            PAIRS[f'{ds}|{p.scene.name}|{p.query}|{p.target}'] = p


def norm_score(T, cloud, K, zs, grid=2, tiles=4, min_pts=8):
    g = grid
    z = zs[::g, ::g]
    Ks = np.array([[K[0, 0] / g, 0, K[0, 2] / g],
                   [0, K[1, 1] / g, K[1, 2] / g], [0, 0, 1.0]])
    u, zz = project_render(T, cloud, Ks)
    rend, _ = zbuffer(u, zz, Ks, z.shape)
    both = np.isfinite(rend) & (z > 0) & (rend > 0)
    if both.sum() < 50:
        return 10.0, 1.0, 0.0, -1.0, 0, 10.0, 10.0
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
    # depth-dependent calibration: fit log z ~ poly(log render) on the left
    # half, score on the right half, so the fit cannot absorb the scored pixels
    ys, xs = np.nonzero(both)
    train = xs < W // 2
    test = xs >= W // 2
    test_mask = np.zeros_like(both)
    test_mask[ys[test], xs[test]] = True
    zr_cal = zr
    if train.sum() >= 100 and test.sum() >= 100:
        lr = np.log(np.maximum(rend[both], 1e-6))
        lz = np.log(np.maximum(z[both], 1e-6))
        A = np.stack([np.ones_like(lr), lr, lr * lr], 1)
        coef = np.linalg.lstsq(A[train], lz[train], rcond=None)[0]
        pred = np.exp(A @ coef)
        zr_cal = np.full_like(rend, np.nan)
        zr_cal[both] = pred
    half_errs = []
    cal_errs = []
    for iy in range(tiles):
        for ix in range(tiles):
            sl = both[iy * th:(iy + 1) * th, ix * tw:(ix + 1) * tw]
            te = test_mask[iy * th:(iy + 1) * th, ix * tw:(ix + 1) * tw]
            sl = sl & te
            if sl.sum() < min_pts:
                continue
            e = np.abs(np.log(np.maximum(zr_cal[iy * th:(iy + 1) * th, ix * tw:(ix + 1) * tw][sl], 1e-6) /
                              np.maximum(z[iy * th:(iy + 1) * th, ix * tw:(ix + 1) * tw][sl], 1e-6)))
            cal_errs.append(float(np.median(e)))
            eh = np.abs(np.log(np.maximum(zr[iy * th:(iy + 1) * th, ix * tw:(ix + 1) * tw][sl], 1e-6) /
                               np.maximum(z[iy * th:(iy + 1) * th, ix * tw:(ix + 1) * tw][sl], 1e-6)))
            half_errs.append(float(np.median(eh)))
    if len(cal_errs) < 4:
        cal_score = 10.0
        half_score = 10.0
    else:
        ca = np.sort(cal_errs)
        cal_score = float(np.mean(ca[:max(1, int(0.8 * len(ca)))]))
        ha = np.sort(half_errs)
        half_score = float(np.mean(ha[:max(1, int(0.8 * len(ha)))]))
    if len(errs) < 4:
        return 10.0, scale, 0.0, -1.0, len(errs), cal_score, half_score
    arr = np.sort(errs)
    return (float(np.mean(arr[:max(1, int(0.8 * len(arr)))])), scale,
            float(np.std(errs)), float(both.mean()), len(errs), cal_score, half_score)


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
    cs = []
    for c in rec['candidates']:
        T = np.asarray(c['T'], np.float64)
        if not valid_pose(T):
            continue
        rre, rte = compute_T_err(gt, T)
        cs.append(dict(T=T, arm=c['arm'], seed=int(c['seed']),
                       src=c.get('src', c['arm']),
                       ok=bool(rre < rr[0] and rte < rr[1])))
    edge = INDEX[(ds, (scene, q, t))]
    par = TUNED['roma']
    u0, u1, Xma, _ = matcher_edges(edge, 'roma', par['conf'], par['cap'])
    spar = fair_sparse_scores([c['T'] for c in cs], edge['su'], edge['tu'],
                              u0, u1, edge['tx'], Xma, K)
    sup = np.zeros(len(cs), int)
    for i in range(len(cs)):
        srcs = set()
        for j in range(len(cs)):
            if i == j:
                continue
            D = np.linalg.inv(cs[i]['T']) @ cs[j]['T']
            a = np.degrees(np.arccos(np.clip((np.trace(D[:3, :3]) - 1) / 2, -1, 1)))
            if a < 5.0 and np.linalg.norm(D[:3, 3]) < 0.10:
                srcs.add(cs[j]['src'])
        srcs.discard(cs[i]['src'])
        sup[i] = 1 + len(srcs)
    plain, norm, scales = [], [], []
    pdisp, pcov, pviol, ndisp, ncov, ntiles = [], [], [], [], [], []
    norm_cal = []
    norm_half = []
    for c in cs:
        ps = improved_score(c['T'], cloud, K, zs, grid=2, tiles=4,
                            margin=0.10, viol_w=0.0)
        plain.append(ps['score'])
        pdisp.append(float(ps.get('disp', 0.0)))
        pcov.append(float(ps.get('cov', -1.0)))
        pviol.append(float(ps.get('viol', 0.0)))
        sc, scale, nd, nc, nt, calsc, halfsc = norm_score(c['T'], cloud, K, zs)
        norm.append(sc)
        norm_cal.append(calsc)
        norm_half.append(halfsc)
        scales.append(scale)
        ndisp.append(nd)
        ncov.append(nc)
        ntiles.append(nt)
    return dict(key=key, ds=ds, scene=scene,
                log_depth=float(np.log(np.median(zs[zs > 0]) + 1e-6)),
                plain=[float(x) for x in plain], norm=[float(x) for x in norm],
                sparse=[int(x) for x in spar], sup=[int(x) for x in sup],
                scale=[float(x) for x in scales],
                plain_disp=pdisp, plain_cov=pcov, plain_viol=pviol,
                norm_cal=[float(x) for x in norm_cal],
                norm_half=[float(x) for x in norm_half],
                norm_disp=ndisp, norm_cov=ncov, norm_tiles=ntiles,
                cand_ids=[[c['arm'], int(c['seed'])] for c in cs],
                ok=[int(c['ok']) for c in cs],
                src=[c['src'] for c in cs])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--candidates', required=True)
    ap.add_argument('--split', default='full')
    ap.add_argument('--datasets', default='scannet,kitti')
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--out', required=True)
    ap.add_argument('--cache', default='output/matchanything/strict_full_cache_roma.pkl')
    args = ap.parse_args()
    dss = args.datasets.split(',')
    keys = [k for k in json.loads(Path(args.candidates).read_text())
            if k.split('|')[0] in dss]
    with Pool(args.workers, initializer=init,
              initargs=(args.candidates, args.split, dss, args.cache)) as pool:
        rows = [r for r in pool.map(work, keys, chunksize=4) if r]
    Path(args.out).write_text(json.dumps(rows) + '\n')
    print('rows', len(rows))


if __name__ == '__main__':
    main()
