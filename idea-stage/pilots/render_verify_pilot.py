"""Pilot: can a depth-render consistency score pick the correct pose hypothesis?

For each pair we build several candidate poses (FreeReg edges, matcher edges,
fused edges; several RANSAC seeds), then render the target measured point cloud
into the source camera and compare with the source monocular depth (DA3).
Ground truth is used only to label candidates, never by the score.
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import gen_config  # noqa: E402
from freereg_da3.pose_fix import enable, valid_pose  # noqa: E402
from freereg_fuse2match.fuse import (build_weights, cross_source_support,  # noqa: E402
                                     pose_matrix, weighted_ransac)
from freereg_pnp_hier.solve import reproj_errors, refine_stages  # noqa: E402
from utils.r_eval import compute_T_err  # noqa: E402


def render_score(T_st, tgt_xyz, Ks, src_depth):
    """T_st: source->target. Render target points into the source camera."""
    Ti = np.linalg.inv(T_st)
    X = tgt_xyz @ Ti[:3, :3].T + Ti[:3, 3]
    z = X[:, 2]
    ok = z > 1e-3
    X = X[ok]
    z = z[ok]
    u = np.stack([X[:, 0] / z * Ks[0, 0] + Ks[0, 2],
                  X[:, 1] / z * Ks[1, 1] + Ks[1, 2]], 1)
    H, W = src_depth.shape[:2]
    ui = np.round(u).astype(int)
    inb = (ui[:, 0] >= 0) & (ui[:, 0] < W) & (ui[:, 1] >= 0) & (ui[:, 1] < H)
    ui, z = ui[inb], z[inb]
    if len(z) < 50:
        return dict(score=1.0, cov=0.0, n=len(z))
    # z-buffer: keep the closest rendered depth per pixel
    lin = ui[:, 1] * W + ui[:, 0]
    order = np.argsort(z)[::-1]
    zbuf = np.full(W * H, np.inf)
    zbuf[lin[order]] = z[order]
    zbuf = zbuf.reshape(H, W)
    rend = zbuf
    valid = np.isfinite(rend) & (src_depth > 0)
    if valid.sum() < 50:
        return dict(score=1.0, cov=0.0, n=int(valid.sum()))
    zr = rend[valid]
    zs = src_depth[valid]
    rel = np.abs(zr - zs) / np.maximum(zs, 1e-6)
    # robust: median absolute relative error, clipped
    score = float(np.median(np.clip(rel, 0, 1)))
    cov = float(valid.sum()) / float((src_depth > 0).sum())
    frac = float((rel < 0.05).mean())
    return dict(score=score, cov=cov, frac=frac, n=int(valid.sum()))


def candidates(r, seeds, cap_conf):
    su, tu, tx = r['su'], r['tu'], r['tx']
    K = r['K']
    out = []
    # FreeReg only (uniform)
    for sd in seeds:
        raw, _ = weighted_ransac(su, tx, K, np.ones(len(su)), iters=1500, seed=sd)
        if raw is not None:
            rv, tv, _ = refine_stages(su, tx, K, raw[0], raw[1], stages=(10.0, 5.0))
            out.append(('fr', sd, pose_matrix(rv, tv)))
    # matcher only and fused, with the tuned support weighting
    conf = r['conf']
    m = conf >= cap_conf
    u0, u1, Xma, cc = r['u0'][m], r['u1'][m], r['Xma'][m], conf[m]
    if len(cc) > 500:
        keep = np.argsort(-cc)[:500]
        u0, u1, Xma, cc = u0[keep], u1[keep], Xma[keep], cc[keep]
    if len(u0):
        for sd in seeds:
            raw, _ = weighted_ransac(u0, Xma, K, np.ones(len(u0)), iters=1500, seed=sd)
            if raw is not None:
                rv, tv, _ = refine_stages(u0, Xma, K, raw[0], raw[1], stages=(10.0, 5.0))
                out.append(('ma', sd, pose_matrix(rv, tv)))
        support = cross_source_support(su, tu, u0, u1, r_src=16.0, r_tgt=20.0)
        uv, tu2, w, src = build_weights(su, tu, u0, u1, cc, support,
                                        bonus=1.5, penalty=0.7, budget=0.75,
                                        support_gamma=1.0)
        X = np.vstack([tx, Xma])
        for sd in seeds:
            raw, _ = weighted_ransac(uv, X, K, w, iters=1500, seed=sd)
            if raw is not None:
                rv, tv, _ = refine_stages(uv, X, K, raw[0], raw[1], stages=(10.0, 5.0))
                out.append(('fuse', sd, pose_matrix(rv, tv)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cache', type=Path, required=True)
    ap.add_argument('--stage-root', type=Path, required=True, help='output/freereg_da3')
    ap.add_argument('--split', default='novel')
    ap.add_argument('--pairs', default='', help='comma separated scene:q:t')
    ap.add_argument('--seeds', type=int, default=6)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    enable()
    with args.cache.open('rb') as f:
        data = pickle.load(f)
    rows = []
    for ds, pairs in data.items():
        for r in pairs:
            key = ':'.join([r['pair'][0], r['pair'][1], r['pair'][2]])
            if args.pairs and key not in args.pairs.split(','):
                continue
            stage = args.stage_root / f'strict-{args.split}-{ds}'
            feat = stage / r['pair'][0] / 'feat' / (r['pair'][1] + '.feat.pth')
            s = torch.load(feat, map_location='cpu')
            tf = torch.load(stage / r['pair'][0] / 'feat' / (r['pair'][2] + '.feat.pth'),
                            map_location='cpu')
            cfg = gen_config(f'config/{ds}.yaml')
            Ks = np.asarray(cfg.meta.rgb_intrinsic, np.float64)
            Kt = np.asarray(cfg.meta.dpt_intrinsic, np.float64)
            d = np.array(Image.open(tf['dpt_fn'])).astype(np.float64) / cfg.meta.dpt_scale
            Ht, Wt = d.shape[:2]
            vv, uu = np.nonzero(d > 0)[::1]
            stride = max(1, int(np.sqrt(len(vv) / 120000)))
            vv, uu = vv[::stride], uu[::stride]
            zz = d[vv, uu]
            cloud = np.stack([(uu - Kt[0, 2]) / Kt[0, 0] * zz,
                              (vv - Kt[1, 2]) / Kt[1, 1] * zz, zz], 1)
            zs = np.load(s['zoe_fn']).astype(np.float64)
            cands = candidates(r, range(args.seeds), 0.1)
            scored = []
            for arm, sd, T in cands:
                if T is None or not valid_pose(T):
                    continue
                e1, e2 = compute_T_err(r['gt'], T)
                sc = render_score(T, cloud, Ks, zs)
                scored.append(dict(arm=arm, seed=sd, rre=float(e1), rte=float(e2),
                                   ok=bool(e1 < 20 and e2 < 0.5), **sc))
            scored.sort(key=lambda x: x['score'])
            rows.append(dict(pair=r['pair'], candidates=scored))
            print(r['pair'], 'n_cand', len(scored),
                  'best_by_score', scored[0]['score'] if scored else None,
                  'best_ok', any(x['ok'] for x in scored[:1]) if scored else None,
                  'any_ok', any(x['ok'] for x in scored), flush=True)
    args.out.write_text(json.dumps(rows, indent=1) + '\n')


if __name__ == '__main__':
    main()
