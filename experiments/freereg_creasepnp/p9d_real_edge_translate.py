"""P9d: real-data edge-only translation test, multi-scale, fixed support.

P9c showed the geometry works when source and target edges come from the same
process (all starts return to T0).  Here source edges are the real DA3 plane
boundaries and target edges the real metric plane boundaries.  Rotation is
fixed at A; only tx/ty/tz are searched, from A and +-0.1 m.

The source edge pixel set is fixed per scale (no support-set change), and the
DT cap scales with resolution (80/s px at full-res equivalent).
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, '.')
from experiments.freereg_creasepnp import common as C  # noqa: E402
from experiments.freereg_creasepnp.p4_generative_view import arm_A  # noqa: E402

ROOT = Path('.').resolve()
OUT = ROOT / 'output/freereg_creasepnp'
EDGES = OUT / 'edges'
CACHE = ROOT / 'output/matchanything/strict_holdout_cache_roma.pkl'


def scaled_K(K, s):
    K2 = K.copy()
    K2[0, 0] /= s; K2[1, 1] /= s; K2[0, 2] /= s; K2[1, 2] /= s
    return K2


def project_mask(X, T_st, K, H, W, r=1):
    T = np.linalg.inv(T_st)          # A is source->target; project target->source
    R = T[:3, :3]; t = T[:3, 3]
    Y = X @ R.T + t
    z = Y[:, 2]
    ok = z > 0.2
    u = K[0, 0] * Y[:, 0] / np.maximum(z, 1e-6) + K[0, 2]
    v = K[1, 1] * Y[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
    ok &= (u >= 0) & (u < W - 1) & (v >= 0) & (v < H - 1)
    ui = np.clip(np.round(u[ok]), 0, W - 1).astype(int)
    vi = np.clip(np.round(v[ok]), 0, H - 1).astype(int)
    m = np.zeros((H, W), np.uint8)
    m[vi, ui] = 1
    if r:
        m = cv2.dilate(m, np.ones((2 * r + 1, 2 * r + 1), np.uint8))
    return m


def score(X, T, K, H, W, sy, sx, cap):
    m = project_mask(X, T, K, H, W, r=1)
    dt = cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)
    return float(np.mean(np.minimum(dt[sy, sx], cap)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--index', type=int, default=23)
    ap.add_argument('--src-depth', choices=['zoe', 'da3'], default='da3')
    ap.add_argument('--rounds', type=int, default=4)
    ap.add_argument('--shift', type=int, default=0, help='control: shift source edge pixels')
    ap.add_argument('--out', default='p9d_real_edge')
    args = ap.parse_args()
    data = pickle.load(open(CACHE, 'rb'))['scannet']
    e = data[args.index]; scene, src, tgt = e['pair']
    A = C.load_assets(scene, src, tgt); H, W = A['rgb'].shape[:2]
    z = np.load(EDGES / f'{scene}_{src}_{tgt}_{args.src_depth}.npz')
    em_s = z['em_s'].astype(bool); X = z['X_t'].astype(np.float64)
    ys, xs = np.nonzero(em_s)
    if args.shift:
        ys = (ys + args.shift) % H
        xs = (xs + args.shift) % W
    T_A = arm_A(e)
    starts = [('A', T_A)]
    for i, ax in enumerate('xyz'):
        for s in (-0.1, 0.1):
            T = T_A.copy(); T[:3, 3] += np.eye(3)[i] * s
            starts.append((f't{ax}{s:+.1f}', T))
    rows = []
    for name, Ts in starts:
        T = Ts.copy()
        r0 = C.pose_err(e['gt'], Ts)
        traj = [dict(scale='init', rre=float(r0[0]), rte=float(r0[1]))]
        for sc in [8, 4, 2, 1]:
            Hs, Ws = max(H // sc, 32), max(W // sc, 32)
            Ks = scaled_K(C.K_S, sc)
            sy = np.clip(np.round(ys / sc).astype(int), 0, Hs - 1)
            sx = np.clip(np.round(xs / sc).astype(int), 0, Ws - 1)
            sy, sx = np.unique(np.stack([sy, sx], 1), axis=0).T
            cap = 160.0 / sc
            step = 0.08
            for rd in range(args.rounds):
                s0 = score(X, T, Ks, Hs, Ws, sy, sx, cap)
                best = (s0, -1, 0.0)
                for j in range(3):
                    for sg in (-1, 1):
                        Tc = T.copy(); Tc[:3, 3] += np.eye(3)[j] * (sg * step)
                        s2 = score(X, Tc, Ks, Hs, Ws, sy, sx, cap)
                        if s2 < best[0]:
                            best = (s2, j, sg * step)
                if best[1] >= 0:
                    T[:3, 3] += np.eye(3)[best[1]] * best[2]
                step *= 0.5
            rre, rte = C.pose_err(e['gt'], T)
            traj.append(dict(scale=sc, rre=float(rre), rte=float(rte)))
        r1 = C.pose_err(e['gt'], T)
        s_end = score(X, T, C.K_S, H, W, ys, xs, 160.0)
        t_to_A = float(np.linalg.norm(T[:3, 3] - T_A[:3, 3]))
        frob_to_A = float(np.linalg.norm(T - T_A))
        rows.append(dict(start=name, start_rre=float(r0[0]), start_rte=float(r0[1]),
                         end_rre=float(r1[0]), end_rte=float(r1[1]),
                         end_score=float(s_end), t_to_A=t_to_A, frob_to_A=frob_to_A,
                         T_end=T.tolist(),
                         delta_rte=float(r1[1] - r0[1]), traj=traj))
        print(json.dumps({k: v for k, v in rows[-1].items() if k != 'traj'}), flush=True)
    json.dump(rows, open(OUT / f'{args.out}.json', 'w'), indent=1)
    print('saved', OUT / f'{args.out}.json')


if __name__ == '__main__':
    main()
