"""P9c: implementation audit for the edge-position residual (known-transform).

Before touching real images, generate the source edge mask by projecting the
target 3D structural edge points at a known pose T0, WITH a full-surface
z-buffer visibility test.  Then start from translation perturbations and run a
multi-scale DT search.  It must return to T0.  If it cannot, the edge residual
or its geometry is wrong, and no real-data tuning is meaningful.

No GT in the loop: T0 is the deployable A pose.  GT is used only to report
RRE/RTE at the end.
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
from experiments.freereg_creasepnp.p4_generative_view import (  # noqa: E402
    arm_A, render_target_at_source)

ROOT = Path('.').resolve()
OUT = ROOT / 'output/freereg_creasepnp'
EDGES = OUT / 'edges'
CACHE = ROOT / 'output/matchanything/strict_holdout_cache_roma.pkl'


def scaled_K(K, s):
    K2 = K.copy()
    K2[0, 0] /= s; K2[1, 1] /= s; K2[0, 2] /= s; K2[1, 2] /= s
    return K2


def project_visible(X, T_st, K, D, tol=0.05):
    T = np.linalg.inv(T_st)          # A is source->target; project target->source
    R = T[:3, :3]; t = T[:3, 3]
    Y = X @ R.T + t
    z = Y[:, 2]
    H, W = D.shape
    ok = z > 0.2
    u = K[0, 0] * Y[:, 0] / np.maximum(z, 1e-6) + K[0, 2]
    v = K[1, 1] * Y[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
    ok &= (u >= 0) & (u < W - 1) & (v >= 0) & (v < H - 1)
    ui = np.clip(np.round(u), 0, W - 1).astype(int)
    vi = np.clip(np.round(v), 0, H - 1).astype(int)
    dz = D[vi, ui]
    ok &= dz > 0
    ok &= np.abs(z - dz) < tol
    return X[ok], vi[ok], ui[ok], int(ok.sum())


def project_fixed(X, T_st, K, H, W):
    T = np.linalg.inv(T_st)          # A is source->target
    R = T[:3, :3]; t = T[:3, 3]
    Y = X @ R.T + t
    z = Y[:, 2]
    ok = z > 0.2
    u = K[0, 0] * Y[:, 0] / np.maximum(z, 1e-6) + K[0, 2]
    v = K[1, 1] * Y[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
    ok &= (u >= 0) & (u < W - 1) & (v >= 0) & (v < H - 1)
    ui = np.clip(np.round(u), 0, W - 1).astype(int)
    vi = np.clip(np.round(v), 0, H - 1).astype(int)
    return ui[ok], vi[ok]


def mask_from_uv(u, v, H, W, r=1):
    m = np.zeros((H, W), np.uint8)
    m[v, u] = 1
    if r > 0:
        m = cv2.dilate(m, np.ones((2 * r + 1, 2 * r + 1), np.uint8))
    return m


def score_fixed(X_sub, T, K, H, W, sy, sx, cap=40.0):
    """Fixed edge identities (visible at T0); no support-set change at candidates."""
    u, v = project_fixed(X_sub, T, K, H, W)
    if len(u) < 100:
        return 1e9
    m = mask_from_uv(u, v, H, W, r=1)
    dt = cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)
    d = dt[sy, sx]
    return float(np.mean(np.minimum(d, cap)))


def render_depth(scene, tgt, T, H, W, s):
    Ks = scaled_K(C.K_S, s)
    D = render_target_at_source(scene, tgt, T, H, W, Ks, C.K_T)
    return D, Ks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--index', type=int, default=23)
    ap.add_argument('--src-depth', choices=['zoe', 'da3'], default='da3')
    ap.add_argument('--rounds', type=int, default=4)
    ap.add_argument('--out', default='p9c_synthetic')
    args = ap.parse_args()
    data = pickle.load(open(CACHE, 'rb'))['scannet']
    e = data[args.index]
    scene, src, tgt = e['pair']
    A = C.load_assets(scene, src, tgt)
    H, W = A['rgb'].shape[:2]
    z = np.load(EDGES / f'{scene}_{src}_{tgt}_{args.src_depth}.npz')
    X = z['X_t'].astype(np.float64)
    T0 = arm_A(e)
    starts = [('T0', T0)]
    for i, ax in enumerate('xyz'):
        for s in (-0.1, 0.1):
            T = T0.copy(); T[:3, 3] += np.eye(3)[i] * s
            starts.append((f't{ax}{s:+.1f}', T))
    scales = [8, 4, 2, 1]
    rows = []
    for name, Ts in starts:
        T = Ts.copy()
        r0 = C.pose_err(e['gt'], T0)
        r_start = C.pose_err(e['gt'], Ts)
        traj = [dict(scale='init', rre=float(r_start[0]), rte=float(r_start[1]))]
        for sc in scales:
            Hs, Ws = max(H // sc, 32), max(W // sc, 32)
            # synthetic source edge mask at T0 for this scale
            D0, Ks = render_depth(scene, tgt, T0, Hs, Ws, sc)
            X_sub, sy, sx, n = project_visible(X, T0, Ks, D0)
            if n < 100:
                traj.append(dict(scale=sc, rre=None, rte=None, n=n, note='mask too small'))
                continue
            step = 0.08
            for rd in range(args.rounds):
                s_cur = score_fixed(X_sub, T, Ks, Hs, Ws, sy, sx)
                best = (s_cur, -1, 0.0)
                for j in range(3):
                    for sg in (-1, 1):
                        Tc = T.copy(); Tc[:3, 3] += np.eye(3)[j] * (sg * step)
                        s2 = score_fixed(X_sub, Tc, Ks, Hs, Ws, sy, sx)
                        if s2 < best[0]:
                            best = (s2, j, sg * step)
                if best[1] >= 0:
                    T[:3, 3] += np.eye(3)[best[1]] * best[2]
                step *= 0.5
            rre, rte = C.pose_err(e['gt'], T)
            traj.append(dict(scale=sc, rre=float(rre), rte=float(rte), n=int(n)))
        r1 = C.pose_err(e['gt'], T)
        Rrel = T0[:3, :3].T @ T[:3, :3]
        rot_to_T0 = float(np.degrees(np.arccos(np.clip((np.trace(Rrel) - 1) / 2, -1, 1))))
        t_to_T0 = float(np.linalg.norm(T[:3, 3] - T0[:3, 3]))
        frob_to_T0 = float(np.linalg.norm(T - T0))
        rows.append(dict(start=name, start_rre=float(r_start[0]), start_rte=float(r_start[1]),
                         end_rre=float(r1[0]), end_rte=float(r1[1]),
                         rot_to_T0=rot_to_T0, t_to_T0=t_to_T0, frob_to_T0=frob_to_T0,
                         T_end=T.tolist(),
                         delta_rte=float(r1[1] - r_start[1]), traj=traj))
        print(json.dumps({k: v for k, v in rows[-1].items() if k != 'traj'}), flush=True)
    json.dump(rows, open(OUT / f'{args.out}.json', 'w'), indent=1)
    print('saved', OUT / f'{args.out}.json')


if __name__ == '__main__':
    main()
