"""P9b: can an edge-position residual recover the translation?

Normal scores correct rotation but not tangential translation (P9a).  Here we
test the missing half on its own, with rotation fixed:
  - source structural edge mask (plane-label boundaries, cached)
  - target structural edge pixels lifted to metric 3D (cached)
  - at candidate T, project target 3D edge points into the source image and
    measure the distance transform (DT) at source edge pixels
  - greedy translation-only search from A and tx/ty/tz +-0.1 m
  - control: shift the source edge mask by 40 px (same density/direction,
    wrong spatial alignment); a real signal must beat this control

GT is used only to score the locked output.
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


def project_edges(X, T_st, K, H, W, r=1):
    T = np.linalg.inv(T_st)          # A is source->target; project target->source
    R = T[:3, :3]; t = T[:3, 3]
    Y = X @ R.T + t
    z = Y[:, 2]
    ok = z > 0.2
    u = K[0, 0] * Y[:, 0] / np.maximum(z, 1e-6) + K[0, 2]
    v = K[1, 1] * Y[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
    ok &= (u >= 0) & (u < W) & (v >= 0) & (v < H)
    uu = np.clip(np.round(u[ok]), 0, W - 1).astype(int)
    vv = np.clip(np.round(v[ok]), 0, H - 1).astype(int)
    m = np.zeros((H, W), np.uint8)
    m[vv, uu] = 1
    if r > 0:
        m = cv2.dilate(m, np.ones((2 * r + 1, 2 * r + 1), np.uint8))
    return m, int(ok.sum())


def edge_score(T, X, K, H, W, ys, xs, cap=40.0):
    m, n = project_edges(X, T, K, H, W, r=1)
    dt = cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)
    d = dt[ys, xs]
    return float(np.mean(np.minimum(d, cap))), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--index', type=int, default=23)
    ap.add_argument('--src-depth', choices=['zoe', 'da3'], default='da3')
    ap.add_argument('--rounds', type=int, default=4)
    ap.add_argument('--shift', type=int, default=40, help='control shift in px')
    ap.add_argument('--out', default='p9b_translate')
    args = ap.parse_args()
    data = pickle.load(open(CACHE, 'rb'))['scannet']
    e = data[args.index]
    scene, src, tgt = e['pair']
    A = C.load_assets(scene, src, tgt)
    H, W = A['rgb'].shape[:2]
    p = EDGES / f'{scene}_{src}_{tgt}_{args.src_depth}.npz'
    z = np.load(p)
    em_s = z['em_s'].astype(bool)
    X = z['X_t'].astype(np.float64)
    ys, xs = np.nonzero(em_s)
    T_A = arm_A(e)
    starts = [('A', T_A)]
    for i, ax in enumerate('xyz'):
        for s in (-0.1, 0.1):
            T0 = T_A.copy(); T0[:3, 3] += np.eye(3)[i] * s
            starts.append((f't{ax}{s:+.1f}', T0))

    def run(mask_shift):
        src_mask = np.roll(np.roll(em_s, mask_shift[0], 0), mask_shift[1], 1)
        yy, xx = np.nonzero(src_mask)
        rows = []
        for name, T0 in starts:
            T = T0.copy()
            s0, _ = edge_score(T, X, C.K_S, H, W, yy, xx)
            r0 = C.pose_err(e['gt'], T0)
            step = 0.08
            traj = [dict(round=0, rre=float(r0[0]), rte=float(r0[1]), score=s0)]
            for rd in range(args.rounds):
                best = (s0, -1, 0.0)
                for j in range(3):
                    for s in (-1, 1):
                        Tc = T.copy(); Tc[:3, 3] += np.eye(3)[j] * (s * step)
                        sc, _ = edge_score(Tc, X, C.K_S, H, W, yy, xx)
                        if sc < best[0]:
                            best = (sc, j, s * step)
                if best[1] >= 0:
                    T[:3, 3] += np.eye(3)[best[1]] * best[2]
                    s0 = best[0]
                rre, rte = C.pose_err(e['gt'], T)
                traj.append(dict(round=rd + 1, rre=float(rre), rte=float(rte), score=s0))
                step *= 0.5
            r1 = C.pose_err(e['gt'], T)
            rows.append(dict(start=name, start_rre=float(r0[0]), start_rte=float(r0[1]),
                             end_rre=float(r1[0]), end_rte=float(r1[1]),
                             start_score=float(traj[0]['score']),
                             end_score=float(s0), traj=traj))
        return rows

    real = run((0, 0))
    ctrl = run((args.shift, args.shift))
    for tag, rows in (('real', real), ('shift_control', ctrl)):
        print(tag)
        for r in rows:
            print(f"  {r['start']:9s} {r['start_rre']:6.2f}/{r['start_rte']:.3f} -> "
                  f"{r['end_rre']:6.2f}/{r['end_rte']:.3f}  dRTE {r['end_rte']-r['start_rte']:+.3f} "
                  f"score {r['start_score']:.2f}->{r['end_score']:.2f}")
    json.dump(dict(real=real, shift_control=ctrl), open(OUT / f'{args.out}.json', 'w'), indent=1)
    print('saved', OUT / f'{args.out}.json')


if __name__ == '__main__':
    main()
