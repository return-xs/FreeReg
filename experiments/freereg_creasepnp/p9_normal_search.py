"""P9a: can the structural normal score actually correct a wrong pose?

Review-driven decisive test.  No GT / annotation in the loop: source monocular
depth gives normals; target metric depth is rendered at the candidate pose;
the score is the mean |cos| between source and rendered target normals in the
overlap.  GT is used only after the search to score the locked output.

Protocol
  starts : A and 10 pre-registered perturbations (rot x/y +-3, +-6 deg,
           trans x/z +-0.1 m)
  search : greedy coordinate descent, 6 DoF, 4 rounds, step halved each round
           (rot 2 deg -> 0.25 deg, trans 0.05 m -> 0.006 m), fixed budget
  guard  : a candidate must keep coverage >= 0.85 * coverage at A

If the normal score is a valid local objective, every start should move back
toward A / GT.  If starts move away, the score is not a correction signal.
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
from experiments.freereg_creasepnp.p7_normal_render import (  # noqa: E402
    normals_from_depth, render_target_normals)

ROOT = Path('.').resolve()
OUT = ROOT / 'output/freereg_creasepnp'
CACHE = ROOT / 'output/matchanything/strict_holdout_cache_roma.pkl'


def perturb6(T, drv, dtv):
    R, _ = cv2.Rodrigues(np.asarray(drv, float).reshape(3, 1))
    T2 = T.copy()
    T2[:3, :3] = R @ T[:3, :3]
    T2[:3, 3] = T[:3, 3] + np.asarray(dtv, float)
    return T2


def nscore(n_src, v_src, N_t, D_t):
    ok = (D_t > 0) & v_src
    if ok.sum() < 500:
        return -1.0, 0.0
    cos = np.abs(np.sum(n_src[ok] * N_t[ok], 1))
    return float(np.mean(cos)), float(ok.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--index', type=int, default=23)
    ap.add_argument('--smooth', type=int, default=5)
    ap.add_argument('--rounds', type=int, default=4)
    ap.add_argument('--out', default='p9_normal_search')
    args = ap.parse_args()
    data = pickle.load(open(CACHE, 'rb'))['scannet']
    e = data[args.index]
    scene, src, tgt = e['pair']
    A = C.load_assets(scene, src, tgt)
    H, W = A['rgb'].shape[:2]
    n_src, v_src = normals_from_depth(A['zoe'], C.K_S, smooth=args.smooth)
    T_A = arm_A(e)
    _, cov0 = nscore(n_src, v_src, *render_target_normals(scene, tgt, T_A, H, W,
                                                         C.K_S, C.K_T, smooth=args.smooth))
    starts = [('A', T_A)]
    for ax, i in (('x', 0), ('y', 1)):
        for dr in (-6, -3, 3, 6):
            v = np.zeros(3); v[i] = np.radians(dr)
            starts.append((f'rot{ax}{dr:+d}', perturb6(T_A, v, np.zeros(3))))
    for dt, i in ((-0.1, 0), (0.1, 0), (-0.1, 2), (0.1, 2)):
        v = np.zeros(3); v[i] = dt
        starts.append((f't{"xz"[i // 2]}{dt:+.1f}', perturb6(T_A, np.zeros(3), v)))
    rows = []
    for name, T0 in starts:
        T = T0.copy()
        s_cur, cov = nscore(n_src, v_src, *render_target_normals(
            scene, tgt, T, H, W, C.K_S, C.K_T, smooth=args.smooth))
        r0 = C.pose_err(e['gt'], T0)
        step_r, step_t = np.radians(2.0), 0.05
        traj = [dict(round=0, rre=float(r0[0]), rte=float(r0[1]),
                     score=s_cur, cov=cov)]
        for rd in range(args.rounds):
            best = (s_cur, None, None)
            for j in range(6):
                for sgn in (-1, 1):
                    drv = np.zeros(3); dtv = np.zeros(3)
                    if j < 3:
                        drv[j] = sgn * step_r
                    else:
                        dtv[j - 3] = sgn * step_t
                    Tc = perturb6(T, drv, dtv)
                    sc, cvg = nscore(n_src, v_src, *render_target_normals(
                        scene, tgt, Tc, H, W, C.K_S, C.K_T, smooth=args.smooth))
                    if cvg < 0.85 * cov0:
                        continue
                    if sc > best[0]:
                        best = (sc, drv, dtv)
            if best[1] is not None:
                T = perturb6(T, best[1], best[2])
                s_cur = best[0]
            rre, rte = C.pose_err(e['gt'], T)
            traj.append(dict(round=rd + 1, rre=float(rre), rte=float(rte),
                             score=s_cur, cov=float(
                                 nscore(n_src, v_src, *render_target_normals(
                                     scene, tgt, T, H, W, C.K_S, C.K_T,
                                     smooth=args.smooth))[1])))
            step_r *= 0.5
            step_t *= 0.5
        r1 = C.pose_err(e['gt'], T)
        row = dict(start=name, start_rre=float(r0[0]), start_rte=float(r0[1]),
                   end_rre=float(r1[0]), end_rte=float(r1[1]),
                   start_score=float(traj[0]['score']), end_score=float(s_cur),
                   delta_rre=float(r1[0] - r0[0]), delta_rte=float(r1[1] - r0[1]),
                   traj=traj)
        rows.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != 'traj'}), flush=True)
    json.dump(rows, open(OUT / f'{args.out}.json', 'w'), indent=1)
    print('saved', OUT / f'{args.out}.json')


if __name__ == '__main__':
    main()
