"""E41: joint, continuous "mutual help" -- left bin fixes the pose, the right
bin's own cloud points fix where it sits, the image + left bin give its shape.

Per-element failure modes from the earlier experiments:
  * cloud-only fit of the right bin fails (1 dominant side plane, no top face);
  * image + left-bin-size prior alone is 10-30 cm (E35/E37);
  * a left-only pose is 8.3 deg / 0.27 m, and the floor mechanism then gives
    13/18 cm (E39), 10/11 cm after discrete size+support selection (E40).
So the two sides are COMPLEMENTARY: the image+left bin supply shape / height /
orientation, the cloud supplies position.  Here both are optimised jointly:

  r(T) = [ left re-projection (7 pts)                ]  / 1 px
       + [ predicted right base sides vs left prior ]  / 5 cm
       + [ right cluster points outside the prism   ]  / 8 cm
       + [ prism must cover the cluster's centre    ]  / 10 cm

GT is used only for scoring.
"""
import json
import sys

import numpy as np
import cv2
from scipy.optimize import least_squares

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
import experiments.freereg_elemgraph.e14_nodes as N  # noqa: E402
import experiments.freereg_elemgraph.e31_lines as L  # noqa: E402
from experiments.freereg_elemgraph.e38_floor import fit_plane  # noqa: E402
from experiments.freereg_elemgraph.e39_leftanchor import (  # noqa: E402
    assignments, pose_err, rays)


def solve_T(groups, K):
    """same as E39's, but the chosen correspondence is returned too."""
    import itertools
    cands, seen = [], set()
    for combo in itertools.product(*[assignments(o, p) for o, p in groups]):
        O = np.vstack(combo); imp = np.vstack([p for _, p in groups])
        key = np.round(O, 4).tobytes()
        if key in seen: continue
        seen.add(key)
        try:
            ok, rv, tv = cv2.solvePnP(O, imp, K, None, flags=cv2.SOLVEPNP_SQPNP)
        except cv2.error:
            continue
        if not ok: continue
        ok, rv, tv = cv2.solvePnP(O, imp, K, None, flags=cv2.SOLVEPNP_ITERATIVE,
                                  useExtrinsicGuess=True, rvec=rv, tvec=tv)
        if not ok: continue
        pr, _ = cv2.projectPoints(O, rv, tv, K, None)
        e = float(np.mean(np.linalg.norm(pr[:, 0] - imp, axis=1)))
        R_, _ = cv2.Rodrigues(rv)
        Th = np.eye(4); Th[:3, :3] = R_; Th[:3, 3] = tv.ravel()
        cands.append((e, Th, O, imp))
    cands.sort(key=lambda c: c[0])
    return cands


def skew(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])


def expT(d):
    from scipy.linalg import expm
    T = np.eye(4)
    T[:3, :3] = expm(skew(d[:3]))
    T[:3, 3] = d[3:]
    return T


def prism_terms(T, Qimg, nc, pc, h, cl_cam, prior, wpx=1.0, wsize=0.05, wsup=0.08, wctr=0.10):
    r = rays(Qimg, 1.0 * np.eye(3)) if False else None
    return None


def main():
    wsize, wsup, wctr = 0.05, 0.08, 0.10
    img, cloud, K, T = N.load_pair(0)
    P2, A = N.ann_image(), N.ann_cloud()
    R, t = T[:3, :3], T[:3, 3]

    Lw = A[N.ELEMENTS['LW']['cld']]
    near = cloud[np.linalg.norm(cloud - Lw.mean(0), axis=1) < 0.9]
    n, p0, _ = fit_plane(near)
    n, p0, _ = fit_plane(cloud[np.abs(cloud @ n - p0) < 0.10])
    hL = float(np.mean(A[N.ELEMENTS['LB']['cld']] @ n) - p0)

    QL = L.fit_lines(P2, N.ELEMENTS['LB']['img'], img)[1][:4]
    QW = L.fit_lines(P2, N.ELEMENTS['LW']['img'], img)[1][:len(N.ELEMENTS['LW']['img'])]
    Qt = L.fit_lines(P2, N.ELEMENTS['RB']['img'], img)[1][:len(N.ELEMENTS['RB']['img'])]
    Qb = L.fit_lines(P2, N.ELEMENTS['RW']['img'], img)[1][:len(N.ELEMENTS['RW']['img'])]
    CL, CW = A[N.ELEMENTS['LB']['cld']], A[N.ELEMENTS['LW']['cld']]
    Yt = A[N.ELEMENTS['RB']['cld']] @ R.T + t
    Yb = A[N.ELEMENTS['RW']['cld']] @ R.T + t
    # adjacent sides of the left base rectangle (NOT CW[2]-CW[0], which is the
    # diagonal: that is where the old 0.447 prior came from)
    lw = np.linalg.norm(CW[1] - CW[0]); lh = np.linalg.norm(CW[2] - CW[1])
    prior = np.array(sorted([lw, lh]))

    Rc = np.vstack([A[N.ELEMENTS['RB']['cld']], A[N.ELEMENTS['RW']['cld']]]).mean(0)
    cl = cloud[np.linalg.norm(cloud - Rc, axis=1) < 0.55]
    cl = cl[np.abs(cl @ n - p0) > 0.04]
    rng = np.random.default_rng(0)
    cl = cl[rng.choice(len(cl), min(400, len(cl)), replace=False)]
    cl_c = Rc

    def residual(d):
        nonlocal O, IMG
        Th = expT(d) @ T0
        Rh, th = Th[:3, :3], Th[:3, 3]
        nc = Rh @ n; pc = p0 + float(nc @ th)
        # left 2D-3D
        Y = O @ Rh.T + th
        uv = np.stack([K[0, 0] * Y[:, 0] / Y[:, 2] + K[0, 2],
                       K[1, 1] * Y[:, 1] / Y[:, 2] + K[1, 2]], 1)
        r1 = ((uv - IMG) / 1.0).ravel()
        # right bin through the image + shared floor
        rr = rays(Qt, K)
        den = rr @ nc
        den = np.where(np.abs(den) < 1e-6, 1e-6, den)
        Xt = rr * ((pc + hL) / den)[:, None]
        c = Xt.mean(0)
        e1 = Xt[1] - Xt[0]; e1 = e1 / max(np.linalg.norm(e1), 1e-9)
        e2 = np.cross(nc, e1); e2 = e2 / max(np.linalg.norm(e2), 1e-9)
        ha = np.abs((Xt - c) @ e1).max() + 0.02
        hb = np.abs((Xt - c) @ e2).max() + 0.02
        # size term: base sides (top projected down the floor normal)
        Xb = Xt - hL * nc[None, :]
        s = [np.linalg.norm(Xb[(k + 1) % 4] - Xb[k]) for k in range(4)]
        pair = np.sort([0.5 * (s[0] + s[2]), 0.5 * (s[1] + s[3])])   # opposite sides
        r2 = (pair - prior) / wsize
        # cloud support: points must be inside the column [floor, top]
        Pc = cl @ Rh.T + th
        d_ = Pc - c
        a = np.abs(d_ @ e1); b = np.abs(d_ @ e2)
        hz = Pc @ nc
        lo, hi = min(pc, pc + hL), max(pc, pc + hL)
        va = np.maximum(a - ha, 0); vb = np.maximum(b - hb, 0)
        # NOTE: the vertical containment term is dropped on purpose.  The point
        # and the plane are transformed together, so (RX+t).Rn - [d + (Rn).t]
        # = X.n - d: it is pose-invariant and contributes exactly zero gradient.
        r3 = np.concatenate([va, vb]) / wsup
        # containment of the cluster centre
        cc = cl_c @ Rh.T + th
        dcc = cc - c
        r4 = np.array([np.maximum(np.abs(dcc @ e1) - ha, 0),
                       np.maximum(np.abs(dcc @ e2) - hb, 0)]) / wctr
        return np.concatenate([r1, r2, r3, r4])

    groups = {'LB(4)': [(CL, QL)], 'LB+LW(7)': [(CL, QL), (CW, QW)]}
    out = {'prior': np.round(prior, 3).tolist(), 'n_cluster': int(len(cl))}
    for name, g in groups.items():
        cands = solve_T(g, K)
        best = None
        for repj, T0g, O_, IMG_ in cands[:8]:
            T0, O, IMG = T0g, O_, IMG_
            try:
                sol = least_squares(residual, np.zeros(6), method='trf',
                                    diff_step=1e-4, max_nfev=400)
            except Exception as e:
                print('  solve failed', e); continue
            Th = expT(sol.x) @ T0
            Rh, th = Th[:3, :3], Th[:3, 3]
            nc = Rh @ n; pc = p0 + float(nc @ th)
            rr = rays(Qt, K)
            Xt = rr * ((pc + hL) / (rr @ nc))[:, None]
            Xb = Xt - hL * nc[None, :]
            rre, rte = pose_err(T, Th)
            row = dict(from_repj=round(repj, 2), cost=round(float(sol.cost), 2),
                       rre=round(rre, 2), rte=round(rte, 3),
                       err_base=round(float(np.linalg.norm(Xb.mean(0) - Yb.mean(0))), 3),
                       err_top=round(float(np.linalg.norm(Xt.mean(0) - Yt.mean(0))), 3),
                       base_sides=np.round(np.sort([np.linalg.norm(Xb[(k + 1) % 4] - Xb[k])
                                                    for k in range(4)]), 3).tolist())
            if best is None or row['cost'] < best['cost']:
                best = row
            print(name, row)
        out[name] = best
        if best:
            print('  -> best', name, best)
    json.dump(out, open('experiments/freereg_elemgraph/e41_joint.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
