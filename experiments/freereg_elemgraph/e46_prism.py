"""E46: constrain the base correspondence by the PRISM, not by free enumeration.

The free enumeration (E42/E45) lets the top and the base take *independent*
cyclic orders.  On a near-planar 7-point set that freedom is exactly what
produces a wrong order that reprojects better than the correct one (E45's
selected pose has 4 px residuals yet 7.5 deg of error, which can only live in
the near-null direction).

A bin is a prism: the base corner under a top corner is fixed by the geometry.
So the base's order is implied by the top's, and only "which base corner is
occluded" is free.  Constraints: 8 (top) x 4 (missing base corner) = 32 instead
of 192.  No GT is used for the enumeration or the pairing.
"""
import itertools
import json
import sys

import numpy as np
import cv2

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
import experiments.freereg_elemgraph.e14_nodes as N  # noqa: E402
import experiments.freereg_elemgraph.e31_lines as L  # noqa: E402
from experiments.freereg_elemgraph.e38_floor import fit_plane  # noqa: E402
from experiments.freereg_elemgraph.e42_centroid import (  # noqa: E402
    quad_complete, score_like_for_like, solve_pose, solve_pose as _sp)
from experiments.freereg_elemgraph.e39_leftanchor import pose_err, rays  # noqa: E402


def vertical_pairing(CL, CW, n):
    """for each top corner, the base corner vertically below it (projection
    along the floor normal onto the top plane, then nearest match)."""
    n = n / np.linalg.norm(n)
    top_c = CL.mean(0)
    d_top = float(n @ top_c)
    P = []
    for X in CW:
        s = (d_top - float(n @ X)) / 1.0
        P.append(X + s * n)
    P = np.array(P)
    D = np.linalg.norm(P[:, None, :] - CL[None, :, :], axis=2)   # (base, top)
    pair = D.argmin(1)
    return pair, D.min(1)


def solve_prism(CL, CW, QL, QW, K, pair, extra=None, w_extra=1.0):
    cands = []
    for sl in range(4):
        for dl in (1, -1):
            OL = np.array([CL[(sl + dl * k) % 4] for k in range(4)])
            # base corner j sits under top corner pair[j]
            for miss in range(4):
                # k(j) = position of base corner j along the TOP's cycle
                kj = {j: ((int(pair[j]) - sl) * dl) % 4 for j in range(4)}
                keep = [j for j in range(4) if kj[j] != miss]
                keep = sorted(keep, key=lambda j: kj[j])
                OB = np.array([CW[j] for j in keep])
                obj = np.vstack([OL, OB])
                imp = np.vstack([QL, QW])
                w = np.ones(len(imp))
                if extra is not None:
                    obj = np.vstack([obj, np.atleast_2d(extra[0])])
                    imp = np.vstack([imp, np.atleast_2d(extra[1])])
                    w = np.r_[w, np.full(len(np.atleast_2d(extra[0])), w_extra)]
                try:
                    ok, rv, tv = cv2.solvePnP(obj, imp, K, None, flags=cv2.SOLVEPNP_SQPNP)
                except cv2.error:
                    continue
                if not ok: continue
                ok, rv, tv = cv2.solvePnP(obj, imp, K, None, flags=cv2.SOLVEPNP_ITERATIVE,
                                          useExtrinsicGuess=True, rvec=rv, tvec=tv)
                if not ok: continue
                pr, _ = cv2.projectPoints(obj, rv, tv, K, None)
                res = np.linalg.norm(pr[:, 0] - imp, axis=1)
                R_, _ = cv2.Rodrigues(rv)
                Th = np.eye(4); Th[:3, :3] = R_; Th[:3, 3] = tv.ravel()
                cands.append((float(np.average(res, weights=w)), res, Th))
    cands.sort(key=lambda c: c[0])
    return cands


def main():
    img, cloud, K, T = N.load_pair(0)
    P2, A = N.ann_image(), N.ann_cloud()
    R, t = T[:3, :3], T[:3, 3]
    Lw = A[N.ELEMENTS['LW']['cld']]
    n, p0, _ = fit_plane(cloud[np.linalg.norm(cloud - Lw.mean(0), axis=1) < 0.9])
    n, p0, _ = fit_plane(cloud[np.abs(cloud @ n - p0) < 0.10])
    hL = float(np.mean(A[N.ELEMENTS['LB']['cld']] @ n) - p0)
    QL = L.fit_lines(P2, N.ELEMENTS['LB']['img'], img)[1][:4]
    QW = L.fit_lines(P2, N.ELEMENTS['LW']['img'], img)[1][:len(N.ELEMENTS['LW']['img'])]
    Qb = L.fit_lines(P2, N.ELEMENTS['RW']['img'], img)[1][:len(N.ELEMENTS['RW']['img'])]
    Qt = L.fit_lines(P2, N.ELEMENTS['RB']['img'], img)[1][:len(N.ELEMENTS['RB']['img'])]
    CL, CW = A[N.ELEMENTS['LB']['cld']], A[N.ELEMENTS['LW']['cld']]

    pair, dist = vertical_pairing(CL, CW, n)
    print('vertical pairing base->top', pair.tolist(), 'residual', np.round(dist, 4).tolist())
    perm = pair.tolist()
    print('is it a cyclic rotation?', all((perm[(k + 1) % 4] - perm[k]) % 4 == (perm[1] - perm[0]) % 4
                                          for k in range(4)) or sorted(
        [(perm[(k + 1) % 4] - perm[k]) % 4 for k in range(4)])[:3])

    Rc = np.vstack([A[N.ELEMENTS['RB']['cld']], A[N.ELEMENTS['RW']['cld']]]).mean(0)
    reg = cloud[np.linalg.norm(cloud - Rc, axis=1) < 0.65]
    hh = (reg @ n - p0) * np.sign(hL)
    cb_cld = reg[(hh > 0.03) & (hh < 0.12)].mean(0)
    cb_img = quad_complete(Qb).mean(0)
    Yb = A[N.ELEMENTS['RW']['cld']] @ R.T + t
    Yt = A[N.ELEMENTS['RB']['cld']] @ R.T + t

    def report(Th, tag):
        Rh, th = Th[:3, :3], Th[:3, 3]
        nc = Rh @ n; pc = p0 + float(nc @ th)
        Xb = rays(Qb, K) * (pc / (rays(Qb, K) @ nc))[:, None]
        Xt = rays(Qt, K) * ((pc + hL) / (rays(Qt, K) @ nc))[:, None]
        rre, rte = pose_err(T, Th)
        d = dict(tag=tag, rre=round(rre, 2), rte=round(rte, 3),
                 n_err=round(float(np.degrees(np.arccos(np.clip(nc @ (R @ n), -1, 1)))), 2),
                 base=round(score_like_for_like(Xb, Yb)[1], 3),
                 top=round(score_like_for_like(Xt, Yt)[1], 3))
        print(json.dumps(d))
        return d

    out = {}
    # free enumeration baseline (E42-B)
    e0, Th0, _, _ = solve_pose(CL, CW, QL, QW, K, (cb_cld, cb_img), w_extra=0.3)
    out['free_192'] = report(Th0, 'free_192')
    # prism-constrained
    cands = solve_prism(CL, CW, QL, QW, K, pair, (cb_cld, cb_img), w_extra=0.3)
    print('prism candidates', len(cands))
    out['prism_32'] = report(cands[0][2], 'prism_32')
    out['prism_res'] = [round(float(x), 1) for x in cands[0][1]]
    out['prism_cost'] = round(cands[0][0], 2)
    print('prism residuals', out['prism_res'], 'cost', out['prism_cost'])
    out['prism_top8'] = []
    for c, res, Th in cands[:8]:
        d = report(Th, 'prism_cand')
        out['prism_top8'].append(dict(cost=round(c, 2), **{k: d[k] for k in ('rre', 'rte', 'top')}))
    json.dump(out, open('experiments/freereg_elemgraph/e46_prism.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
