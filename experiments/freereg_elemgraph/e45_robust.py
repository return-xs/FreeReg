"""E45: the pose bias is one gross outlier, not a systematic shift.

Under the true T, with the best cyclic order, the 14 residuals are
  LB [3.1, 6.6, 20.3, 6.4]  LW [13.7, 10.6, 90.1]  RB [7.6, 6.2, 9.9, 26.6]  RW [11.1, 7.6, 3.8]
and the mean 2-D residual is (-0.9, -0.4) px: no common shift.  One left-base
corner is 90 px off (that corner is the occluded one).  The enumeration ranks
poses by the MEAN residual, so that single 90 px point dominates the choice.

Here the ranking is changed to robust statistics (median / trimmed mean) and the
final refinement uses a Cauchy loss.  Nothing uses GT.
"""
import json
import sys

import numpy as np
import cv2
from scipy.optimize import least_squares
from scipy.linalg import expm

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
import experiments.freereg_elemgraph.e14_nodes as N  # noqa: E402
import experiments.freereg_elemgraph.e31_lines as L  # noqa: E402
from experiments.freereg_elemgraph.e38_floor import fit_plane  # noqa: E402
from experiments.freereg_elemgraph.e42_centroid import (  # noqa: E402
    quad_complete, score_like_for_like, solve_pose)
from experiments.freereg_elemgraph.e39_leftanchor import pose_err, rays  # noqa: E402
import itertools


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def perturb(d):
    T = np.eye(4); T[:3, :3] = expm(skew(d[:3])); T[:3, 3] = d[3:]
    return T


def candidates(CL, CW, QL, QW, K, extra=None, w_extra=1.0):
    """same enumeration as E42, but every candidate is returned with its residuals."""
    out = []
    for sl in range(4):
        for dl in (1, -1):
            OL = np.array([CL[(sl + dl * k) % 4] for k in range(4)])
            for sub in itertools.combinations(range(4), 3):
                for st in range(3):
                    for dr in (1, -1):
                        obj = np.vstack([OL, CW[[sub[(st + dr * j) % 3] for j in range(3)]]])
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
                        out.append((res, w, Th, obj, imp))
    return out


def robust_refine(Th, obj, imp, w, K, c=5.0):
    def resf(d):
        Th_ = perturb(d) @ Th
        Y = obj @ Th_[:3, :3].T + Th_[:3, 3]
        uv = np.stack([K[0, 0] * Y[:, 0] / Y[:, 2] + K[0, 2],
                       K[1, 1] * Y[:, 1] / Y[:, 2] + K[1, 2]], 1)
        r = ((uv - imp) * np.sqrt(w)[:, None]).ravel()
        # Cauchy: replaces the quadratic cost, so one 90 px point cannot dominate
        return np.sqrt(2.0) * c * np.sqrt(np.log1p((r / c) ** 2))
    sol = least_squares(resf, np.zeros(6), method='trf', diff_step=1e-4, max_nfev=600)
    return perturb(sol.x) @ Th, float(sol.cost)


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
    Yb = A[N.ELEMENTS['RW']['cld']] @ R.T + t
    Yt = A[N.ELEMENTS['RB']['cld']] @ R.T + t
    Rc = np.vstack([A[N.ELEMENTS['RB']['cld']], A[N.ELEMENTS['RW']['cld']]]).mean(0)
    reg = cloud[np.linalg.norm(cloud - Rc, axis=1) < 0.65]
    hh = (reg @ n - p0) * np.sign(hL)
    cb_cld = reg[(hh > 0.03) & (hh < 0.12)].mean(0)
    cb_img = quad_complete(Qb).mean(0)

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
    cands = candidates(CL, CW, QL, QW, K, (cb_cld, cb_img), w_extra=0.3)
    print('candidates', len(cands))
    # baseline: weighted mean
    best_mean = min(cands, key=lambda c: float(np.average(c[0], weights=c[1])))
    out['mean'] = report(best_mean[2], 'mean')
    # median
    best_med = min(cands, key=lambda c: float(np.median(c[0])))
    out['median'] = report(best_med[2], 'median')
    # trimmed: drop the largest residual
    best_trim = min(cands, key=lambda c: float(np.mean(np.sort(c[0])[:-1])))
    out['trim1'] = report(best_trim[2], 'trim1')
    # robust Cauchy refinement from the median-selected candidate
    Th_r, cost = robust_refine(best_med[2], best_med[3], best_med[4], best_med[1], K)
    out['median+cauchy'] = report(Th_r, 'median+cauchy')
    Th_r2, cost2 = robust_refine(best_trim[2], best_trim[3], best_trim[4], best_trim[1], K)
    out['trim1+cauchy'] = report(Th_r2, 'trim1+cauchy')
    out['candidate_res'] = dict(mean=[round(float(x), 1) for x in best_mean[0]],
                                median=[round(float(x), 1) for x in best_med[0]],
                                trim1=[round(float(x), 1) for x in best_trim[0]])
    print('residuals of the selected candidates', out['candidate_res'])
    json.dump(out, open('experiments/freereg_elemgraph/e45_robust.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
