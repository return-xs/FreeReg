"""E39: is the floor really mutual help, or was E38 just using the true T?

E38 placed the cloud's floor in the camera frame with the TRUE extrinsic, so its
3.9/4.9 cm is oracle-conditioned (the same defect the review caught in E35).

Honest version: estimate T from the LEFT bin only (the element we trust), then
use that T everywhere.  Anchors: left top (4 pts), left base ring (3 pts),
both (7 pts).  Right-bin mechanisms:
  (A) lift the right-bin image corners with the cloud depth rendered under T_hat
      (the standard "project the cloud into the image" route)
  (B) ray x floor plane, floor placed in the camera frame by T_hat
GT is used only for scoring.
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
from cn_crossmodal_pilot import render_depth  # noqa: E402
from experiments.freereg_elemgraph.e38_floor import fit_plane, best_assign  # noqa: E402


def assignments(obj, imgp):
    """enumerate the correspondence hypotheses for one element group."""
    m, k = len(obj), len(imgp)
    for sub in itertools.combinations(range(m), k):
        for st in range(k):
            for dr in (1, -1):
                yield np.ascontiguousarray(obj[[sub[(st + dr * j) % k] for j in range(k)]], float)


def solve_T(groups, K):
    """groups: [(cloud pts, image pts), ...] -> PnP candidates sorted by reprojection."""
    cands, seen = [], set()
    for combo in itertools.product(*[assignments(o, p) for o, p in groups]):
        O = np.vstack(combo)
        imp = np.vstack([p for _, p in groups])
        key = np.round(O, 4).tobytes()
        if key in seen: continue
        seen.add(key)
        # SQPNP needs the 2D/3D sizes to match exactly, which they now do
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
        R, _ = cv2.Rodrigues(rv)
        Th = np.eye(4); Th[:3, :3] = R; Th[:3, 3] = tv.ravel()
        cands.append((e, Th))
    cands.sort(key=lambda c: c[0])
    return cands


def pose_err(T1, T2):
    R1, t1 = T1[:3, :3], T1[:3, 3]; R2, t2 = T2[:3, :3], T2[:3, 3]
    re = np.degrees(np.arccos(np.clip((np.trace(R1.T @ R2) - 1) / 2, -1, 1)))
    return float(re), float(np.linalg.norm((-R1.T @ t1) - (-R2.T @ t2)))


def rays(uv, K):
    return np.stack([(uv[:, 0] - K[0, 2]) / K[0, 0],
                     (uv[:, 1] - K[1, 2]) / K[1, 1], np.ones(len(uv))], 1)


def lift_render(uv, zbuf, K):
    H, W = zbuf.shape
    z = np.array([zbuf[int(np.clip(round(v), 0, H - 1)), int(np.clip(u, 0, W - 1))]
                  for u, v in uv])
    z = np.where(np.isfinite(z), z, np.nanmedian(zbuf[np.isfinite(zbuf)]))
    return rays(uv, K) * z[:, None]


def main():
    img, cloud, K, T = N.load_pair(0)
    H, W = img.shape[:2]
    P2, A = N.ann_image(), N.ann_cloud()
    R, t = T[:3, :3], T[:3, 3]

    Lw = A[N.ELEMENTS['LW']['cld']]
    near = cloud[np.linalg.norm(cloud - Lw.mean(0), axis=1) < 0.9]
    n, p0, _ = fit_plane(near)
    n, p0, _ = fit_plane(cloud[np.abs(cloud @ n - p0) < 0.10])
    hL = float(np.mean(A[N.ELEMENTS['LB']['cld']] @ n) - p0)

    QL = L.fit_lines(P2, N.ELEMENTS['LB']['img'], img)[1][:4]
    QW = L.fit_lines(P2, N.ELEMENTS['LW']['img'], img)[1][:len(N.ELEMENTS['LW']['img'])]
    Qb = L.fit_lines(P2, N.ELEMENTS['RW']['img'], img)[1][:len(N.ELEMENTS['RW']['img'])]
    Qt = L.fit_lines(P2, N.ELEMENTS['RB']['img'], img)[1][:len(N.ELEMENTS['RB']['img'])]
    CL, CW = A[N.ELEMENTS['LB']['cld']], A[N.ELEMENTS['LW']['cld']]
    Yb = A[N.ELEMENTS['RW']['cld']] @ R.T + t
    Yt = A[N.ELEMENTS['RB']['cld']] @ R.T + t

    def evaluate(Th):
        Rh, th = Th[:3, :3], Th[:3, 3]
        nc = Rh @ n; pc = p0 + float(nc @ th)
        zbuf = render_depth(cloud, K, Th, H, W, splat=1)
        row = {}
        for tag, Q, Yr, off in (('right_base', Qb, Yb, 0.0), ('right_top', Qt, Yt, hL)):
            r = rays(Q, K)
            Xf = r * ((pc + off) / (r @ nc))[:, None]
            Xr = lift_render(Q, zbuf, K)
            row[f'{tag}_floor'] = round(float(np.linalg.norm(Xf.mean(0) - Yr.mean(0))), 3)
            row[f'{tag}_render'] = round(float(np.linalg.norm(Xr.mean(0) - Yr.mean(0))), 3)
        return row

    groups = {'LB(4)': [(CL, QL)], 'LW(3)': [(CW, QW)], 'LB+LW(7)': [(CL, QL), (CW, QW)]}
    out = {}
    for name, g in groups.items():
        cands = solve_T(g, K)
        if not cands:
            out[name] = None; continue
        repj, Th = cands[0]
        rre, rte = pose_err(T, Th)
        row = dict(anchor=name, n_cands=len(cands), pnp_reproj=round(repj, 2),
                   rre=round(rre, 2), rte=round(rte, 3))
        row.update(evaluate(Th))
        # spread over the top candidates (planar / P3P ambiguity)
        errs = [evaluate(Tc) for _, Tc in cands[:8]]
        for key in ('right_base_floor', 'right_top_floor'):
            row[key + '_spread'] = [v[key] for v in errs]
        out[name] = row
        print(json.dumps(row))

    nc_o = R @ n; pc_o = p0 + float(nc_o @ t)
    Xb_o = rays(Qb, K) * (pc_o / (rays(Qb, K) @ nc_o))[:, None]
    Xt_o = rays(Qt, K) * ((pc_o + hL) / (rays(Qt, K) @ nc_o))[:, None]
    out['oracle_T'] = dict(
        right_base_floor=round(float(np.linalg.norm(Xb_o.mean(0) - Yb.mean(0))), 3),
        right_top_floor=round(float(np.linalg.norm(Xt_o.mean(0) - Yt.mean(0))), 3))
    print('oracle', out['oracle_T'])
    json.dump(out, open('experiments/freereg_elemgraph/e39_leftanchor.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
