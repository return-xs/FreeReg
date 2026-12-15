"""E43: does a real structural EDGE (the wall-foot crease) fill the rank the
left bin leaves empty, and does it improve the floor parameters (n_c, d_c),
which is what the right-bin lift actually consumes?

Image side : the wall-foot boundary, fitted as a line (RANSAC on Canny).
Cloud side : the same crease = wall plane (intersection) floor plane.
The wall plane is associated to the ELEMENTS (crease closest to the bins), not
by plane size: under the true T the biggest vertical plane projects at +80 deg
while the observed line is -16.7 deg, and the back wall's crease is -18 deg.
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


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def perturb(d):
    T = np.eye(4); T[:3, :3] = expm(skew(d[:3])); T[:3, 3] = d[3:]
    return T


def vertical_planes(cloud, n_floor, iters=5000, thr=0.015, min_inl=400):
    rng = np.random.default_rng(1)
    cands = {}
    for _ in range(iters):
        S = cloud[rng.choice(len(cloud), 3, replace=False)]
        nn = np.cross(S[1] - S[0], S[2] - S[0]); Ln = np.linalg.norm(nn)
        if Ln < 1e-9: continue
        nn = nn / Ln
        if abs(nn @ n_floor) > 0.35: continue
        d = float(nn @ S[0])
        key = (round(float(abs(nn[0])), 1), round(float(abs(nn[1])), 1),
               round(float(abs(nn[2])), 1), round(abs(d), 1))
        k = int((np.abs(cloud @ nn - d) < thr).sum())
        if key not in cands or k > cands[key][0]:
            cands[key] = (k, nn.copy(), d)
    out = []
    for k, nn, d in cands.values():
        if k < min_inl: continue
        I = cloud[np.abs(cloud @ nn - d) < thr]
        c = I.mean(0); _, _, vt = np.linalg.svd(I - c, full_matrices=False)
        nn = vt[2] / np.linalg.norm(vt[2]); d = float(nn @ c)
        out.append((k, nn, d))
    out.sort(key=lambda x: -x[0])
    return out


def crease(nw, dw, nf, df):
    dl = np.cross(nw, nf); dl /= np.linalg.norm(dl)
    cl = np.linalg.solve(np.vstack([nw, nf, dl]), np.array([dw, df, 0.0]))
    return cl, dl


def line_ransac(P, thr=1.5, min_len=40, iters=3000, seed=0):
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(iters):
        i, j = rng.choice(len(P), 2, replace=False)
        dd = P[j] - P[i]; Ld = np.linalg.norm(dd)
        if Ld < min_len: continue
        u = dd / Ld; nr = np.array([-u[1], u[0]])
        k = int((np.abs((P - P[i]) @ nr) < thr).sum())
        if best is None or k > best[0]: best = (k, P[i], u)
    _, p0, u = best
    S = P[np.abs((P - p0) @ np.array([-u[1], u[0]])) < thr]
    c = S.mean(0); _, _, vt = np.linalg.svd(S - c, full_matrices=False)
    u = vt[0]; nr = np.array([-u[1], u[0]]) / np.linalg.norm([-u[1], u[0]])
    return np.array([nr[0], nr[1], -float(nr @ c)]), c, u, len(S)


def main():
    img, cloud, K, T = N.load_pair(0)
    H, W = img.shape[:2]
    P2, A = N.ann_image(), N.ann_cloud()
    R, t = T[:3, :3], T[:3, 3]

    Lw = A[N.ELEMENTS['LW']['cld']]
    n, p0, _ = fit_plane(cloud[np.linalg.norm(cloud - Lw.mean(0), axis=1) < 0.9])
    n, p0, _ = fit_plane(cloud[np.abs(cloud @ n - p0) < 0.10])
    hL = float(np.mean(A[N.ELEMENTS['LB']['cld']] @ n) - p0)
    bins_c = np.vstack([A[N.ELEMENTS[c]['cld']] for c in ('LB', 'LW', 'RB', 'RW')]).mean(0)

    # ---- pick the wall whose crease is adjacent to the elements (T-free) ----
    rows = []
    for k, nw, dw in vertical_planes(cloud, n):
        cl, dl = crease(nw, dw, n, p0)
        d_bins = float(np.linalg.norm((bins_c - cl) - ((bins_c - cl) @ dl) * dl))
        rows.append(dict(inliers=k, nw=nw, dw=dw, cl=cl, dl=dl, crease_to_bins=d_bins))
    rows.sort(key=lambda r: r['crease_to_bins'])
    for r in rows[:5]:
        print('plane inl %4d  crease->bins %.2f m  n=%s d=%.2f'
              % (r['inliers'], r['crease_to_bins'], np.round(r['nw'], 2), r['dw']))
    wall = rows[0]
    cl, dl = wall['cl'], wall['dl']
    print('chosen wall: inl %d, crease->bins %.2f m' % (wall['inliers'], wall['crease_to_bins']))

    # ---- observed image line ----
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    e = cv2.Canny(cv2.GaussianBlur(g, (3, 3), 0), 40, 120)
    ys, xs = np.nonzero(e)
    m = (xs <= 260) & (ys >= 240) & (ys <= 420)
    P = np.stack([xs[m], ys[m]], 1).astype(float)
    l2, c2, u2, nin = line_ransac(P)
    n2 = l2[:2]
    print('image line: inliers %d, point (%.1f, %.1f), dir angle %.1f deg'
          % (nin, c2[0], c2[1], np.degrees(np.arctan2(u2[1], u2[0]))))

    # ---- crease samples near the elements (T-free extent) ----
    tgrid = np.arange(-4, 4.001, 0.25)
    Xall = cl[None, :] + tgrid[:, None] * dl[None, :]
    keep = np.linalg.norm(Xall - bins_c[None, :], axis=1) < 3.5
    Xline = Xall[keep]
    print('crease samples kept %d / %d' % (keep.sum(), len(tgrid)))

    def line_dist(Th, X=Xline):
        Y = X @ Th[:3, :3].T + Th[:3, 3]
        ok = Y[:, 2] > 0.3
        if ok.sum() < 3: return np.zeros(0), 0
        uv = np.stack([K[0, 0] * Y[ok, 0] / Y[ok, 2] + K[0, 2],
                       K[1, 1] * Y[ok, 1] / Y[ok, 2] + K[1, 2]], 1)
        return uv @ n2 + l2[2], int(ok.sum())

    d_true, nk = line_dist(T)
    print('TRUE-T diagnostic: %d samples, perpendicular |d| median %.1f px (p90 %.1f)'
          % (nk, np.median(np.abs(d_true)), np.percentile(np.abs(d_true), 90)))

    # ---- correspondences: left 7 + right base centroid (E42-B) ----
    QL = L.fit_lines(P2, N.ELEMENTS['LB']['img'], img)[1][:4]
    QW = L.fit_lines(P2, N.ELEMENTS['LW']['img'], img)[1][:len(N.ELEMENTS['LW']['img'])]
    Qb = L.fit_lines(P2, N.ELEMENTS['RW']['img'], img)[1][:len(N.ELEMENTS['RW']['img'])]
    Qt = L.fit_lines(P2, N.ELEMENTS['RB']['img'], img)[1][:len(N.ELEMENTS['RB']['img'])]
    CL, CW = A[N.ELEMENTS['LB']['cld']], A[N.ELEMENTS['LW']['cld']]
    Rc = np.vstack([A[N.ELEMENTS['RB']['cld']], A[N.ELEMENTS['RW']['cld']]]).mean(0)
    reg = cloud[np.linalg.norm(cloud - Rc, axis=1) < 0.65]
    hh = (reg @ n - p0) * np.sign(hL)
    cb_cld = reg[(hh > 0.03) & (hh < 0.12)].mean(0)
    cb_img = quad_complete(Qb).mean(0)
    Yb = A[N.ELEMENTS['RW']['cld']] @ R.T + t
    Yt = A[N.ELEMENTS['RB']['cld']] @ R.T + t
    Yn = R @ n; Yp = p0 + float(Yn @ t)

    e0, Th0, OBJ, IMP = solve_pose(CL, CW, QL, QW, K, (cb_cld, cb_img), w_extra=0.3)

    def report(Th, extra=()):
        Rh, th = Th[:3, :3], Th[:3, 3]
        nc = Rh @ n; pc = p0 + float(nc @ th)
        Xb = rays(Qb, K) * (pc / (rays(Qb, K) @ nc))[:, None]
        Xt = rays(Qt, K) * ((pc + hL) / (rays(Qt, K) @ nc))[:, None]
        rre, rte = pose_err(T, Th)
        d = dict(rre=round(rre, 2), rte=round(rte, 3),
                 n_err_deg=round(float(np.degrees(np.arccos(np.clip(nc @ Yn, -1, 1)))), 2),
                 d_err=round(float(abs(pc - Yp)), 3),
                 base=round(score_like_for_like(Xb, Yb)[1], 3),
                 top=round(score_like_for_like(Xt, Yt)[1], 3))
        d.update(extra)
        return d

    out = {'wall_inliers': wall['inliers'], 'wall_to_bins': round(wall['crease_to_bins'], 2),
           'image_line_inliers': nin,
           'true_T_line_median_px': round(float(np.median(np.abs(d_true))), 1),
           'point_only': report(Th0), 'pnp': round(e0, 2)}
    print('point only', json.dumps(out['point_only']))

    # ---- Jacobian spectrum of the point set ----
    def jacobian(Th, eps=1e-4):
        def proj(d):
            Th_ = perturb(d) @ Th
            Y = OBJ @ Th_[:3, :3].T + Th_[:3, 3]
            return np.stack([K[0, 0] * Y[:, 0] / Y[:, 2] + K[0, 2],
                             K[1, 1] * Y[:, 1] / Y[:, 2] + K[1, 2]], 1)
        b = proj(np.zeros(6)); J = np.zeros((b.size, 6))
        for k in range(6):
            d = np.zeros(6); d[k] = eps
            J[:, k] = ((proj(d) - b) / eps).ravel()
        return J

    J = jacobian(Th0)
    wq = np.sqrt(np.r_[np.ones(7), 0.3]).reshape(-1, 1, 1)
    Jw = (J.reshape(len(OBJ), 2, 6) * wq).reshape(-1, 6)
    ev, V = np.linalg.eigh(Jw.T @ Jw)
    names = ['wx', 'wy', 'wz', 'tx', 'ty', 'tz']
    out['eig'] = [round(float(x), 1) for x in ev]
    out['weak'] = [{nm: round(float(x), 3) for nm, x in zip(names, V[:, k])} for k in range(3)]
    print('eigenvalues', out['eig'])
    for k in range(3):
        print(' weak', k, out['weak'][k])

    # ---- point + crease line ----
    def solve_line(w, Th_init):
        def resf(d):
            Th_ = perturb(d) @ Th_init
            Y = OBJ @ Th_[:3, :3].T + Th_[:3, 3]
            uv = np.stack([K[0, 0] * Y[:, 0] / Y[:, 2] + K[0, 2],
                           K[1, 1] * Y[:, 1] / Y[:, 2] + K[1, 2]], 1)
            ww = np.sqrt(np.r_[np.ones(7), 0.3])
            r = [(uv - IMP) * ww[:, None]].append  # noqa: F841
            parts = [((uv - IMP) * ww[:, None]).ravel()]
            dl_px, _ = line_dist(Th_)
            if len(dl_px) >= 3:
                parts.append(w * dl_px)
            return np.concatenate(parts)
        sol = least_squares(resf, np.zeros(6), method='trf', diff_step=1e-4, max_nfev=800)
        return perturb(sol.x) @ Th_init, sol.cost

    # --- direction-only variant: the ~20 px offset is a nuisance, the ANGLE is not ---
    th_obs = float(np.arctan2(u2[1], u2[0]))

    def solve_dir(w, Th_init):
        def resf(d):
            Th_ = perturb(d) @ Th_init
            Y = OBJ @ Th_[:3, :3].T + Th_[:3, 3]
            uv = np.stack([K[0, 0] * Y[:, 0] / Y[:, 2] + K[0, 2],
                           K[1, 1] * Y[:, 1] / Y[:, 2] + K[1, 2]], 1)
            ww = np.sqrt(np.r_[np.ones(7), 0.3])
            parts = [((uv - IMP) * ww[:, None]).ravel()]
            Yl = Xline @ Th_[:3, :3].T + Th_[:3, 3]
            ok = Yl[:, 2] > 0.3
            if ok.sum() >= 3:
                ul = K[0, 0] * Yl[ok, 0] / Yl[ok, 2] + K[0, 2]
                vl = K[1, 1] * Yl[ok, 1] / Yl[ok, 2] + K[1, 2]
                # direction of the projected crease (fit a line, use its angle)
                du = ul - ul.mean(); dv = vl - vl.mean()
                th = float(np.arctan2(dv @ np.ones_like(du) * 0 + (du * 0 + dv).sum() * 0 + 0, 1))
                th = float(np.arctan2(np.sum(du * dv), np.sum(du * du)))
                if th < -np.pi / 2: th += np.pi
                dth = th - th_obs
                dth = (dth + np.pi / 2) % np.pi - np.pi / 2
                parts.append(np.array([w * 500.0 * dth]))
            return np.concatenate(parts)
        sol = least_squares(resf, np.zeros(6), method='trf', diff_step=1e-4, max_nfev=800)
        return perturb(sol.x) @ Th_init, sol.cost

    for w in (0.5, 1.0, 2.0):
        Th1, cost = solve_dir(w, Th0)
        out[f'point+direction(w={w})'] = report(Th1, dict(cost=round(float(cost), 2)))
        print('point+direction w=%.1f' % w, json.dumps(out[f'point+direction(w={w})']))

    for w in (0.02, 0.05, 0.1, 0.3):
        Th1, cost = solve_line(w, Th0)
        out[f'point+crease(w={w})'] = report(Th1, dict(cost=round(float(cost), 2)))
        print('point+crease w=%.1f' % w, json.dumps(out[f'point+crease(w={w})']))

    json.dump(out, open('experiments/freereg_elemgraph/e43_crease.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
