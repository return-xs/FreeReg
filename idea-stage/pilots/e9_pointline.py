"""E9: point-line solver constraint (no match deletion).

A      : feature matches -> RANSAC PnP (baseline)
A+L    : same matches, but each match whose image endpoint lies on a validated
         image segment also contributes a point-to-line residual (the projected
         3D point should stay on that image line).  Pose is refined by robust
         least squares starting from the PnP solution.

The line residual constrains direction without deleting the match, which is the
form the hard filter experiment showed is needed.
"""
import json
import sys

import cv2
import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, 'idea-stage/pilots')
from e9_fj_post import (image_segments, cloud_segments, dist_to_seg2d,  # noqa: E402
                        run_view as _unused)
from e9_ablation import target_gray, pnp, rot_axis  # noqa: E402
from e8_pnp_probe import pose_err  # noqa: E402


def fit_pose(K, Xw, uv, lines=None, lam=1.0):
    """PnP init + robust refinement with optional point-line residuals."""
    r0 = pnp(Xw, uv, K, np.eye(4))
    if r0 is None:
        return None
    # re-run PnP to get rvec/tvec
    okp, rvec, tvec, _ = cv2.solvePnPRansac(
        Xw.astype(np.float64), uv.astype(np.float64), K, None,
        reprojectionError=8.0, iterationsCount=2000, confidence=0.999,
        flags=cv2.SOLVEPNP_SQPNP)
    if not okp:
        return None
    x0 = np.r_[rvec.ravel(), tvec.ravel()]

    def resid(x):
        R, _ = cv2.Rodrigues(x[:3].reshape(3, 1))
        t = x[3:]
        Y = Xw @ R.T + t
        z = Y[:, 2]
        zz = np.maximum(z, 1e-6)
        u = K[0, 0] * Y[:, 0] / zz + K[0, 2]
        v = K[1, 1] * Y[:, 1] / zz + K[1, 2]
        rr = [u - uv[:, 0], v - uv[:, 1]]
        if lines is not None:
            a, b, c = lines.T
            rr.append(lam * (a * u + b * v + c))
        out = np.concatenate([np.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0)
                              for r in rr])
        return out

    sol = least_squares(resid, x0, loss='soft_l1', f_scale=2.0,
                        max_nfev=200, method='trf')
    R, _ = cv2.Rodrigues(sol.x[:3].reshape(3, 1))
    Tn = np.eye(4); Tn[:3, :3] = R; Tn[:3, 3] = sol.x[3:]
    # reprojection inliers
    Y = Xw @ R.T + Tn[:3, 3]
    z = np.maximum(Y[:, 2], 1e-6)
    u = K[0, 0] * Y[:, 0] / z + K[0, 2]
    v = K[1, 1] * Y[:, 1] / z + K[1, 2]
    err = np.hypot(u - uv[:, 0], v - uv[:, 1])
    return Tn, int(np.sum(err <= 5)), float(np.median(err))


def run_pair(pi):
    d = np.load(f'idea-stage/pilots/e5v4/{pi}.npz', allow_pickle=True)
    img = d['image']; cloud = d['cloud']; K = d['K']; T = d['T']
    H, W = img.shape[:2]
    e_img = d['edge_img']; edge = d['cloud_edge']
    da3 = np.load(f'idea-stage/pilots/da3_depth/{pi}.npy')
    segsI = image_segments(img, da3, K, H, W)
    segsC = cloud_segments(cloud, edge)
    rows = []
    for name, Tc in views(T):
        dr, tgt_g = target_gray(cloud, K, Tc, H, W)
        Xe = cloud[edge]
        Y = Xe @ Tc[:3, :3].T + Tc[:3, 3]
        z = Y[:, 2]
        u = K[0, 0] * Y[:, 0] / z + K[0, 2]
        v = K[1, 1] * Y[:, 1] / z + K[1, 2]
        ok = (z > 0.1) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        ui = np.clip(np.round(u).astype(int), 0, W - 1)
        vi = np.clip(np.round(v).astype(int), 0, H - 1)
        ok &= np.isfinite(dr[vi, ui]) & ~(z > dr[vi, ui] + 0.03)
        tgtA = np.stack([u[ok], v[ok]], 1)
        XwA = Xe[ok]
        ys, xs = np.nonzero(e_img)
        srcA = np.stack([xs, ys], 1).astype(float)
        # matches (same as e9_fj_post)
        import torch
        from experiments.freereg_matchanything.extract import MatchAnything
        from e8_pnp_probe import sample_feats, l2
        g0 = torch.from_numpy(img.mean(2))[None, None].float().cuda() / 255.
        g1 = torch.from_numpy(tgt_g)[None, None].float().cuda() / 255.
        with torch.no_grad():
            ret = NET.backbone(torch.cat([g0, g1], 0))
            c0, c1 = ret['feats_c'].split(1)
            c0, c1 = NET.loftr_coarse(c0, c1, None, None)

            def chn(p):
                return p / (p.norm(dim=0, keepdim=True) + 1e-6)
            F0 = sample_feats(chn(c0[0]), srcA, H, W).cpu().numpy()
            F1 = sample_feats(chn(c1[0]), tgtA, H, W).cpu().numpy()
        F0, F1 = l2(F0), l2(F1)
        sim = F0 @ F1.T
        nn01 = sim.argmax(1); nn10 = sim.argmax(0)
        best = sim.max(1); second = np.sort(sim, 1)[:, -2]
        m = (nn10[nn01] == np.arange(len(nn01))) & ((1 - best) < 0.92 * (1 - second))
        suv, tuv = srcA[m], tgtA[nn01[m]]
        Xw = XwA[nn01[m]]
        if len(suv) < 6:
            rows.append(dict(view=name, cfg='A', nmatch=int(len(suv)), fail='match'))
            rows.append(dict(view=name, cfg='A+L', nmatch=int(len(suv)), fail='match'))
            continue
        # baseline A
        rA = pnp(Xw, suv, K, T) or dict(inliers=0)
        rA = {k: v for k, v in rA.items() if k != 'nmatch'}
        rows.append(dict(view=name, cfg='A', nmatch=int(len(suv)), **rA))
        # point-line
        si, _ = dist_to_seg2d(suv, segsI, 3.0)
        lines = np.full((len(suv), 3), 0.0)
        hasline = np.zeros(len(suv), bool)
        for k in range(len(suv)):
            if si[k] < 0:
                continue
            x1, y1, x2, y2 = segsI[si[k]]
            a, b, c = y1 - y2, x2 - x1, x1 * y2 - x2 * y1
            n = np.hypot(a, b)
            if n < 1e-9:
                continue
            lines[k] = [a / n, b / n, c / n]
            hasline[k] = True
        # only line matches contribute line residuals; others get zero rows
        res = fit_pose(K, Xw, suv, lines=lines, lam=1.0)
        if res is None:
            rows.append(dict(view=name, cfg='A+L', nmatch=int(len(suv)), fail='pnp'))
            continue
        Tn, inl, med = res
        rre, rte = pose_err(T, Tn)
        rows.append(dict(view=name, cfg='A+L', nmatch=int(len(suv)), inliers=inl,
                         rre=float(rre), rte=float(rte),
                         rte_t=float(np.linalg.norm(Tn[:3, 3] - T[:3, 3])),
                         line_frac=float(hasline.mean())))
    return rows


def views(T):
    out = [('gt', T)]
    for ax, axis in (('x', (1, 0, 0)), ('y', (0, 1, 0))):
        Rc = rot_axis(axis, 5)
        Tc = np.eye(4); Tc[:3, :3] = Rc @ T[:3, :3]; Tc[:3, 3] = Rc @ T[:3, 3]
        out.append((f'rot{ax}5', Tc))
    Tc = T.copy(); Tc[0, 3] += 0.1; out.append(('t0_0.1', Tc))
    return out


NET = None
if __name__ == '__main__':
    from experiments.freereg_matchanything.extract import MatchAnything
    pi = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    NET = MatchAnything(dict(model_name='matchanything_eloftr', img_resize=832,
                             match_threshold=0.001)).net
    NET.eval()
    rows = run_pair(pi)
    print(json.dumps(rows), flush=True)
    json.dump(rows, open(f'idea-stage/pilots/e9_pointline_pair{pi}.json', 'w'), indent=2)
