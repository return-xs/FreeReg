"""E65 prototype: detect the 8 box corners of each bin on the cloud side, then
solve the pose by 2D-3D PnP against the image-visible corners.

Cloud side (no annotations used to build the corners):
  top face  = points within a 14 cm height band below the ROI's top
  rectangle = minAreaRect of the top-face points in the floor-plane basis
  4 top corners + 4 base corners (same u,v, floor height) = 8 corners

Image side (annotations, oracle for now): 4 top + 3 base corners per bin.
Correspondence is unknown: enumerate cyclic shifts/directions of the cloud
rectangle and the missing base corner, solve PnP for each, keep the solution
with the lowest reprojection error.
"""
import itertools
import sys

import cv2
import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')

from experiments.freereg_elemgraph import e14_nodes as N  # noqa: E402
from experiments.freereg_elemgraph.detect_elements import floor_plane  # noqa: E402
from experiments.freereg_multiedge.common import load_pair  # noqa: E402
from experiments.freereg_e64_rotatecorners.e64_g0 import ransac_planes  # noqa: E402


def room_frame(cloud):
    nf, df, _ = floor_plane(cloud)
    up = nf / (np.linalg.norm(nf) + 1e-9)
    if up @ (cloud.mean(0) - up * df) < 0:
        up = -up
    d = df if up @ nf > 0 else -df
    e1 = np.cross(up, np.array([1.0, 0, 0])); e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    return up, d, e1, e2


def detect_box(cloud, center, up, dfloor, e1, e2, band=0.14):
    roi = cloud[np.linalg.norm(cloud - center, axis=1) < 0.30]
    planes = ransac_planes(roi, thr=0.012, min_inl=80)
    horiz = []
    for p in planes:
        if abs(p['n'] @ up) <= 0.9:
            continue
        pts = roi[p['inl']]
        cen = pts.mean(0)
        d = cen - center
        dh = d - up * (d @ up)
        # the top face must sit over the object, not on the wall/floor behind it
        if np.linalg.norm(dh) > 0.20 or p['n_inl'] < 100:
            continue
        horiz.append(p)
    if not horiz:
        return None, None, roi, None, None
    pl = max(horiz, key=lambda q: np.median(roi[q['inl']] @ up))
    top = roi[pl['inl']]
    u = top @ e1; v = top @ e2
    rect = cv2.minAreaRect(np.stack([u, v], 1).astype(np.float32))
    # refine the rectangle on the RIM points (near the initial rectangle edge),
    # not on all top-plane points: the lid's inner surface and the body top
    # elongate the plain minAreaRect (LB 0.33x0.40 vs the true 0.45x0.28).
    (cx0, cy0), (w0, h0), th0 = rect
    xy = np.stack([u, v], 1)
    def _rd(p, cx, cy, th, w, h):
        c, s_ = np.cos(th), np.sin(th)
        dx, dy = p[0] - cx, p[1] - cy
        x, y = c * dx + s_ * dy, -s_ * dx + c * dy
        q = np.abs(np.array([x, y])) - np.array([w / 2, h / 2])
        return float(np.linalg.norm(np.maximum(q, 0)) + min(max(q[0], q[1]), 0))
    d0 = np.array([_rd(p, cx0, cy0, np.radians(th0), w0, h0) for p in xy])
    rim = xy[np.abs(d0) < 0.015]
    if len(rim) >= 20:
        from scipy.optimize import least_squares
        lb = [cx0 - 0.05, cy0 - 0.05, np.radians(th0) - 0.25, 0.6 * w0, 0.6 * h0]
        ub = [cx0 + 0.05, cy0 + 0.05, np.radians(th0) + 0.25, 1.4 * w0, 1.4 * h0]
        sol = least_squares(lambda q: np.array([_rd(p, *q) for p in rim]),
                            [cx0, cy0, np.radians(th0), w0, h0], bounds=(lb, ub),
                            loss='soft_l1', f_scale=0.01)
        cx0, cy0, th0, w0, h0 = sol.x
    c, s_ = np.cos(th0), np.sin(th0)
    box = np.array([[cx0 + c * a - s_ * b, cy0 + s_ * a + c * b]
                    for a, b in [(-w0 / 2, -h0 / 2), (w0 / 2, -h0 / 2),
                                 (w0 / 2, h0 / 2), (-w0 / 2, h0 / 2)]])
    hm = float(np.median(top @ up - dfloor))
    top3 = np.array([a * e1 + b * e2 + up * (hm + dfloor) for a, b in box])
    base3 = np.array([a * e1 + b * e2 + up * (0.0 + dfloor) for a, b in box])
    # bins taper: the base footprint is ~10 % smaller than the lid
    bc = base3.mean(0)
    base3 = bc + 0.90 * (base3 - bc)
    return top3, base3, roi, hm, hm


def pose_err(T_gt, T):
    R = T_gt[:3, :3].T @ T[:3, :3]
    ang = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    te = np.linalg.norm(T_gt[:3, 3] - T[:3, 3])
    return ang, te


def main():
    P = load_pair(0)
    cloud, K = P['cloud'], P['K']
    A = N.ann_cloud(); P2 = N.ann_image(); E = N.ELEMENTS
    up, dfloor, e1, e2 = room_frame(cloud)
    print('up', np.round(up, 2), 'floor d', round(dfloor, 3))

    X3, X2, meta = [], [], []
    for code, base in (('LB', 'LW'), ('RB', 'RW')):
        c = A[E[code]['cld']].mean(0)
        top3, base3, roi, htop, hm = detect_box(cloud, c, up, dfloor, e1, e2)
        if top3 is None:
            print(code, 'no horizontal top plane'); continue
        print(code, 'detected top corners:\n', np.round(top3, 3))
        X3.append(top3); X3.append(base3)
        meta.append((code, base, len(X3) - 2))

    # image corners per bin: 4 top + 3 base (annotation, oracle)
    for code, base, k in meta:
        uv_top = P2[E[code]['img']]
        uv_base = P2[E[base]['img']]
        print(code, 'image top', np.round(uv_top, 1).tolist(), 'base', np.round(uv_base, 1).tolist())

    # enumerate: per bin, top cyclic shift (4) x direction (2) x missing base (4) x base shift (3) x dir (2)
    best = None
    for s1 in range(4):
        for d1 in (1, -1):
            for s2 in range(4):
                for d2 in (1, -1):
                    for miss in range(4):
                        pts3, pts2 = [], []
                        ok = True
                        for (code, base, k) in meta:
                            T3 = X3[k]; B3 = X3[k + 1]
                            uv_top = P2[E[code]['img']]
                            uv_base = P2[E[base]['img']]
                            # top: image order i -> cloud index (s1 + d1*i) % 4
                            for i in range(4):
                                pts3.append(T3[(s1 + d1 * i) % 4]); pts2.append(uv_top[i])
                            # base: image has 3 points; cloud base corners are under top corners
                            # assign image base j to cloud top index (s2 + d2*j) % 4, skipping `miss`
                            avail = [q for q in range(4) if q != miss]
                            for j in range(3):
                                q = avail[(s2 + d2 * j) % 3]
                                pts3.append(B3[q]); pts2.append(uv_base[j])
                        pts3 = np.array(pts3, np.float32); pts2 = np.array(pts2, np.float32)
                        okp, rvec, tvec, inl = cv2.solvePnPRansac(
                            pts3, pts2, K, None, flags=cv2.SOLVEPNP_EPNP,
                            reprojectionError=8.0, iterationsCount=200, confidence=0.99)
                        if not okp or inl is None or len(inl) < 6:
                            continue
                        proj, _ = cv2.projectPoints(pts3, rvec, tvec, K, None)
                        err = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - pts2, axis=1)))
                        if best is None or err < best[0]:
                            R, _ = cv2.Rodrigues(rvec)
                            T = np.eye(4); T[:3, :3] = R; T[:3, 3] = tvec.ravel()
                            best = (err, T, (s1, d1, s2, d2, miss), len(inl))
    if best is None:
        print('no PnP solution')
        return
    err, T, cfg, ninl = best
    rre, rte = pose_err(P['T'], T)
    print('best reproj %.2f px  inliers %d  cfg %s' % (err, ninl, cfg))
    print('RRE %.2f deg   RTE %.3f m' % (rre, rte))


if __name__ == '__main__':
    main()
