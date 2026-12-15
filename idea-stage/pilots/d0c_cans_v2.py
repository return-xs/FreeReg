"""D0c v2: blue-bin instance masks + PCA cylinder axis + visible rim + PnP.

Why v2: v1 fit a circle in world x-y, but the cloud is not world z-up, so the
3D rim points were wrong. Here we estimate each bin's axis by PCA, fit the top
rim in the plane perpendicular to that axis, and sample the visible arc.

Still diagnostic: the mask is lifted with GT to get the bin's 3D points, and GT
is used for evaluation. The image-side ellipse and the 3D rim are otherwise
independent; the correspondence is by angle/cyclic shift.
"""
import json

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = '/home/data/return/paper_exam/datasets'


def load():
    p = json.load(open('idea-stage/pilots/hard7_pairs.json'))[0]
    base = f'{ROOT}/{p["ds"]}/data/{p["scene"]}'
    img = np.array(Image.open(f'{base}/{p["image"]}'))
    K = np.loadtxt(f'{base}/camera-intrinsics.txt')
    cloud = np.load(f'{base}/{p["cloud"]}')
    T = np.array(json.load(open('idea-stage/pilots/hard7_meta.json'))[
        f'{p["ds"]}|{p["scene"]}|{p["image"]}|{p["cloud"]}'], float)
    return img, K, cloud, T


def blue_mask(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    m = cv2.inRange(hsv, np.array([95, 80, 40]), np.array([135, 255, 255]))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    keep = np.zeros_like(m)
    comps = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] > 3000:
            keep[lab == i] = 255
            comps.append(i)
    return keep, lab, comps


def circle_fit_2d(Q):
    x, y = Q[:, 0], Q[:, 1]
    A = np.stack([2 * x, 2 * y, np.ones_like(x)], 1)
    b = x * x + y * y
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy, c = sol
    r = np.sqrt(c + cx * cx + cy * cy)
    return np.array([cx, cy]), float(r)


def project(X, K, T):
    Y = X @ T[:3, :3].T + T[:3, 3]
    z = Y[:, 2]
    u = K[0, 0] * Y[:, 0] / np.maximum(z, 1e-6) + K[0, 2]
    v = K[1, 1] * Y[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
    return u, v, z


def main():
    img, K, cloud, T = load()
    H, W = img.shape[:2]
    mask, lab, comps = blue_mask(img)
    Y = cloud @ T[:3, :3].T + T[:3, 3]
    z = Y[:, 2]
    u = np.round(K[0, 0] * Y[:, 0] / z + K[0, 2]).astype(int)
    v = np.round(K[1, 1] * Y[:, 1] / z + K[1, 2]).astype(int)
    inb = (z > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    vis = img.copy()
    rows = []
    for ci, comp in enumerate(comps):
        cm = lab == comp
        ys, xs = np.nonzero(cm)
        if len(xs) < 100:
            continue
        # 2D top contour -> ellipse -> 8 points
        y0, y1 = ys.min(), ys.max()
        ycut = y0 + 0.30 * (y1 - y0)
        top = cm.copy(); top[int(ycut):, :] = False
        cnts, _ = cv2.findContours(top.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
        if not cnts:
            continue
        cnt = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)
        (ex, ey), (MA, ma), ang = cv2.fitEllipse(cnt)
        th = np.linspace(0, 2 * np.pi, 8, endpoint=False)
        a, b = MA / 2, ma / 2
        ca, sa = np.cos(np.deg2rad(ang)), np.sin(np.deg2rad(ang))
        p2 = np.stack([ex + a * np.cos(th) * ca - b * np.sin(th) * sa,
                       ey + a * np.cos(th) * sa + b * np.sin(th) * ca], 1)
        # 3D points of this bin
        sel = inb & cm[np.clip(v, 0, H - 1), np.clip(u, 0, W - 1)]
        P = Y[sel]
        if len(P) < 100:
            continue
        # PCA axis = largest-variance direction (tall bin)
        c = P.mean(0)
        C = np.cov((P - c).T)
        w, V = np.linalg.eigh(C)
        axis = V[:, np.argmax(w)]
        if axis[2] < 0:
            axis = -axis
        # top band along axis
        t = (P - c) @ axis
        topP = P[t >= np.quantile(t, 0.85)]
        if len(topP) < 30:
            topP = P
        # circle in plane perpendicular to axis
        e1 = np.cross(axis, np.array([0., 0., 1.]))
        if np.linalg.norm(e1) < 1e-3:
            e1 = np.cross(axis, np.array([1., 0., 0.]))
        e1 /= np.linalg.norm(e1); e2 = np.cross(axis, e1)
        Q = np.stack([(topP - c) @ e1, (topP - c) @ e2], 1)
        cen2, r = circle_fit_2d(Q)
        zc = float(np.mean((topP - c) @ axis))
        th3 = np.linspace(0, 2 * np.pi, 8, endpoint=False)
        P3 = c + zc * axis + r * (np.cos(th3)[:, None] * e1 +
                                  np.sin(th3)[:, None] * e2)
        # 2D projections of 3D rim
        u3, v3, z3 = project(P3, K, T)
        # try 8 cyclic shifts, pick lowest reprojection error after PnP
        best = None
        for shift in range(8):
            p2s = np.roll(p2, shift, axis=0)
            ok, rvec, tvec, inl = cv2.solvePnPRansac(
                P3.astype(np.float64), p2s.astype(np.float64), K, None,
                flags=cv2.SOLVEPNP_EPNP, reprojectionError=6.0,
                iterationsCount=500, confidence=0.99)
            if not ok:
                continue
            uv, _ = cv2.projectPoints(P3, rvec, tvec, K, None)
            err = float(np.mean(np.linalg.norm(uv.reshape(-1, 2) - p2s, axis=1)))
            R, _ = cv2.Rodrigues(rvec)
            re = np.rad2deg(np.arccos(np.clip((np.trace(R.T @ T[:3, :3]) - 1) / 2, -1, 1)))
            te = float(np.linalg.norm(tvec.ravel() - T[:3, 3]))
            if best is None or err < best[0]:
                best = (err, shift, re, te, rvec, tvec)
        # draw
        cv2.drawContours(vis, [cnt.astype(np.int32)], -1, (255, 0, 255), 2)
        for q in p2:
            cv2.circle(vis, (int(q[0]), int(q[1])), 4, (0, 255, 255), -1)
        for uu, vv, zz in zip(u3, v3, z3):
            if zz > 0 and 0 <= uu < W and 0 <= vv < H:
                cv2.circle(vis, (int(uu), int(vv)), 4, (255, 0, 0), -1)
        if best is not None:
            p2s = np.roll(p2, best[1], axis=0)
            for q2, q3 in zip(p2s, np.stack([u3, v3], 1)):
                cv2.line(vis, (int(q2[0]), int(q2[1])),
                         (int(q3[0]), int(q3[1])), (0, 255, 0), 1)
        rows.append(dict(comp=int(comp), npts=int(len(P)), radius=float(r),
                         axis=axis.tolist(), pnp_err=best[0] if best else None,
                         shift=best[1] if best else None,
                         rre=best[2] if best else None,
                         rte=best[3] if best else None))
    Image.fromarray(vis).save(
        'idea-stage/pilots/primitives_filtered/mit76_d0c_cans_v2.png')
    json.dump(rows, open('idea-stage/pilots/d0c_cans_v2.json', 'w'), indent=2)
    print(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main()
