"""D0c: the two blue bins in mit_76_studyroom.

Image side: blue mask -> two components -> top contour -> ellipse -> 8 points.
Cloud side: points whose GT projection falls in each mask -> top band -> circle
fit -> 8 points. Match by ellipse angle, run PnP, and visualize every step.

Diagnostic only: GT pose is used to lift the mask into 3D and to project the
3D circle; the point is to test whether visible contour/rim vertices exist and
whether 8 of them can recover pose.
"""
import json

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.optimize import least_squares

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
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m, 8)
    keep = np.zeros_like(m)
    comps = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] > 3000:
            keep[lab == i] = 255
            comps.append(i)
    return keep, lab, comps


def circle_fit_xy(P):
    x, y = P[:, 0], P[:, 1]
    A = np.stack([2 * x, 2 * y, np.ones_like(x)], 1)
    b = x * x + y * y
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy, c = sol
    r = np.sqrt(c + cx * cx + cy * cy)
    return cx, cy, r


def main():
    img, K, cloud, T = load()
    H, W = img.shape[:2]
    mask, lab, comps = blue_mask(img)
    vis = img.copy()
    rows = []
    # project cloud
    Y = cloud @ T[:3, :3].T + T[:3, 3]
    z = Y[:, 2]
    u = np.round(K[0, 0] * Y[:, 0] / z + K[0, 2]).astype(int)
    v = np.round(K[1, 1] * Y[:, 1] / z + K[1, 2]).astype(int)
    inb = (z > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    # per component
    for ci, comp in enumerate(comps):
        cm = (lab == comp)
        ys, xs = np.nonzero(cm)
        if len(xs) < 100:
            continue
        # top contour: top 30% of the component's y range
        y0, y1 = ys.min(), ys.max()
        ycut = y0 + 0.30 * (y1 - y0)
        top = cm.copy()
        top[int(ycut):, :] = False
        cnts, _ = cv2.findContours(top.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
        if not cnts:
            continue
        cnt = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)
        if len(cnt) < 5:
            continue
        (ex, ey), (MA, ma), ang = cv2.fitEllipse(cnt)
        # sample 8 points on the ellipse
        th = np.linspace(0, 2 * np.pi, 8, endpoint=False)
        a, b = MA / 2, ma / 2
        ca, sa = np.cos(np.deg2rad(ang)), np.sin(np.deg2rad(ang))
        px = ex + a * np.cos(th) * ca - b * np.sin(th) * sa
        py = ey + a * np.cos(th) * sa + b * np.sin(th) * ca
        pts2 = np.stack([px, py], 1)
        # cloud points in this component
        sel = inb & cm[np.clip(v, 0, H - 1), np.clip(u, 0, W - 1)]
        P = Y[sel]
        if len(P) < 50:
            continue
        # top band in world z (bins stand on the floor, z up)
        zlo = np.quantile(P[:, 2], 0.85)
        topP = P[P[:, 2] >= zlo]
        if len(topP) < 20:
            topP = P
        cx, cy, r = circle_fit_xy(topP)
        zc = float(np.median(topP[:, 2]))
        th3 = np.linspace(0, 2 * np.pi, 8, endpoint=False)
        P3 = np.stack([cx + r * np.cos(th3), cy + r * np.sin(th3),
                       np.full_like(th3, zc)], 1)
        # match by angle: sort both by angle around their centres
        def order(pts, c):
            a = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
            return pts[np.argsort(a)]
        # 2D and 3D angle conventions differ; try both orders and pick lower
        # reprojection error after PnP
        u3, v3, z3 = (lambda X: (K[0, 0] * X[:, 0] / X[:, 2] + K[0, 2],
                                 K[1, 1] * X[:, 1] / X[:, 2] + K[1, 2], X[:, 2]))(
            P3 @ T[:3, :3].T + T[:3, 3])
        best = None
        for shift in range(8):
            p2 = np.roll(pts2, shift, axis=0)
            ok, rvec, tvec, inl = cv2.solvePnPRansac(
                P3.astype(np.float64), p2.astype(np.float64), K, None,
                flags=cv2.SOLVEPNP_EPNP, reprojectionError=5.0,
                iterationsCount=300, confidence=0.99)
            if not ok:
                continue
            uv, _ = cv2.projectPoints(P3, rvec, tvec, K, None)
            err = float(np.mean(np.linalg.norm(uv.reshape(-1, 2) - p2, axis=1)))
            if best is None or err < best[0]:
                best = (err, shift, rvec, tvec, inl)
        # draw
        cv2.drawContours(vis, [cnt.astype(np.int32)], -1, (255, 0, 255), 2)
        for q in pts2:
            cv2.circle(vis, (int(q[0]), int(q[1])), 4, (0, 255, 255), -1)
        for uu, vv in zip(u3, v3):
            if 0 <= uu < W and 0 <= vv < H:
                cv2.circle(vis, (int(uu), int(vv)), 4, (255, 0, 0), -1)
        if best is not None:
            p2 = np.roll(pts2, best[1], axis=0)
            for a, bb in zip(pts2, p2):
                pass
            for q2, q3 in zip(p2, np.stack([u3, v3], 1)):
                cv2.line(vis, (int(q2[0]), int(q2[1])),
                         (int(q3[0]), int(q3[1])), (0, 255, 0), 1)
        rows.append(dict(comp=int(comp), npts_cloud=int(len(P)),
                         ntop=int(len(topP)), radius=float(r),
                         ellipse=(float(ex), float(ey), float(MA), float(ma)),
                         pnp_err=best[0] if best else None,
                         shift=best[1] if best else None))
    Image.fromarray(vis).save('idea-stage/pilots/primitives_filtered/mit76_d0c_cans.png')
    # 3D plot of the cloud and fitted rims
    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(cloud[::3, 0], cloud[::3, 1], cloud[::3, 2], s=1, c='lightgray')
    for ci, comp in enumerate(comps):
        cm = (lab == comp)
        sel = inb & cm[np.clip(v, 0, H - 1), np.clip(u, 0, W - 1)]
        P = Y[sel]
        if len(P) < 50:
            continue
        ax.scatter(P[::2, 0], P[::2, 1], P[::2, 2], s=2, c='green')
    ax.set_title('mit_76: blue bins lifted by GT; image rim vs 3D rim')
    ax.set_box_aspect((1, 1, 1))
    plt.tight_layout()
    plt.savefig('idea-stage/pilots/primitives_filtered/mit76_d0c_cans_cloud.png',
                dpi=160)
    plt.close(fig)
    json.dump(rows, open('idea-stage/pilots/d0c_cans.json', 'w'), indent=2)
    print(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main()
