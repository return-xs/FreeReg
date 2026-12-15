"""D0c v3: two blue bins, correct pose evaluation, joint PnP, ambiguity check.

v1/v2 bug: PnP was solved on points already in the *camera* frame (Y = X @ T^T +
t), so the returned R,t was a residual on top of GT, not a cloud->camera pose;
the reported RRE/RTE therefore did not mean what they looked like. v3 uses
cloud-frame points X and compares the solved R,t against T directly.

Pipeline (diagnostic, GT used only to lift masks and to evaluate):
  1. image: blue mask -> 2 connected components (the two bins).
  2. cloud: points whose GT projection falls in each mask -> that bin's visible
     shell.
  3. up = floor-plane normal, oriented toward the camera centre. The floor is
     the largest RANSAC plane of the cloud, and the bins stand on it.
  4. per bin: top band along `up`, circle fit in the plane perpendicular to
     `up`, 8 rim samples sorted by angle.
  5. image ellipse -> 8 contour samples.
  6. joint 8x8 cyclic-shift search, one PnP over the 16 points of both bins.
  7. ambiguity check: fit the plane of the 16 3D points, mirror them across it,
     re-run PnP; if the mirrored pose has comparable reprojection error, the
     configuration is flagged planar-degenerate.
"""
import itertools
import json

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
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
    comps = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] > 3000]
    return lab, comps


def project(X, K, T):
    Y = X @ T[:3, :3].T + T[:3, 3]
    z = Y[:, 2]
    u = K[0, 0] * Y[:, 0] / np.maximum(z, 1e-6) + K[0, 2]
    v = K[1, 1] * Y[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
    return u, v, z


def circle_fit_2d(Q):
    x, y = Q[:, 0], Q[:, 1]
    A = np.stack([2 * x, 2 * y, np.ones_like(x)], 1)
    b = x * x + y * y
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy, c = sol
    return np.array([cx, cy]), float(np.sqrt(max(c + cx * cx + cy * cy, 1e-9)))


def floor_up(cloud, T):
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(cloud)
    best = None
    for _ in range(4):
        model, inl = pc.segment_plane(0.02, 3, 800)
        if best is None or len(inl) > len(best[1]):
            best = (np.array(model[:3], float), inl)
        pc = pc.select_by_index(inl, invert=True)
        if len(pc.points) < 300:
            break
    n, inl = best
    n = n / np.linalg.norm(n)
    d = -float(np.mean(np.asarray(cloud)[inl] @ n))
    C = -T[:3, :3].T @ T[:3, 3]
    if n @ C + d < 0:          # orient toward the camera = up
        n, d = -n, -d
    return n, d, len(inl)


def rim_from_bin(X, up, ntop=8):
    h = X @ up
    band = X[h >= np.quantile(h, 0.85)]
    if len(band) < 30:
        band = X
    c = band.mean(0)
    e1 = np.cross(up, np.array([0., 0., 1.]))
    if np.linalg.norm(e1) < 1e-3:
        e1 = np.cross(up, np.array([1., 0., 0.]))
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    Q = np.stack([(band - c) @ e1, (band - c) @ e2], 1)
    cen, r = circle_fit_2d(Q)
    zc = float(np.mean(band @ up))
    th = np.linspace(0, 2 * np.pi, ntop, endpoint=False)
    P3 = (c + cen[0] * e1 + cen[1] * e2 + (zc - c @ up) * up +
          r * (np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2))
    return P3, r, band, (e1, e2)


def ellipse_points(cnt, n=8):
    (ex, ey), (MA, ma), ang = cv2.fitEllipse(cnt)
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    a, b = MA / 2, ma / 2
    ca, sa = np.cos(np.deg2rad(ang)), np.sin(np.deg2rad(ang))
    return np.stack([ex + a * np.cos(th) * ca - b * np.sin(th) * sa,
                     ey + a * np.cos(th) * sa + b * np.sin(th) * ca], 1)


def pose_err(rvec, tvec, T):
    R, _ = cv2.Rodrigues(rvec)
    re = np.rad2deg(np.arccos(np.clip((np.trace(R.T @ T[:3, :3]) - 1) / 2, -1, 1)))
    te = float(np.linalg.norm(tvec.ravel() - T[:3, 3]))
    return float(re), te


def fit_plane(X):
    c = X.mean(0)
    _, _, V = np.linalg.svd(X - c, full_matrices=False)
    n = V[-1]
    return c, n / np.linalg.norm(n)


def main():
    img, K, cloud, T = load()
    H, W = img.shape[:2]
    lab, comps = blue_mask(img)
    up, dfloor, nfloor = floor_up(cloud, T)
    u, v, z = project(cloud, K, T)
    inb = (z > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    ui = np.clip(np.round(u).astype(int), 0, W - 1)
    vi = np.clip(np.round(v).astype(int), 0, H - 1)

    rims, p2s, bins, radii = [], [], [], []
    vis = img.copy()
    overlay = img.copy()
    for ci, comp in enumerate(comps):
        cm = lab == comp
        overlay[cm] = (0.55 * overlay[cm] + 0.45 * np.array([255, 60, 60]))
        ys, xs = np.nonzero(cm)
        y0, y1 = ys.min(), ys.max()
        top = cm.copy()
        top[int(y0 + 0.30 * (y1 - y0)):, :] = False
        cnts, _ = cv2.findContours(top.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
        if not cnts:
            continue
        cnt = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)
        p2 = ellipse_points(cnt)
        sel = inb & cm[vi, ui]
        X = cloud[sel]
        zc_ = z[sel]
        if len(X) < 100:
            continue
        # depth gate: a 2D mask selects every surface along the ray, including
        # the wall/floor behind the bin; keep the nearest slab only.
        keep = zc_ <= np.quantile(zc_, 0.2) + 0.35
        X, zc_ = X[keep], zc_[keep]
        if len(X) < 100:
            continue
        P3, r, band, (e1, e2) = rim_from_bin(X, up)
        rims.append(P3)
        p2s.append(p2)
        bins.append(dict(mask=np.median(band, 0), npts=int(len(X)),
                         radius=float(r)))
        radii.append(r)
        vis = cv2.addWeighted(overlay, 0.55, vis, 0.45, 0)
        cv2.drawContours(vis, [cnt.astype(np.int32)], -1, (255, 0, 255), 2)
        for q in p2:
            cv2.circle(vis, (int(q[0]), int(q[1])), 4, (0, 255, 255), -1)

    if len(rims) != 2:
        print('need exactly two bins, got', len(rims))
        return
    X3 = np.vstack(rims)
    P2 = np.vstack(p2s)
    best = None
    for s1, s2 in itertools.product(range(8), repeat=2):
        p2 = np.vstack([np.roll(p2s[0], s1, 0), np.roll(p2s[1], s2, 0)])
        ok, rvec, tvec, inl = cv2.solvePnPRansac(
            X3.astype(np.float64), p2.astype(np.float64), K, None,
            flags=cv2.SOLVEPNP_EPNP, reprojectionError=6.0,
            iterationsCount=800, confidence=0.999)
        if not ok or rvec is None:
            continue
        uv, _ = cv2.projectPoints(X3, rvec, tvec, K, None)
        err = float(np.mean(np.linalg.norm(uv.reshape(-1, 2) - p2, axis=1)))
        re, te = pose_err(rvec, tvec, T)
        if best is None or err < best['err']:
            best = dict(err=err, s1=s1, s2=s2, rre=re, rte=te,
                        rvec=rvec, tvec=tvec, p2=p2)
    # coplanarity / degeneracy
    c16, n16 = fit_plane(X3)
    plane_res = float(np.abs((X3 - c16) @ n16).max())
    # mirrored configuration
    Xm = X3 - 2 * ((X3 - c16) @ n16)[:, None] * n16
    ok2, rvec2, tvec2, _ = cv2.solvePnPRansac(
        Xm.astype(np.float64), best['p2'].astype(np.float64), K, None,
        flags=cv2.SOLVEPNP_EPNP, reprojectionError=6.0,
        iterationsCount=800, confidence=0.999)
    uv2, _ = cv2.projectPoints(Xm, rvec2, tvec2, K, None)
    err_m = float(np.mean(np.linalg.norm(uv2.reshape(-1, 2) - best['p2'], axis=1)))
    re_m, te_m = pose_err(rvec2, tvec2, T)
    # draw matched correspondences with the solved pose
    for i in range(len(X3)):
        cv2.line(vis, (int(best['p2'][i, 0]), int(best['p2'][i, 1])),
                 (int(best['p2'][i, 0]), int(best['p2'][i, 1])), (0, 255, 0), 1)
    uv, _ = cv2.projectPoints(X3, best['rvec'], best['tvec'], K, None)
    for q in uv.reshape(-1, 2):
        ok = 0 <= q[0] < W and 0 <= q[1] < H
        if ok:
            cv2.circle(vis, (int(q[0]), int(q[1])), 5, (0, 255, 0), 1)
    txt = (f"up=({up[0]:.2f},{up[1]:.2f},{up[2]:.2f}) floor_pts={nfloor}  "
           f"n={len(X3)} err={best['err']:.2f}px RRE={best['rre']:.1f}deg "
           f"RTE={best['rte']:.2f}m  plane_res={plane_res*100:.1f}cm")
    cv2.putText(vis, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
    cv2.putText(vis, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    Image.fromarray(vis).save(
        'idea-stage/pilots/primitives_filtered/mit76_d0c_cans_v3.png')

    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(cloud[::4, 0], cloud[::4, 1], cloud[::4, 2], s=1, c='lightgray')
    for i, P3 in enumerate(rims):
        ax.scatter(P3[:, 0], P3[:, 1], P3[:, 2], s=30,
                   c='red' if i == 0 else 'lime')
    ax.set_title('mit_76 v3: floor-normal rims (joint PnP)')
    ax.set_box_aspect((1, 1, 1))
    plt.tight_layout()
    plt.savefig('idea-stage/pilots/primitives_filtered/mit76_d0c_cans_v3_cloud.png',
                dpi=150)
    plt.close(fig)
    out = dict(up=up.tolist(), floor_pts=nfloor, radii=radii,
               best={k: v for k, v in best.items() if k not in ('rvec', 'tvec', 'p2')},
               plane_res_m=plane_res,
               mirrored=dict(err=err_m, rre=re_m, rte=te_m))
    json.dump(out, open('idea-stage/pilots/d0c_cans_v3.json', 'w'), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
