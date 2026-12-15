"""D0 on the 12 7Scenes pairs (6 retained + 6 excluded), with every-step
visualization and oracle statistics.

Steps per pair:
  - planes, supported plane-pair lines, plane-triple points;
  - non-plane DBSCAN clusters (3D instances);
  - SLIC image regions (proxy for SAM/DINO);
  - oracle 3D-instance -> image-region matching via GT projection;
  - candidate vertices: intersection points/lines, cluster bbox corners,
    image region contour corners;
  - oracle PnP with 8 projected candidates (upper bound only).

This is a diagnostic: GT pose is used only to project/match/evaluate.
"""
import argparse
import json
import os

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
from PIL import Image
from scipy.spatial import cKDTree
from skimage.segmentation import slic, mark_boundaries

ROOT = '/home/data/return/paper_exam/datasets/7Scenes'


def load_pair(p):
    base = f'{ROOT}/data/{p["scene"]}'
    img = np.array(Image.open(f'{ROOT}/data/{p["image_file"]}'))
    K = np.loadtxt(f'{base}/camera-intrinsics.txt')
    cloud = np.load(f'{ROOT}/data/{p["cloud_file"]}')
    T = np.array(p['T'], float)
    return img, K, cloud, T


def segment_planes(pts, max_planes=10, dist=0.02, min_pts=150):
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(pts)
    work = pc
    planes = []
    for _ in range(max_planes):
        if len(work.points) < min_pts:
            break
        model, inl = work.segment_plane(dist, 3, 500)
        if len(inl) < min_pts:
            break
        a, b, c, d = model
        n = np.array([a, b, c], float)
        nn = np.linalg.norm(n)
        if nn < 1e-8:
            break
        n /= nn
        d /= nn
        planes.append(dict(n=n, d=float(d), inliers=np.asarray(inl), npts=len(inl)))
        work = work.select_by_index(inl, invert=True)
    return planes, np.asarray(work.points)


def plane_pair_line(pi, pj):
    L = np.cross(pi['n'], pj['n'])
    ln = np.linalg.norm(L)
    if ln < 1e-6:
        return None
    L /= ln
    A = np.stack([pi['n'], pj['n']])
    b = -np.array([pi['d'], pj['d']])
    x0, *_ = np.linalg.lstsq(A, b, rcond=None)
    return x0, L


def plane_triple_point(pi, pj, pk):
    N = np.stack([pi['n'], pj['n'], pk['n']])
    b = -np.array([pi['d'], pj['d'], pk['d']])
    if abs(np.linalg.det(N)) < 1e-8:
        return None
    return np.linalg.solve(N, b)


def project(X, K, T):
    Y = X @ T[:3, :3].T + T[:3, 3]
    z = Y[:, 2]
    u = K[0, 0] * Y[:, 0] / np.maximum(z, 1e-6) + K[0, 2]
    v = K[1, 1] * Y[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
    return u, v, z


def pnp_oracle(P3, K, T, img, n=8, noise=3.0, trials=100, seed=0):
    if len(P3) < n:
        return dict(attempts=trials, valid=0, success=0, rate=0.0)
    u, v, z = project(P3, K, T)
    ok = (z > 0) & (u >= 0) & (u < img.shape[1]) & (v >= 0) & (v < img.shape[0])
    X3, uv = P3[ok], np.stack([u[ok], v[ok]], 1)
    if len(X3) < n:
        return dict(attempts=trials, valid=0, success=0, rate=0.0, n_visible=int(len(X3)))
    rng = np.random.default_rng(seed)
    succ = 0; valid = 0
    for _ in range(trials):
        idx = rng.choice(len(X3), size=n, replace=False)
        uvn = uv[idx] + rng.normal(scale=noise, size=(n, 2))
        okp, rvec, tvec, inl = cv2.solvePnPRansac(
            X3[idx], uvn, K, None, flags=cv2.SOLVEPNP_EPNP,
            reprojectionError=4.0, iterationsCount=200, confidence=0.99)
        if not okp or rvec is None:
            continue
        valid += 1
        R, _ = cv2.Rodrigues(rvec)
        re = np.rad2deg(np.arccos(np.clip((np.trace(R.T @ T[:3, :3]) - 1) / 2, -1, 1)))
        te = np.linalg.norm(tvec.ravel() - T[:3, 3])
        if re < 20 and te < 0.5:
            succ += 1
    return dict(attempts=trials, valid=valid, success=succ, rate=succ / trials,
                n_visible=int(len(X3)))


def run_pair(p, outdir):
    img, K, cloud, T = load_pair(p)
    H, W = img.shape[:2]
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(cloud)
    pc = pc.voxel_down_sample(0.015)
    pts = np.asarray(pc.points)
    tree = cKDTree(pts)
    planes, rest = segment_planes(pts)
    planes = [pl for pl in planes if pl['npts'] >= max(150, 0.02 * len(pts))]
    lo, hi = pts.min(0) - 0.2, pts.max(0) + 0.2
    # supported intersection lines/points
    lines, points = [], []
    for i in range(len(planes)):
        for j in range(i + 1, len(planes)):
            r = plane_pair_line(planes[i], planes[j])
            if r is None:
                continue
            x0, L = r
            ts = []
            for ax in range(3):
                if abs(L[ax]) > 1e-6:
                    for b in (lo[ax], hi[ax]):
                        t = (b - x0[ax]) / L[ax]
                        q = x0 + t * L
                        if np.all(q >= lo - 1e-6) and np.all(q <= hi + 1e-6):
                            ts.append(t)
            if len(ts) < 2:
                continue
            t0, t1 = min(ts), max(ts)
            if t1 - t0 < 0.10:
                continue
            samp = np.stack([x0 + t * L for t in np.linspace(t0, t1, 30)])
            d, _ = tree.query(samp, k=1)
            if np.median(d) < 0.06 and np.mean(d < 0.10) > 0.6:
                lines.append((x0 + t0 * L, x0 + t1 * L, i, j))
    for i in range(len(planes)):
        for j in range(i + 1, len(planes)):
            for k in range(j + 1, len(planes)):
                q = plane_triple_point(planes[i], planes[j], planes[k])
                if q is None or not (np.all(q >= lo) and np.all(q <= hi)):
                    continue
                d, _ = tree.query(q[None], k=1)
                if d[0] < 0.10:
                    points.append((q, i, j, k))
    # 3D clusters
    clusters = []
    if len(rest) >= 50:
        rp = o3d.geometry.PointCloud()
        rp.points = o3d.utility.Vector3dVector(rest)
        lab = np.array(rp.cluster_dbscan(eps=0.06, min_points=20, print_progress=False))
        for c in range(lab.max() + 1):
            m = lab == c
            if m.sum() < 60:
                continue
            P = rest[m]
            corners = np.array([[x, y, z] for x in (P[:, 0].min(), P[:, 0].max())
                                for y in (P[:, 1].min(), P[:, 1].max())
                                for z in (P[:, 2].min(), P[:, 2].max())])
            clusters.append(dict(points=P, corners=corners, npts=int(m.sum())))
    # SLIC image regions
    seg = slic(img, n_segments=150, compactness=10, sigma=1, start_label=0)
    nseg = int(seg.max() + 1)
    # oracle 3D cluster -> image region matching
    matches = []
    for ci, c in enumerate(clusters):
        u, v, z = project(c['points'], K, T)
        ok = (z > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        if ok.sum() < 20:
            continue
        ss = seg[v[ok].astype(int), u[ok].astype(int)]
        vals, cnts = np.unique(ss, return_counts=True)
        j = int(vals[np.argmax(cnts)])
        dom = float(cnts.max() / cnts.sum())
        ys, xs = np.nonzero(seg == j)
        if len(xs) == 0:
            continue
        matches.append(dict(ci=ci, seg=j, frac=dom,
                            seg_centroid=[float(xs.mean()), float(ys.mean())],
                            cluster_centroid=[float(u[ok].mean()), float(v[ok].mean())]))
    # candidate vertices for PnP
    P3 = [q for q, *_ in points]
    for c in clusters:
        P3.extend(c['corners'])
    P3 = np.array(P3) if P3 else np.zeros((0, 3))
    stats = pnp_oracle(P3, K, T, img, n=8)
    # image visualization
    vis = (mark_boundaries(img, seg, color=(1, 1, 0)) * 255).astype(np.uint8)
    colors = [(255, 0, 0), (0, 160, 0), (0, 0, 255), (255, 140, 0),
              (160, 0, 160), (0, 160, 160), (120, 60, 0), (60, 60, 60),
              (255, 0, 255), (0, 100, 255)]
    for i, pl in enumerate(planes):
        P = pts[pl['inliers']]
        u, v, z = project(P, K, T)
        ok = (z > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        for uu, vv in zip(u[ok][::4], v[ok][::4]):
            cv2.circle(vis, (int(uu), int(vv)), 1, colors[i % len(colors)], -1)
    for a, b, i, j in lines:
        q = np.stack([a, b])
        u, v, z = project(q, K, T)
        if (z > 0).all():
            cv2.line(vis, (int(u[0]), int(v[0])), (int(u[1]), int(v[1])), (255, 255, 255), 2)
    for q, i, j, k in points:
        u, v, z = project(q[None], K, T)
        if z[0] > 0 and 0 <= u[0] < W and 0 <= v[0] < H:
            cv2.circle(vis, (int(u[0]), int(v[0])), 5, (0, 255, 255), 2)
    for ci, c in enumerate(clusters):
        u, v, z = project(c['points'], K, T)
        ok = (z > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        for uu, vv in zip(u[ok][::2], v[ok][::2]):
            cv2.circle(vis, (int(uu), int(vv)), 1, colors[(ci + 3) % len(colors)], -1)
        u, v, z = project(c['corners'], K, T)
        for uu, vv, zz in zip(u, v, z):
            if zz > 0 and 0 <= uu < W and 0 <= vv < H:
                cv2.circle(vis, (int(uu), int(vv)), 4, (255, 0, 255), 1)
    # match lines: green if dominant fraction >= .3, red otherwise
    for m in matches:
        col = (0, 255, 0) if m['frac'] >= 0.3 else (255, 0, 0)
        a = tuple(int(x) for x in m['cluster_centroid'])
        b = tuple(int(x) for x in m['seg_centroid'])
        cv2.line(vis, a, b, col, 2)
    tag = 'pos' if p['positive'] else 'neg'
    out_img = f'{outdir}/{p["scene"]}_{p["image_file"].split("/")[-1].replace(".png","")}_{tag}_d0.png'
    Image.fromarray(vis).save(out_img)
    # 3D plot
    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(pts[::3, 0], pts[::3, 1], pts[::3, 2], s=1, c='lightgray')
    for i, pl in enumerate(planes):
        P = pts[pl['inliers']]
        ax.scatter(P[::3, 0], P[::3, 1], P[::3, 2], s=2,
                   color=np.array(colors[i % len(colors)]) / 255.)
    for a, b, i, j in lines:
        ax.plot([a[0], b[0]], [a[1], b[1]], [a[2], b[2]], 'w-', lw=2)
    if points:
        Q = np.stack([q for q, *_ in points])
        ax.scatter(Q[:, 0], Q[:, 1], Q[:, 2], s=40, c='yellow', edgecolors='k')
    for c in clusters:
        P = c['points']
        ax.scatter(P[::3, 0], P[::3, 1], P[::3, 2], s=2, c='green')
        Q = c['corners']
        ax.scatter(Q[:, 0], Q[:, 1], Q[:, 2], s=20, c='magenta', marker='x')
    ax.set_title(f'{p["scene"]}/{p["image_file"]}: {len(planes)}P {len(lines)}L '
                 f'{len(points)}Pt {len(clusters)}C {len(matches)}M')
    ax.set_box_aspect((1, 1, 1))
    out_3d = f'{outdir}/{p["scene"]}_{p["image_file"].split("/")[-1].replace(".png","")}_{tag}_d0_cloud.png'
    plt.tight_layout(); plt.savefig(out_3d, dpi=150); plt.close(fig)
    return dict(scene=p['scene'], image=p['image_file'], cloud=p['cloud_file'],
                positive=bool(p['positive']), overlap=p['overlap'],
                nplanes=len(planes), nlines=len(lines), npoints=len(points),
                nclusters=len(clusters), nslic=nseg, nmatches=len(matches),
                pnp8=stats, image_out=out_img, cloud_out=out_3d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='idea-stage/pilots/d0_viz')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    d = json.load(open('idea-stage/pilots/d0_12pairs.json'))
    rows = []
    for p in d['pos'] + d['neg']:
        try:
            r = run_pair(p, args.out)
            rows.append(r); print(json.dumps(r, ensure_ascii=False), flush=True)
        except Exception as e:
            rows.append(dict(scene=p['scene'], image=p['image_file'], error=repr(e)))
            print('ERR', p['scene'], p['image_file'], repr(e), flush=True)
    json.dump(rows, open(f'{args.out}/d0_summary.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
