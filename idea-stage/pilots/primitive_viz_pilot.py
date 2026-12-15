"""Visualize plane / plane-intersection / object-cluster primitives on the
user's 7 hard pairs, with support filtering.

For each pair:
  - load image, cloud, intrinsics, GT cloud-to-image;
  - RANSAC large planes; keep plane inliers;
  - plane-pair lines and plane-triple points, kept only when they have point
    support (so the white skeleton is not a cloud of spurious lines);
  - non-plane DBSCAN clusters + bbox corners as object candidates;
  - project everything into the image with GT (diagnostic only);
  - save an image overlay and a 3D cloud plot.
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

ROOT = '/home/data/return/paper_exam/datasets'


def load_pair(ds, scene, image, cloud):
    base = f'{ROOT}/{ds}/data/{scene}'
    img = np.array(Image.open(f'{base}/{image}'))
    K = np.loadtxt(f'{base}/camera-intrinsics.txt')
    pc = np.load(f'{base}/{cloud}')
    meta = json.load(open('idea-stage/pilots/hard7_meta.json'))
    T = np.array(meta[f'{ds}|{scene}|{image}|{cloud}'], float)
    return img, K, pc, T


def segment_planes(pts, max_planes=10, dist=0.02, min_pts=200):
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
        planes.append(dict(n=n, d=float(d), inliers=np.asarray(inl),
                           npts=len(inl)))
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='idea-stage/pilots/primitives')
    ap.add_argument('--max-pairs', type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    pairs = json.load(open('idea-stage/pilots/hard7_pairs.json'))
    if args.max_pairs:
        pairs = pairs[:args.max_pairs]
    rows = []
    for p in pairs:
        ds, sc, im, cl = p['ds'], p['scene'], p['image'], p['cloud']
        img, K, cloud, T = load_pair(ds, sc, im, cl)
        H, W = img.shape[:2]
        pc = o3d.geometry.PointCloud()
        pc.points = o3d.utility.Vector3dVector(cloud)
        pc = pc.voxel_down_sample(0.015)
        pts = np.asarray(pc.points)
        tree = cKDTree(pts)
        planes, rest = segment_planes(pts, max_planes=10, dist=0.02, min_pts=200)
        # keep large planes only
        planes = [pl for pl in planes if pl['npts'] >= max(200, 0.02 * len(pts))]
        lo, hi = pts.min(0) - 0.2, pts.max(0) + 0.2
        # supported plane-pair lines
        lines = []
        for i in range(len(planes)):
            for j in range(i + 1, len(planes)):
                r = plane_pair_line(planes[i], planes[j])
                if r is None:
                    continue
                x0, L = r
                # sample the line inside the bbox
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
                samp = np.stack([x0 + t * L for t in np.linspace(t0, t1, 50)])
                d, _ = tree.query(samp, k=1)
                if np.median(d) < 0.06 and np.mean(d < 0.10) > 0.6:
                    lines.append((x0 + t0 * L, x0 + t1 * L, i, j))
        # supported plane-triple points
        points = []
        for i in range(len(planes)):
            for j in range(i + 1, len(planes)):
                for k in range(j + 1, len(planes)):
                    q = plane_triple_point(planes[i], planes[j], planes[k])
                    if q is None:
                        continue
                    if not (np.all(q >= lo) and np.all(q <= hi)):
                        continue
                    d, _ = tree.query(q[None], k=1)
                    if d[0] < 0.10:
                        points.append((q, i, j, k))
        # object clusters on non-plane points
        clusters = []
        if len(rest) >= 50:
            rp = o3d.geometry.PointCloud()
            rp.points = o3d.utility.Vector3dVector(rest)
            lab = np.array(rp.cluster_dbscan(eps=0.06, min_points=20,
                                             print_progress=False))
            for c in range(lab.max() + 1):
                m = lab == c
                if m.sum() < 80:
                    continue
                P = rest[m]
                lo_c, hi_c = P.min(0), P.max(0)
                corners = np.array([[x, y, z] for x in (lo_c[0], hi_c[0])
                                    for y in (lo_c[1], hi_c[1])
                                    for z in (lo_c[2], hi_c[2])])
                clusters.append(dict(points=P, corners=corners,
                                     extent=hi_c - lo_c, npts=int(m.sum())))
        # image overlay
        vis = img.copy()
        colors = [(255, 0, 0), (0, 160, 0), (0, 0, 255), (255, 140, 0),
                  (160, 0, 160), (0, 160, 160), (120, 60, 0), (60, 60, 60),
                  (255, 0, 255), (0, 100, 255)]
        for i, pl in enumerate(planes):
            P = pts[pl['inliers']]
            u, v, z = project(P, K, T)
            ok = (z > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
            for uu, vv in zip(u[ok][::3], v[ok][::3]):
                cv2.circle(vis, (int(uu), int(vv)), 1, colors[i % len(colors)], -1)
        for a, b, i, j in lines:
            q = np.stack([a, b])
            u, v, z = project(q, K, T)
            if (z > 0).all():
                cv2.line(vis, (int(u[0]), int(v[0])), (int(u[1]), int(v[1])),
                         (255, 255, 255), 2)
        for q, i, j, k in points:
            u, v, z = project(q[None], K, T)
            if z[0] > 0 and 0 <= u[0] < W and 0 <= v[0] < H:
                cv2.circle(vis, (int(u[0]), int(v[0])), 6, (0, 255, 255), 2)
        for ci, c in enumerate(clusters):
            u, v, z = project(c['points'], K, T)
            ok = (z > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
            col = colors[(ci + 3) % len(colors)]
            for uu, vv in zip(u[ok][::2], v[ok][::2]):
                cv2.circle(vis, (int(uu), int(vv)), 1, col, -1)
            u, v, z = project(c['corners'], K, T)
            for uu, vv, zz in zip(u, v, z):
                if zz > 0 and 0 <= uu < W and 0 <= vv < H:
                    cv2.circle(vis, (int(uu), int(vv)), 4, (255, 0, 255), 1)
        out_img = f'{args.out}/{ds}_{sc}_{im.replace(".png","")}_primitives.png'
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
            ax.scatter(Q[:, 0], Q[:, 1], Q[:, 2], s=40, c='yellow',
                       edgecolors='k')
        for c in clusters:
            P = c['points']
            ax.scatter(P[::3, 0], P[::3, 1], P[::3, 2], s=2, c='green')
            Q = c['corners']
            ax.scatter(Q[:, 0], Q[:, 1], Q[:, 2], s=20, c='magenta',
                       marker='x')
        ax.set_title(f'{ds}/{sc}: {len(planes)} large planes, {len(lines)} '
                     f'supported lines, {len(points)} points, '
                     f'{len(clusters)} clusters')
        ax.set_box_aspect((1, 1, 1))
        out_3d = f'{args.out}/{ds}_{sc}_{im.replace(".png","")}_cloud.png'
        plt.tight_layout()
        plt.savefig(out_3d, dpi=160)
        plt.close(fig)
        row = dict(ds=ds, scene=sc, image=im, cloud=cl,
                   npts=len(cloud), nplanes=len(planes),
                   nlines=len(lines), npoints=len(points),
                   nclusters=len(clusters),
                   image_out=out_img, cloud_out=out_3d)
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    json.dump(rows, open(f'{args.out}/summary.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
