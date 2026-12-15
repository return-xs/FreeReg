"""7Scenes diagnostic: are there enough instance-level vertices visible in both
modalities to support sparse vertex registration?

GT pose is used only for diagnosis, never as a method input. For each pair:
  - voxel-downsample the cloud and cluster it geometrically (DBSCAN);
  - project each cluster into the image with GT pose;
  - count clusters with enough visible points;
  - take 8 axis-aligned 3D bbox corners per cluster, project them, and check
    whether Shi-Tomasi corners are detected within a small radius.

This tests the user's assumption: a few object vertices (e.g. two bins between
walls) may suffice, even when the object is partial.
"""
import argparse
import json
import os

import cv2
import numpy as np
import open3d as o3d
from PIL import Image


def load_pair(p, root):
    img = np.array(Image.open(f'{root}/data/{p["image_file"]}'))
    K = np.loadtxt(f'{root}/data/{p["scene_name"]}/camera-intrinsics.txt')
    cloud = np.load(f'{root}/data/{p["cloud_file"]}')
    T = np.array(p['cloud_to_image'], float)
    return img, K, cloud, T


def project(X, K):
    z = X[:, 2]
    u = K[0, 0] * X[:, 0] / np.maximum(z, 1e-6) + K[0, 2]
    v = K[1, 1] * X[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
    return u, v, z


def bbox_corners(pts):
    lo, hi = pts.min(0), pts.max(0)
    out = []
    for x in (lo[0], hi[0]):
        for y in (lo[1], hi[1]):
            for z in (lo[2], hi[2]):
                out.append([x, y, z])
    return np.array(out)


def run_pair(p, root, voxel=0.02, eps=0.06, min_pts=30, vis_pts=50,
             corner_radius=3.0):
    img, K, cloud, T = load_pair(p, root)
    H, W = img.shape[:2]
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(cloud)
    pc = pc.voxel_down_sample(voxel)
    pts = np.asarray(pc.points)
    labels = np.array(pc.cluster_dbscan(eps=eps, min_points=min_pts,
                                        print_progress=False))
    # image corners
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    corners = cv2.goodFeaturesToTrack(gray, maxCorners=800, qualityLevel=0.01,
                                      minDistance=4, blockSize=5)
    corners = corners[:, 0, :] if corners is not None else np.zeros((0, 2))
    ctree = None
    if len(corners):
        from scipy.spatial import cKDTree
        ctree = cKDTree(corners)

    rows = []
    for k in range(labels.max() + 1):
        m = labels == k
        if m.sum() < min_pts:
            continue
        cp = pts[m]
        Xc = cp @ T[:3, :3].T + T[:3, 3]
        u, v, z = project(Xc, K)
        vis = (z > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        if vis.sum() < vis_pts:
            continue
        corners3 = bbox_corners(cp)
        Xb = corners3 @ T[:3, :3].T + T[:3, 3]
        ub, vb, zb = project(Xb, K)
        inb = (zb > 0) & (ub >= 0) & (ub < W) & (vb >= 0) & (vb < H)
        det = 0
        if ctree is not None and inb.any():
            d, _ = ctree.query(np.stack([ub[inb], vb[inb]], 1), k=1)
            det = int((d <= corner_radius).sum())
        rows.append(dict(cluster=int(k), npts=int(m.sum()), visible=int(vis.sum()),
                         bbox_corners_in=int(inb.sum()), corners_detected=det,
                         bbox_extent=cp.max(0) - cp.min(0)))
    rows.sort(key=lambda r: -r['visible'])
    n_inst = len(rows)
    n_inst4 = sum(1 for r in rows if r['corners_detected'] >= 4)
    total_vertices = sum(r['corners_detected'] for r in rows)
    return dict(pair=p.get('pair_id', ''), scene=p['scene_name'],
                positive=bool(p.get('positive', True)),
                n_clusters=n_inst, n_clusters_ge4=n_inst4,
                total_detected_vertices=total_vertices,
                top=[{k: (v.tolist() if hasattr(v, 'tolist') else v)
                      for k, v in r.items()} for r in rows[:8]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--root', default='/home/data/return/paper_exam/datasets/7Scenes')
    ap.add_argument('--max', type=int, default=0)
    args = ap.parse_args()
    pos = json.load(open('idea-stage/pilots/7scenes_pos8.json'))
    neg = json.load(open('idea-stage/pilots/7scenes_neg7.json'))
    for p in pos:
        p['positive'] = True
    for p in neg:
        p['positive'] = False
    pairs = pos + neg
    if args.max:
        pairs = pairs[:args.max]
    out = []
    for p in pairs:
        try:
            r = run_pair(p, args.root)
            out.append(r)
            print(json.dumps(r, ensure_ascii=False), flush=True)
        except Exception as e:
            out.append({'pair': p.get('pair_id', ''), 'error': repr(e)})
            print('ERR', p.get('pair_id', ''), repr(e), flush=True)
    json.dump(out, open(args.out, 'w'), indent=2)


if __name__ == '__main__':
    main()
