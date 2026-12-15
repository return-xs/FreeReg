"""How many instance vertices are needed, and how accurate must their 2D
detections be, to recover pose on 7Scenes?

Oracle association: 3D bbox corners of geometric clusters are projected with GT
pose; Gaussian pixel noise and random subsets simulate detection/association
errors. This is a sensitivity diagnostic, not a method.
"""
import json
import sys

import cv2
import numpy as np
import open3d as o3d
from PIL import Image


def load_pair(p, root='/home/data/return/paper_exam/datasets/7Scenes'):
    img = np.array(Image.open(f'{root}/data/{p["image_file"]}'))
    K = np.loadtxt(f'{root}/data/{p["scene_name"]}/camera-intrinsics.txt')
    cloud = np.load(f'{root}/data/{p["cloud_file"]}')
    T = np.array(p['cloud_to_image'], float)
    return img, K, cloud, T


def bbox_corners(pts):
    lo, hi = pts.min(0), pts.max(0)
    return np.array([[x, y, z] for x in (lo[0], hi[0])
                     for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])


def collect_vertices(p, root='/home/data/return/paper_exam/datasets/7Scenes', voxel=0.02, eps=0.06, min_pts=30, vis_pts=50):
    img, K, cloud, T = load_pair(p, root)
    H, W = img.shape[:2]
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(cloud)
    pc = pc.voxel_down_sample(voxel)
    pts = np.asarray(pc.points)
    labels = np.array(pc.cluster_dbscan(eps=eps, min_points=min_pts,
                                        print_progress=False))
    verts3, verts2 = [], []
    for k in range(labels.max() + 1):
        m = labels == k
        if m.sum() < min_pts:
            continue
        cp = pts[m]
        Xc = cp @ T[:3, :3].T + T[:3, 3]
        z = Xc[:, 2]
        u = K[0, 0] * Xc[:, 0] / np.maximum(z, 1e-6) + K[0, 2]
        v = K[1, 1] * Xc[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
        vis = (z > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        if vis.sum() < vis_pts:
            continue
        c3 = bbox_corners(cp)
        Xb = c3 @ T[:3, :3].T + T[:3, 3]
        zb = Xb[:, 2]
        ub = K[0, 0] * Xb[:, 0] / np.maximum(zb, 1e-6) + K[0, 2]
        vb = K[1, 1] * Xb[:, 1] / np.maximum(zb, 1e-6) + K[1, 2]
        inb = (zb > 0) & (ub >= 0) & (ub < W) & (vb >= 0) & (vb < H)
        for q in range(8):
            if inb[q]:
                verts3.append(c3[q])
                verts2.append([ub[q], vb[q]])
    return np.array(verts3), np.array(verts2), K, T


def pnp_error(X3, uv, K, T_gt):
    ok, rvec, tvec, inl = cv2.solvePnPRansac(
        X3.astype(np.float64), uv.astype(np.float64), K, None,
        flags=cv2.SOLVEPNP_EPNP, reprojectionError=4.0, iterationsCount=200,
        confidence=0.99)
    if not ok or rvec is None:
        return None
    R, _ = cv2.Rodrigues(rvec)
    t = tvec.ravel()
    Rg, tg = T_gt[:3, :3], T_gt[:3, 3]
    # PnP returns camera-from-cloud? cv2 with object points in cloud frame and
    # image points gives R,t mapping cloud -> camera, i.e. T_gt.
    re = np.rad2deg(np.arccos(np.clip((np.trace(R.T @ Rg) - 1) / 2, -1, 1)))
    te = np.linalg.norm(t - tg)
    return float(re), float(te)


def main():
    pos = json.load(open('idea-stage/pilots/7scenes_pos8.json'))
    rng = np.random.default_rng(0)
    out = []
    for p in pos[:4]:
        X3, uv, K, T = collect_vertices(p)
        if len(X3) < 4:
            print('skip', p['scene_name'], 'verts', len(X3))
            continue
        for n in (4, 6, 8, 12):
            for noise in (0.0, 1.0, 3.0, 5.0):
                errs = []
                for _ in range(100):
                    idx = rng.choice(len(X3), size=min(n, len(X3)), replace=False)
                    uv_n = uv[idx] + rng.normal(scale=noise, size=(len(idx), 2))
                    e = pnp_error(X3[idx], uv_n, K, T)
                    if e is not None:
                        errs.append(e)
                if not errs:
                    continue
                arr = np.array(errs)
                out.append(dict(scene=p['scene_name'], n=n, noise=noise,
                                n_trials=len(errs),
                                rre_med=float(np.median(arr[:, 0])),
                                rte_med=float(np.median(arr[:, 1])),
                                ok_rate=float(np.mean((arr[:, 0] < 20) & (arr[:, 1] < 0.5)))))
                print(out[-1], flush=True)
    json.dump(out, open('idea-stage/pilots/vertex_pnp_7scenes.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
