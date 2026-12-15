"""Recover the camera of the hand-annotated cloud canvas.

The canvas is a dotted render of the same cloud at an unknown pose.  We take the
two bin-top quads from the image annotation, intersect their corner rays (under
the known RGB pose) with the bin-top planes fitted from the cloud, and solve PnP
from those 8 3D corners to the 8 annotated 2D corners of the cloud canvas.
Trying the cyclic/direction assignments and the two bin pairings gives the view.
"""
import itertools
import json
import sys

import cv2
import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')


def poly_mask(pts, H, W):
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
    return m.astype(bool)


def fit_plane(X):
    c = X.mean(0)
    _, _, vt = np.linalg.svd(X - c, full_matrices=False)
    n = vt[-1] / np.linalg.norm(vt[-1])
    return n, -n @ c


def ray_plane(u, v, K, R, t, n, d):
    """world point where the pixel ray meets the world plane n^T X + d = 0."""
    C = -R.T @ t
    dc = np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0])
    dw = R.T @ dc
    lam = -(n @ C + d) / (n @ dw)
    return C + lam * dw


def corners_3d(cloud, K, T, quad_uv, H, W):
    R, t = T[:3, :3], T[:3, 3]
    Y = cloud @ R.T + t
    z = Y[:, 2]
    u = K[0, 0] * Y[:, 0] / np.maximum(z, 1e-6) + K[0, 2]
    v = K[1, 1] * Y[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
    ok = (z > 0.1)
    m = poly_mask(quad_uv, H, W)
    ui = np.clip(np.round(u).astype(int), 0, W - 1)
    vi = np.clip(np.round(v).astype(int), 0, H - 1)
    sel = ok & m[vi, ui]
    X = cloud[sel]
    if len(X) < 50:
        return None, None, 0
    n, d = fit_plane(X)
    out = [ray_plane(uu, vv, K, R, t, n, d) for uu, vv in quad_uv]
    return np.array(out), (n, d), len(X)


def main():
    ann = json.load(open('idea-stage/pilots/mit76_annotation.json'))
    P2 = np.array([[p['x'], p['y']] for p in ann['cloud']['points']], float)
    d = np.load('idea-stage/pilots/e5v4/0.npz', allow_pickle=True)
    cloud, K, T = d['cloud'], d['K'], d['T']
    H = W = None
    H, W = d['image'].shape[:2]
    ip = {i: (p['x'], p['y']) for i, p in enumerate(ann['image']['points'])}
    quads_img = {'left': [0, 1, 2, 3], 'right': [10, 11, 12, 13]}
    quads_cloud = {'A': [0, 1, 2, 3], 'B': [7, 8, 9, 10]}
    X3 = {}
    for name, ids in quads_img.items():
        uv = np.array([ip[i] for i in ids], float)
        c3, plane, npts = corners_3d(cloud, K, T, uv, H, W)
        X3[name] = c3
        print(name, 'plane points', npts, 'corners', None if c3 is None else np.round(c3, 2).tolist())
    if any(v is None for v in X3.values()):
        print('plane fit failed')
        return
    best = None
    for pair in (('left', 'right'), ('right', 'left')):
        for sh1 in range(4):
            for dir1 in (1, -1):
                for sh2 in range(4):
                    for dir2 in (1, -1):
                        A = X3[pair[0]]; B = X3[pair[1]]
                        ordA = [A[(sh1 + dir1 * k) % 4] for k in range(4)]
                        ordB = [B[(sh2 + dir2 * k) % 4] for k in range(4)]
                        obj = np.array(ordA + ordB, float)
                        img = np.array([P2[i] for i in quads_cloud['A']] +
                                       [P2[i] for i in quads_cloud['B']], float)
                        ok, rvec, tvec = cv2.solvePnP(obj, img, np.array(
                            [[600., 0, 320], [0, 600., 240], [0, 0, 1]]), None,
                            flags=cv2.SOLVEPNP_EPNP)
                        if not ok:
                            continue
                        proj, _ = cv2.projectPoints(obj, rvec, tvec, np.array(
                            [[600., 0, 320], [0, 600., 240], [0, 0, 1]]), None)
                        err = float(np.mean(np.linalg.norm(proj[:, 0] - img, axis=1)))
                        if best is None or err < best[0]:
                            best = (err, pair, sh1, dir1, sh2, dir2, rvec, tvec)
    err, pair, sh1, dir1, sh2, dir2, rvec, tvec = best
    print('best reprojection error', round(err, 2), 'pair', pair,
          'assign', sh1, dir1, sh2, dir2)
    R, _ = cv2.Rodrigues(rvec)
    Kf = np.array([[600., 0, 320], [0, 600., 240], [0, 0, 1]])
    Tc = np.eye(4); Tc[:3, :3] = R; Tc[:3, 3] = tvec.ravel()
    np.save('experiments/freereg_sparse_match/e13_canvas_cam.npy', Tc)
    json.dump(dict(err=err, K=Kf.tolist(), T=Tc.tolist(),
                   pair=list(pair), assign=[sh1, dir1, sh2, dir2]),
              open('experiments/freereg_sparse_match/e13_canvas_cam.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
