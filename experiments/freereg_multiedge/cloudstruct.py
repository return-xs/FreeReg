"""Cloud-side analog of the 25-px plane-boundary operator.

The image operator fits a plane on each side of a pixel at a fixed *scale*
(25 px ~ 9 cm at 2 m) and takes the dihedral angle.  Here the same idea is
applied in 3D:

  for every (voxel-downsampled) point p
      neighbours within radius r          (r = the 3D scale, default 10 cm)
      tangent basis from the local PCA
      4 directions in the tangent plane
      split neighbours into the two sides by (q-p).d, fit a plane to each side
      score = max over directions of the dihedral angle (both sides planar)

This is dense (a score per point), unlike the plane-intersection channel which
only exists along supported lines, and it is scale-matched to the image
operator instead of using a 1-px normal difference.
"""
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, '.')

from experiments.freereg_multiedge.channels import _ransac_planes  # noqa: E402


def voxel_downsample(P, v):
    if len(P) == 0:
        return P
    key = np.floor(P / v).astype(np.int64)
    _, idx = np.unique(key, axis=0, return_index=True)
    return P[idx]


def _fit(P):
    if len(P) < 8:
        return None
    c = P.mean(0)
    _, s, vt = np.linalg.svd(P - c, full_matrices=False)
    n = vt[2]
    rms = float(np.sqrt(np.mean(((P - c) @ n) ** 2)))
    return n / np.linalg.norm(n), rms


def local_plane_boundary(cloud, voxel=0.025, r=0.10, min_nb=25, min_side=8):
    """Dense per-point score = max dihedral of a two-sided local plane fit."""
    Q = voxel_downsample(cloud, voxel)
    tree = cKDTree(Q)
    nb = tree.query_ball_point(Q, r)
    score = np.zeros(len(Q), np.float32)
    ang_all = np.zeros(len(Q), np.float32)
    for i, js in enumerate(nb):
        if len(js) < min_nb:
            continue
        V = Q[js] - Q[i]
        # local PCA -> tangent basis
        c = V.mean(0)
        _, _, vt = np.linalg.svd(V - c, full_matrices=False)
        e1, e2 = vt[0], vt[1]
        best = 0.0
        for a in (0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4):
            d = np.cos(a) * e1 + np.sin(a) * e2
            s = V @ d
            A = V[s > 0.02]
            B = V[s < -0.02]
            if len(A) < min_side or len(B) < min_side:
                continue
            fa, fb = _fit(A), _fit(B)
            if fa is None or fb is None:
                continue
            if fa[1] > 0.015 or fb[1] > 0.015:
                continue
            ang = np.degrees(np.arccos(np.clip(abs(fa[0] @ fb[0]), -1, 1)))
            best = max(best, ang)
        score[i] = best
        ang_all[i] = best
    return Q, score


def project_scores(cloud, Q, score):
    """Nearest downsampled point's score for every original point."""
    tree = cKDTree(Q)
    _, idx = tree.query(cloud, k=1)
    return score[idx]


def global_planes(cloud, max_planes=10, thr=0.02, min_inl=350, iters=600, seed=0):
    """RANSAC planes + per-point labels (the 'plane label' part)."""
    planes = _ransac_planes(cloud, max_planes=max_planes, thr=thr,
                            min_inl=min_inl, iters=iters, seed=seed)
    lab = np.full(len(cloud), -1, np.int32)
    if not planes:
        return lab, planes
    N = np.stack([p['n'] for p in planes])
    D = np.array([p['d'] for p in planes])
    dist = np.abs(cloud @ N.T - D[None, :])
    k = dist.argmin(1)
    dmin = dist[np.arange(len(cloud)), k]
    lab[dmin < 0.03] = k[dmin < 0.03]
    return lab, planes


def boundary_points(cloud, lab, planes, near=0.04):
    """Points that sit on the intersection of two labelled planes."""
    out = []
    for i in range(len(planes)):
        for j in range(i + 1, len(planes)):
            n1, d1 = planes[i]['n'], planes[i]['d']
            n2, d2 = planes[j]['n'], planes[j]['d']
            if abs(n1 @ n2) > np.cos(np.radians(20)):
                continue
            d = np.cross(n1, n2)
            L = np.linalg.norm(d)
            if L < 1e-9:
                continue
            d /= L
            A = np.stack([n1, n2, d])
            if abs(np.linalg.det(A)) < 1e-9:
                continue
            p0 = np.linalg.solve(A, np.array([d1, d2, 0.0]))
            perp = np.linalg.norm((cloud - p0) - np.outer((cloud - p0) @ d, d), axis=1)
            supp = (perp < near) & (np.abs(cloud @ n1 - d1) < 0.04) & (np.abs(cloud @ n2 - d2) < 0.04)
            if supp.sum() >= 25:
                out.append(dict(i=i, j=j, p0=p0, d=d, idx=np.nonzero(supp)[0]))
    return out
