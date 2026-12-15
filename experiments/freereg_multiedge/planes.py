"""Reference creases from the sensor depth: planes, then plane intersections.

Why not finite differences: the sensor depth is quantised in ~1 cm steps over
8x8 blocks, so a 13x13 window plane fit has a ~10 deg normal error and a
``angle > 30 deg`` crease test fires on 40 % of the image.  Fitting each plane
on its whole support and intersecting the two planes gives sub-pixel lines and
is insensitive to that noise.  The boundary of the label map gives the extent.
"""
import cv2
import numpy as np
from scipy import ndimage as ndi

from .common import backproject


def _rand_planes(pts, rng, n_hyp=64):
    S = pts[rng.integers(0, len(pts), (n_hyp, 3))]
    n = np.cross(S[:, 1] - S[:, 0], S[:, 2] - S[:, 0])
    L = np.linalg.norm(n, axis=1)
    good = L > 1e-9
    n[good] /= L[good, None]
    d = np.einsum('ij,ij->i', n, S[:, 0])
    return n, d, good


def segment_planes(D, K, thr=0.02, max_planes=14, min_inl=1500, iters=40,
                   sub=6, seed=0):
    """Greedy multi-plane RANSAC over the depth point map.

    Returns label map (H,W) int with -1 = unassigned, and a list of planes
    (n in camera frame, d, number of assigned pixels).
    """
    rng = np.random.default_rng(seed)
    H, W = D.shape
    X = backproject(D, K)
    valid = D > 0
    ys, xs = np.nonzero(valid)
    idx = rng.choice(len(ys), size=min(len(ys), 40000), replace=False)
    Q = X[ys[idx], xs[idx]].astype(np.float64)
    remain = np.ones(len(Q), bool)
    planes = []
    for _ in range(max_planes):
        if remain.sum() < min_inl:
            break
        R = Q[remain]
        best = (-1, None, None)
        for _ in range(iters):
            n, d, good = _rand_planes(R, rng)
            dist = np.abs(R @ n.T - d[None, :])
            score = (dist < thr).sum(0) * good
            k = int(score.argmax())
            if score[k] > best[0]:
                best = (int(score[k]), n[k].copy(), float(d[k]))
        k, n, d = best
        if k < min_inl:
            break
        # refit on the inliers
        I = R[np.abs(R @ n - d) < thr]
        c = I.mean(0)
        _, _, vt = np.linalg.svd(I - c, full_matrices=False)
        n = vt[2] / np.linalg.norm(vt[2])
        d = float(n @ c)
        rem_all = np.abs(R @ n - d) < thr
        if n @ c < 0:            # orient towards the camera (plane passes c)
            n, d = -n, -d
        planes.append(dict(n=n, d=d))
        # remove from the pool the remaining points that belong to this plane
        sel = np.nonzero(remain)[0]
        remain[sel[rem_all]] = False
    # ---- assign every pixel to the nearest plane (metric + angular gate) ----
    lab = np.full((H, W), -1, np.int32)
    if planes:
        Nn = np.stack([p['n'] for p in planes])
        Dd = np.array([p['d'] for p in planes])
        dist = np.abs(X @ Nn.T - Dd[None, None, :])       # (H,W,P)
        k = dist.argmin(-1)
        dmin = np.take_along_axis(dist, k[..., None], -1)[..., 0]
        lab_map = np.where((dmin < 0.035) & valid, k, -1).astype(np.int32)
        lab = lab_map
    sizes = np.array([int((lab == i).sum()) for i in range(len(planes))])
    out = []
    for i, p in enumerate(planes):
        if sizes[i] >= 400:
            out.append(dict(n=p['n'], d=p['d'], npx=int(sizes[i])))
    return lab, out


def _adjacent_pairs(lab):
    pairs = {}
    H, W = lab.shape
    for a, b in ((lab[:, :-1], lab[:, 1:]), (lab[:-1, :], lab[1:, :])):
        sel = (a >= 0) & (b >= 0) & (a != b)
        if not sel.any():
            continue
        va = a[sel].ravel()
        vb = b[sel].ravel()
        for x, y in zip(va, vb):
            key = (int(min(x, y)), int(max(x, y)))
            pairs[key] = pairs.get(key, 0) + 1
    return pairs


def _line_pixels(n1, d1, n2, d2):
    """A point and direction of the intersection line (camera frame)."""
    dirv = np.cross(n1, n2)
    L = np.linalg.norm(dirv)
    if L < 1e-6:
        return None, None
    dirv = dirv / L
    # solve [n1;n2;dirv] p = [d1;d2;0]
    A = np.stack([n1, n2, dirv])
    rhs = np.array([d1, d2, 0.0])
    if abs(np.linalg.det(A)) < 1e-9:
        return None, None
    p0 = np.linalg.solve(A, rhs)
    return p0, dirv


def reference_creases(P, planes=None, lab=None, min_comp_px=18, min_ang=20.0,
                      nfloor=None):
    """GT crease segments = intersection lines of adjacent fitted planes.

    The pair boundary is split into connected components first: one pair of
    planes can be adjacent in two disjoint places (e.g. the floor touches a bin
    on its left *and* right side), and one line through both would cut across
    the bin.
    """
    D, K = P['depth'], P['K']
    H, W = D.shape
    if lab is None:
        lab, planes = segment_planes(D, K)
    X = backproject(D, K)
    out = []
    for (a, b), npair in _adjacent_pairs(lab).items():
        if npair < min_comp_px or a >= len(planes) or b >= len(planes):
            continue
        p1, p2 = planes[a], planes[b]
        ang = np.degrees(np.arccos(np.clip(abs(p1['n'] @ p2['n']), -1, 1)))
        if ang < min_ang:
            continue
        p0, dirv = _line_pixels(p1['n'], p1['d'], p2['n'], p2['d'])
        if p0 is None:
            continue
        m = ((lab[:, :-1] == a) & (lab[:, 1:] == b)) | ((lab[:, :-1] == b) & (lab[:, 1:] == a))
        mb = np.zeros((H, W), bool)
        mb[:, :-1] |= m
        mb[:, 1:] |= m
        m = ((lab[:-1, :] == a) & (lab[1:, :] == b)) | ((lab[:-1, :] == b) & (lab[1:, :] == a))
        mb[:-1, :] |= m
        mb[1:, :] |= m
        cl, nc = ndi.label(mb, structure=np.ones((3, 3)))
        for c in range(1, nc + 1):
            ys, xs = np.nonzero(cl == c)
            if len(ys) < min_comp_px:
                continue
            Xb = X[ys, xs]
            t = (Xb - p0) @ dirv
            perp = np.linalg.norm((Xb - p0) - np.outer(t, dirv), axis=1)
            inl = perp < 0.035
            if inl.sum() < min_comp_px // 2:
                continue
            t0, t1 = np.percentile(t[inl], [2, 98])
            if t1 - t0 < 0.04:
                continue
            ts = np.arange(t0, t1, 0.015)
            Xs = p0[None, :] + ts[:, None] * dirv[None, :]
            Y = Xs @ P['T'][:3, :3].T + P['T'][:3, 3]
            z = Y[:, 2]
            ok = z > 0.1
            if ok.sum() < 3:
                continue
            u = K[0, 0] * Y[:, 0] / z + K[0, 2]
            v = K[1, 1] * Y[:, 1] / z + K[1, 2]
            okp = ok & (u >= 0) & (u < W) & (v >= 0) & (v < H)
            if okp.sum() < 3:
                continue
            typ = 'crease'
            if nfloor is not None:
                if (abs(p1['n'] @ nfloor) > np.cos(np.radians(22)) or
                        abs(p2['n'] @ nfloor) > np.cos(np.radians(22))):
                    typ = 'contact'
            out.append(dict(type=typ, pair=(a, b), ang=float(ang),
                            X=Xs[okp], uv=np.stack([u[okp], v[okp]], 1),
                            t=ts[okp], npts=int(okp.sum())))
    return out, lab, planes
