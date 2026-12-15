"""Shared assets for the P2 A/B/C/D pilot (no GT in the method).

Conventions
-----------
- Target 3D points Y are in the target camera frame.
- Source pixels u are in the source RGB image.
- PnP solves T_ts (target -> source), matching OpenCV's projectPoints.
- The A-arm cache stores T_st (source -> target), the same as `gt`; we invert
  when we need T_ts and invert back for evaluation.
- GT (`e['gt']`) is used only by pose_err / RR; never by the method.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.optimize import least_squares

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
import proto_planes as PP  # noqa: E402
from experiments.freereg_multiedge import structedge as SE  # noqa: E402
from experiments.freereg_creasepnp.p0_connected_creases import (  # noqa: E402
    adjacent_pairs, fit_line, segment_components)

ROOT = Path('.').resolve()
K_S = np.array([[1163.45, 0, 635.626], [0, 1164.79, 481.600], [0, 0, 1]], float)
K_T = np.array([[574.541, 0, 322.522], [0, 577.584, 238.559], [0, 0, 1]], float)


def load_assets(scene, src, tgt):
    base = ROOT / 'data/scannet' / scene
    rgb = np.array(Image.open(base / 'query' / f'{src}.color.png').convert('RGB'))
    zoe = np.load(base / 'eval/query' / f'{src}.depth.gen.npy').astype(np.float32)
    zoe[~np.isfinite(zoe) | (zoe <= 0)] = 0
    Dt = np.array(Image.open(base / 'query' / f'{tgt}.dense.depth.png')).astype(np.float32) / 1000.0
    Dt[Dt < 0.05] = 0
    Dt[Dt > 80] = 0
    return dict(scene=scene, src=src, tgt=tgt, rgb=rgb, zoe=zoe, Dt=Dt)


def pose_err(T_gt, T):
    """T_gt and T are both source -> target."""
    R = T_gt[:3, :3].T @ T[:3, :3]
    rre = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
    rte = float(np.linalg.norm(T_gt[:3, 3] - T[:3, 3]))
    return rre, rte


def inv(T):
    return np.linalg.inv(T)


def T_from_rv_t(rv, tv):
    R, _ = cv2.Rodrigues(np.asarray(rv, float).reshape(3, 1))
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(tv, float).reshape(3)
    return T


def rv_t_from_T(T):
    rv, _ = cv2.Rodrigues(T[:3, :3])
    return rv.reshape(3), T[:3, 3].copy()


# ---------------------------------------------------------------- PnP -------
def pnp_unified(uv, X, K=K_S, thresh=10.0, iters=5000, seed=0):
    """One EPnP-RANSAC + LM solve, no hierarchy / no weighting."""
    uv = np.asarray(uv, np.float64)
    X = np.asarray(X, np.float64)
    if len(uv) < 6:
        return None
    cv2.setRNGSeed(int(seed))
    ok, rv, tv, inl = cv2.solvePnPRansac(
        X, uv, K, None, iterationsCount=int(iters), reprojectionError=float(thresh),
        confidence=0.999, flags=cv2.SOLVEPNP_EPNP)
    if not ok or inl is None or len(inl) < 6:
        return None
    try:
        rv, tv = cv2.solvePnPRefineLM(X[inl.reshape(-1)], uv[inl.reshape(-1)], K, None, rv, tv)
    except cv2.error:
        pass
    return T_from_rv_t(rv, tv)          # T_ts


def reproj(uv, X, T_ts, K=K_S):
    rv, tv = rv_t_from_T(T_ts)
    pred, _ = cv2.projectPoints(np.asarray(X, float), rv, tv, K, None)
    return np.linalg.norm(pred.reshape(-1, 2) - np.asarray(uv, float), axis=1)


# ------------------------------------------------------- source 2D lines ----
def source_plane_labels(zoe, K=K_S):
    """Scale-invariant source plane labels (relative threshold in proto_planes)."""
    planes, fl = PP.segment_planes(zoe, K, iters=800, min_frac=0.006, max_planes=12)
    H, W = zoe.shape
    L = np.full((H, W), -1, np.int32)
    valid = (zoe > 0) & np.isfinite(zoe)
    pix = np.argwhere(valid)
    for j, p in enumerate(planes):
        sel = pix[p['inl']]
        L[sel[:, 0], sel[:, 1]] = j
    N = np.stack([p['n'] for p in planes]) if planes else np.zeros((0, 3))
    return L, N, planes


def perspective_normals(d, K, inpaint=True, smooth=0):
    """True perspective surface normals: X = D * K^-1 [u,v,1], n ~ dX/du x dX/dv.

    The old +(-D_u,-D_v,1) form ignored K and was not a 3D normal.  Sobel
    ksize=3 returns 8x the unit-spacing derivative, hence the /8.  A median
    blur (smooth=5) suppresses per-pixel depth speckle before differencing.
    """
    d = np.asarray(d, np.float32)
    valid = d > 0
    if inpaint and (~valid).any():
        z = cv2.inpaint(np.where(valid, d, 0).astype(np.float32),
                        (~valid).astype(np.uint8), 3, cv2.INPAINT_NS)
    else:
        z = d
    if smooth and smooth >= 3:
        z = cv2.medianBlur(z, int(smooth))
    zx = cv2.Sobel(z, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    zy = cv2.Sobel(z, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    H, W = z.shape
    v, u = np.meshgrid(np.arange(H, dtype=np.float32),
                       np.arange(W, dtype=np.float32), indexing='ij')
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    x = (u - cx) / fx * z
    y = (v - cy) / fy * z
    du = np.stack([z / fx + x / z * zx, y / z * zx, zx], -1)
    dv = np.stack([x / z * zy, z / fy + y / z * zy, zy], -1)
    n = np.cross(du, dv)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
    return n.astype(np.float32), valid


def source_edge_mask(zoe, K=K_S, min_angle=20.0):
    """1-px label-boundary mask + local orientation from the labels."""
    L, N, planes = source_plane_labels(zoe, K)
    mask = np.zeros(L.shape, np.uint8)
    for dy, dx in ((0, 1), (1, 0)):
        a = L[:L.shape[0] - dy, :L.shape[1] - dx]
        b = L[dy:, dx:]
        sel = (a >= 0) & (b >= 0) & (a != b)
        ys, xs = np.nonzero(sel)
        if planes:
            ia = a[ys, xs].astype(int); ib = b[ys, xs].astype(int)
            ang = np.degrees(np.arccos(np.clip(np.abs(np.sum(N[ia] * N[ib], 1)), -1, 1)))
            keep = ang >= min_angle
            ys, xs = ys[keep], xs[keep]
        mask[ys, xs] = 1
        mask[ys + dy, xs + dx] = 1
    return mask, L, N, planes


def local_lines(uv, mask, r=12, win=13, min_px=12):
    """For each source pixel, fit a 2D line to nearby edge pixels.

    Returns (lines[N,3] with a^2+b^2=1, ok[N], angle[N]).
    """
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return np.zeros((len(uv), 3)), np.zeros(len(uv), bool), np.zeros(len(uv)), np.full(len(uv), np.inf)
    from scipy.spatial import cKDTree
    tree = cKDTree(np.stack([xs, ys], 1))
    lines = np.zeros((len(uv), 3))
    ok = np.zeros(len(uv), bool)
    ang = np.zeros(len(uv))
    rms = np.full(len(uv), np.inf)
    for i, (u, v) in enumerate(np.asarray(uv, float)):
        idx = tree.query_ball_point([u, v], r)
        if len(idx) < min_px:
            continue
        P = np.stack([xs[idx], ys[idx]], 1).astype(float)
        P = P[(np.abs(P[:, 0] - u) <= win) & (np.abs(P[:, 1] - v) <= win)]
        if len(P) < min_px:
            continue
        c = P.mean(0)
        _, _, vt = np.linalg.svd(P - c, full_matrices=False)
        d = vt[0]
        n = np.array([-d[1], d[0]])
        lines[i] = [n[0], n[1], -n @ c]
        ok[i] = True
        ang[i] = np.degrees(np.arctan2(d[1], d[0])) % 180.0
        rms[i] = float(np.sqrt(np.mean(((P - c) @ vt[1]) ** 2)))
    return lines, ok, ang, rms


# ------------------------------------------------------- target creases ----
def target_creases_full(D, K=K_T, r_line=0.02, r_plane=0.03, min_side=20):
    """Connected-patch finite creases with 3D line + two-side holdout points."""
    C, comps, planes = segment_components(D, K)
    from experiments.freereg_multiedge.common import backproject
    X = backproject(D, K)
    pairs = adjacent_pairs(C)
    out = []
    for (ia, ib), pix in pairs.items():
        if len(pix) < 25:
            continue
        a, b = comps[ia], comps[ib]
        ang = np.degrees(np.arccos(np.clip(abs(a['n'] @ b['n']), -1, 1)))
        if ang < 20:
            continue
        pts = []
        for y0, x0, y1, x1 in pix:
            for y, x in ((y0, x0), (y1, x1)):
                if np.isfinite(X[y, x]).all():
                    pts.append(X[y, x])
        P = np.asarray(pts)
        if len(P) < 25:
            continue
        c0, d, t, resid = fit_line(P)
        t5, t95 = np.percentile(t, [5, 95])
        length = float(t95 - t5)
        if length < 0.20:
            continue
        # holdout points: component points not on the shared boundary
        def holdout(comp):
            ys, xs = np.nonzero(comp['mask'])
            Q = X[ys, xs]
            Q = Q[np.isfinite(Q).all(1)]
            tq = (Q - c0) @ d
            perp = np.linalg.norm((Q - c0) - np.outer(tq, d), axis=1)
            keep = (perp > r_line) | (tq < t5) | (tq > t95)
            Q = Q[keep]
            if len(Q) > 400:
                Q = Q[np.random.default_rng(0).choice(len(Q), 400, replace=False)]
            return Q
        A, B = holdout(a), holdout(b)
        # two-side support near the line (as in P0)
        ys, xs = np.nonzero(a['mask'] | b['mask'])
        Q = X[ys, xs]
        Q = Q[np.isfinite(Q).all(1)]
        tq = (Q - c0) @ d
        perp = np.linalg.norm((Q - c0) - np.outer(tq, d), axis=1)
        near = perp < r_line
        sa = near & (np.abs(Q @ a['n'] - a['d']) < r_plane) & \
             (np.abs(Q @ a['n'] - a['d']) < np.abs(Q @ b['n'] - b['d']))
        sb = near & (np.abs(Q @ b['n'] - b['d']) < r_plane) & \
             (np.abs(Q @ b['n'] - b['d']) <= np.abs(Q @ a['n'] - a['d']))
        na, nb = int(sa.sum()), int(sb.sum())
        if min(na, nb) < min_side:
            continue
        out.append(dict(comp_a=int(ia), comp_b=int(ib), Y0=c0, d=d,
                        t_min=float(t5), t_max=float(t95), length=length,
                        rms=float(np.median(resid)), ang=float(ang),
                        n_a=a['n'], d_a=a['d'], n_b=b['n'], d_b=b['d'],
                        hold_a=A, hold_b=B, side_a=na, side_b=nb,
                        labels=[a['label'], b['label']]))
    return out, C


def assoc_creates(X, creases, r_line=0.08, margin=0.10):
    """Associate each target 3D point to the nearest finite crease segment."""
    idx = -np.ones(len(X), int)
    dist = np.full(len(X), np.inf)
    for k, c in enumerate(creases):
        t = (X - c['Y0']) @ c['d']
        perp = np.linalg.norm((X - c['Y0']) - np.outer(t, c['d']), axis=1)
        inside = (t >= c['t_min'] - margin) & (t <= c['t_max'] + margin)
        ok = inside & (perp < r_line)
        better = ok & (perp < dist)
        idx[better] = k
        dist[better] = perp[better]
    return idx, dist
