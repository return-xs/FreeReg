"""E65f: visibility-aware normals + oriented NMS for structural edges.

Two problems from the user:
  * the 25-px normal map shows a contaminated colour band just inside a
    silhouette (the window mixes two surfaces);
  * the edge band is 17 px wide, so skeletonising it gives curls and breaks.

Fixes implemented here:
  * `normals_gated`: 25-px plane fit over a SUBSAMPLED window, where each
    offset only contributes if |z_offset - z_center| <= max(abs, rel*z).
    Falls back to a 13-px un-gated fit where too few points are valid.
  * `oriented_nms`: per-pixel transverse direction -- depth gradient on
    silhouettes, principal direction of the smoothed normal-change tensor on
    creases -- then NMS + dual-threshold hysteresis.
"""
import sys

import numpy as np
from scipy import ndimage as ndi
from scipy.ndimage import map_coordinates

sys.path.insert(0, '.')

from experiments.freereg_multiedge.common import backproject  # noqa: E402


def _plane_normal_from_moments(cnt, S1, S2):
    """cnt (H,W), S1 (H,W,3), S2 (H,W,3,3) -> unit normals, planarity, ok."""
    n = np.maximum(cnt, 1)
    mu = S1 / n[..., None]
    cov = S2 / n[..., None, None] - mu[..., :, None] * mu[..., None, :]
    ev, evec = np.linalg.eigh(cov)
    normal = evec[..., 0]
    planarity = np.sqrt(np.maximum(ev[..., 0], 0))
    return normal, planarity, cnt


def normals_gated(depth, K, win=25, step=2, abs_gate=0.05, rel_gate=0.05,
                  min_pts=25):
    """25-px plane normals with a per-pixel depth-consistency gate."""
    H, W = depth.shape
    X = backproject(depth, K)
    valid = depth > 0
    r = win // 2
    cnt = np.zeros((H, W), np.float32)
    S1 = np.zeros((H, W, 3), np.float32)
    S2 = np.zeros((H, W, 3, 3), np.float32)
    zc = depth
    for dv in range(-r, r + 1, step):
        for du in range(-r, r + 1, step):
            ys = np.clip(np.arange(H) + dv, 0, H - 1)
            xs = np.clip(np.arange(W) + du, 0, W - 1)
            zs = depth[np.ix_(ys, xs)]
            Xs = X[np.ix_(ys, xs)]
            gate = valid & (zs > 0) & (np.abs(zs - zc) <=
                                       np.maximum(abs_gate, rel_gate * zc))
            g = gate.astype(np.float32)
            cnt += g
            S1 += g[..., None] * Xs
            S2 += g[..., None, None] * Xs[..., :, None] * Xs[..., None, :]
    normal, plan, cnt = _plane_normal_from_moments(cnt, S1, S2)

    # fallback: 13-px un-gated
    r2 = 6
    cnt2 = np.zeros((H, W), np.float32)
    S12 = np.zeros((H, W, 3), np.float32)
    S22 = np.zeros((H, W, 3, 3), np.float32)
    for dv in range(-r2, r2 + 1):
        for du in range(-r2, r2 + 1):
            ys = np.clip(np.arange(H) + dv, 0, H - 1)
            xs = np.clip(np.arange(W) + du, 0, W - 1)
            zs = depth[np.ix_(ys, xs)]
            Xs = X[np.ix_(ys, xs)]
            g = (valid & (zs > 0)).astype(np.float32)
            cnt2 += g
            S12 += g[..., None] * Xs
            S22 += g[..., None, None] * Xs[..., :, None] * Xs[..., None, :]
    normal2, plan2, cnt2 = _plane_normal_from_moments(cnt2, S12, S22)

    use2 = (cnt < min_pts) | ~valid
    normal = np.where(use2[..., None], normal2, normal)
    plan = np.where(use2, plan2, plan)
    return normal, plan, cnt, use2


def oriented_nms(score, normal, depth, hi=18.0, lo=10.0, sigma=2.0):
    """Per-type orientation, smoothed, then NMS + hysteresis.

    silhouette: transverse = grad(depth)
    crease    : transverse = principal direction of the normal-change tensor
    """
    H, W = score.shape
    # normal-change structure tensor (smoothed)
    gx = np.stack([ndi.sobel(normal[..., i], axis=1) for i in range(3)])
    gy = np.stack([ndi.sobel(normal[..., i], axis=0) for i in range(3)])
    Jxx = ndi.gaussian_filter((gx * gx).sum(0), sigma)
    Jyy = ndi.gaussian_filter((gy * gy).sum(0), sigma)
    Jxy = ndi.gaussian_filter((gx * gy).sum(0), sigma)
    th_n = 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy)

    dzx = ndi.sobel(depth, axis=1); dzy = ndi.sobel(depth, axis=0)
    th_d = np.arctan2(dzy, dzx)
    mag = np.hypot(dzx, dzy)

    sil = mag > np.maximum(2.0, 0.3 * np.percentile(mag[mag > 0], 90))
    theta = np.where(sil, th_d, th_n)
    nx, ny = np.cos(theta), np.sin(theta)
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    sp = map_coordinates(score, [ys + ny, xs + nx], order=1, mode='nearest')
    sm = map_coordinates(score, [ys - ny, xs - nx], order=1, mode='nearest')
    keep = (score >= sp) & (score >= sm) & (score >= lo)
    hi_mask = keep & (score >= hi)
    lab, n = ndi.label(keep, structure=np.ones((3, 3)))
    out = np.zeros_like(keep)
    for ci in range(1, n + 1):
        m = lab == ci
        if (m & hi_mask).any():
            out |= m
    return out, theta, sil
