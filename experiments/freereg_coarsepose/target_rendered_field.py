"""Rendered target structural field with density-normalized fill confidence.

Training-free continuous target structural field:
1) project target point cloud (camera frame) to depth pixels using K (z-buffer),
2) fill missing pixels by nearest observed value,
3) build the same D1-D3 structural field as source-side depth (symmetric),
4) multiply structural point weights by a continuous fill-confidence factor
   exp(-0.5*(dist_px / (conf_ratio * spacing_px))^2), averaged with unweighted
   evidence via conf_floor.

All scale parameters are relative to observable geometry:
- spacing_px: median projected nearest-neighbour pixel spacing of the cloud,
  so confidence bandwidth adapts to sensor resolution/density/depth (no dataset
  constants);
- splat radius scales with image height (2 px at 480p), not dataset name.
No GT, no training, no hand geometric thresholds.
"""
from __future__ import annotations
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from experiments.freereg_coarsepose.continuous_global import build_structural_cloud


def visible_support(cloud, K, H, W):
    """Pre-splat z-buffer visible pixel support (unique pixels, nearest z)."""
    C = np.asarray(cloud, np.float64)
    C = C[np.isfinite(C).all(1) & (C[:, 2] > 0.0)]
    if len(C) == 0:
        return np.zeros((H, W), bool), np.zeros((0, 2), np.float64)
    z = C[:, 2]
    u = np.round(K[0, 0] * C[:, 0] / z + K[0, 2]).astype(np.int64)
    v = np.round(K[1, 1] * C[:, 1] / z + K[1, 2]).astype(np.int64)
    inb = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    u = u[inb]; v = v[inb]
    mask = np.zeros((H, W), bool)
    mask[v, u] = True
    ys, xs = np.nonzero(mask)
    return mask, np.stack([xs, ys], 1).astype(np.float64)


def projected_spacing_px(support_uv, sample=3000, seed=0):
    if len(support_uv) < 2:
        return 2.0
    rs = np.random.RandomState(seed)
    sub = support_uv[rs.choice(len(support_uv), min(len(support_uv), sample), replace=False)]
    tree = cKDTree(support_uv)
    d, _ = tree.query(sub, k=2)
    sp = float(np.median(d[:, 1]))
    return max(sp, 1e-6)


def build_rendered_target_field(cloud, K, H, W, radius=None,
                                conf_ratio=3.5, conf_floor=0.5,
                                stride=4, maxpts=2500, seed=1):
    C = np.asarray(cloud, np.float64)
    if C.ndim != 2 or C.shape[1] != 3:
        raise ValueError('cloud must have shape (N,3)')
    C = C[np.isfinite(C).all(1) & (C[:, 2] > 0.0)]
    if len(C) < 4:
        raise ValueError('too few cloud points')
    support_mask, support_uv = visible_support(C, K, H, W)
    if not support_mask.any():
        raise ValueError('no cloud point in view')
    spacing_px = projected_spacing_px(support_uv)
    if radius is None:
        radius = max(1, int(round(2.0 * min(H, W) / 480.0)))
    radius = int(radius)
    z = C[:, 2]
    u = np.round(K[0, 0] * C[:, 0] / z + K[0, 2]).astype(np.int32)
    v = np.round(K[1, 1] * C[:, 1] / z + K[1, 2]).astype(np.int32)
    zbuf = np.full((H, W), np.inf, np.float64)
    offs = [(dy, dx) for dy in range(-radius, radius + 1)
            for dx in range(-radius, radius + 1)
            if dy * dy + dx * dx <= radius * radius]
    for dy, dx in offs:
        vv = v + dy; uu = u + dx
        m = (vv >= 0) & (vv < H) & (uu >= 0) & (uu < W)
        if m.any():
            np.minimum.at(zbuf, (vv[m], uu[m]), z[m])
    valid = np.isfinite(zbuf)
    if not valid.any():
        raise ValueError('no cloud point in view')
    # confidence distance measured from pre-splat visible support (not dilated mask)
    dist, inds = ndi.distance_transform_edt(~support_mask, return_distances=True, return_indices=True)
    fill_dist, fill_inds = ndi.distance_transform_edt(~valid, return_distances=True, return_indices=True)
    D = zbuf[tuple(fill_inds)].astype(np.float32)
    P, NP, wP, tr = build_structural_cloud(D, K, stride=stride, maxpts=maxpts, seed=seed)
    zs = P[:, 2]
    pu = np.clip(np.round(K[0, 0] * P[:, 0] / zs + K[0, 2]).astype(int), 0, W - 1)
    pv = np.clip(np.round(K[1, 1] * P[:, 1] / zs + K[1, 2]).astype(int), 0, H - 1)
    sigma = max(float(conf_ratio) * spacing_px, 1e-6)
    conf = np.exp(-0.5 * (dist[pv, pu] / sigma) ** 2)
    wP = (wP * (float(conf_floor) + (1.0 - float(conf_floor)) * conf)).astype(np.float32)
    meta = dict(spacing_px=spacing_px, radius=radius, sigma_px=sigma,
                conf_floor=float(conf_floor), observed_frac=float(support_mask.mean()),
                support_mode='presplat')
    return P, NP, wP, tr, meta
