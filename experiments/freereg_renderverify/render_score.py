"""Depth-render consistency scores for a pose hypothesis.

Both scores render the target measured point cloud into the source camera and
compare with the source monocular depth. The naive score is the pilot version
(median relative error on the full grid). The improved score uses a coarser
evaluation grid, separates free-space violations from occluded points, and
aggregates per-tile median log-depth errors with equal tile weight.
"""
import numpy as np


def project_render(T_st, cloud, K):
    """Render cloud (target frame) into the source camera under T (source->target)."""
    Ti = np.linalg.inv(T_st)
    X = cloud @ Ti[:3, :3].T + Ti[:3, 3]
    z = X[:, 2]
    ok = z > 1e-3
    X, z = X[ok], z[ok]
    u = np.stack([X[:, 0] / z * K[0, 0] + K[0, 2],
                  X[:, 1] / z * K[1, 1] + K[1, 2]], 1)
    return u, z


def zbuffer(u, z, K, shape):
    H, W = shape
    ui = np.round(u).astype(int)
    inb = (ui[:, 0] >= 0) & (ui[:, 0] < W) & (ui[:, 1] >= 0) & (ui[:, 1] < H)
    ui, z = ui[inb], z[inb]
    buf = np.full(H * W, np.inf)
    if len(z):
        lin = ui[:, 1] * W + ui[:, 0]
        np.minimum.at(buf, lin, z)   # deterministic nearest-surface z-buffer
    return buf.reshape(H, W), len(z)


def naive_score(T, cloud, K, src_depth):
    u, z = project_render(T, cloud, K)
    rend, n = zbuffer(u, z, K, src_depth.shape)
    valid = np.isfinite(rend) & (src_depth > 0)
    if valid.sum() < 50:
        return dict(score=1.0, support=0, valid=int(valid.sum()), viol=0.0)
    rel = np.abs(rend[valid] - src_depth[valid]) / np.maximum(src_depth[valid], 1e-6)
    return dict(score=float(np.median(np.clip(rel, 0, 1))), support=int(valid.sum()),
                valid=int(valid.sum()), viol=0.0)


def improved_score(T, cloud, K, src_depth, grid=2, tiles=8, margin=0.10,
                   min_pts=8, min_tiles=4, viol_w=0.5, visible_only=False,
                   agg='trim08'):
    g = max(1, int(grid))
    import os
    if os.environ.get('RV_DBG3'):
        print('KW', grid, tiles, margin, min_pts, min_tiles, viol_w, visible_only, agg, flush=True)
    if os.environ.get('RV_DBG2'):
        print('SIG', id(src_depth), src_depth.shape, float(src_depth[0,0]), len(cloud), cloud[0].tolist(), flush=True)
    zs = src_depth[::g, ::g]
    Ks = np.array([[K[0, 0] / g, 0, K[0, 2] / g],
                   [0, K[1, 1] / g, K[1, 2] / g],
                   [0, 0, 1.0]])
    u, z = project_render(T, cloud, Ks)
    rend, n = zbuffer(u, z, Ks, zs.shape)
    both = np.isfinite(rend) & (zs > 0)
    if both.sum() < 50:
        return dict(score=10.0, support=0, valid=int(both.sum()), viol=0.0,
                    tiles_ok=0, occ=0.0, disp=0.0, cov=float(both.mean()))
    zr, zd = rend[both], zs[both]
    free_viol = zr < zd * (1.0 - margin)      # surface in front of source depth
    occ = zr > zd * (1.0 + margin)            # behind source depth: possibly occluded
    near = ~free_viol & ~occ
    viol_rate = float(free_viol.mean())
    occ_rate = float(occ.mean())
    near_mask = np.zeros_like(both)
    idx = np.nonzero(both)
    near_mask[idx[0][near], idx[1][near]] = True
    sel_mask = near_mask if visible_only else both
    H, W = zs.shape
    th, tw = max(1, H // tiles), max(1, W // tiles)
    errs = []
    for iy in range(tiles):
        for ix in range(tiles):
            sl = sel_mask[iy * th:(iy + 1) * th, ix * tw:(ix + 1) * tw]
            if sl.sum() < min_pts:
                continue
            rr = np.abs(np.log(np.maximum(rend[iy * th:(iy + 1) * th, ix * tw:(ix + 1) * tw][sl], 1e-6) /
                               np.maximum(zs[iy * th:(iy + 1) * th, ix * tw:(ix + 1) * tw][sl], 1e-6)))
            errs.append(float(np.median(rr)))
    if len(errs) < min_tiles:
        return dict(score=10.0, support=len(errs), valid=int(both.sum()),
                    viol=viol_rate, tiles_ok=len(errs), occ=occ_rate,
                    disp=0.0, cov=float(both.mean()))
    arr = np.sort(errs)
    if agg == 'mean':
        e = float(np.mean(arr))
    elif agg == 'median':
        e = float(np.median(arr))
    elif agg == 'trim06':
        e = float(np.mean(arr[:max(1, int(0.6 * len(arr)))]))
    else:
        e = float(np.mean(arr[:max(1, int(0.8 * len(arr)))]))
    score = e + viol_w * viol_rate
    if os.environ.get('RV_DBG3'):
        print('INNER', len(errs), round(e,4), round(viol_rate,4), round(score,4), flush=True)
    return dict(score=score, support=len(errs), valid=int(both.sum()),
                viol=viol_rate, tiles_ok=len(errs), occ=occ_rate,
                tile_err=e, disp=float(np.std(errs)) if len(errs) > 1 else 0.0,
                cov=float(both.mean()))


def load_cloud(depth_path, Kt, scale, dense=False):
    from PIL import Image
    d = np.array(Image.open(depth_path)).astype(np.float64) / float(scale)
    vv, uu = np.nonzero(d > 0)
    zz = d[vv, uu]
    cloud = np.stack([(uu - Kt[0, 2]) / Kt[0, 0] * zz,
                      (vv - Kt[1, 2]) / Kt[1, 1] * zz, zz], 1)
    return cloud
