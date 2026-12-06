"""Training-free local-affine refinement of a correspondence set.

For each correspondence, fit a local 2D affine map from its k nearest source
pixels to their matched target pixels, predict where this correspondence should
land in the target image, and snap to the nearest target keypoint within a
radius. k=4 is the minimum neighbourhood that determines a 2D affine map.

No learning, no new features: the module only uses the source/target keypoint
grids and the current matches. Ground truth is never used.
"""
import numpy as np
from scipy.spatial import cKDTree

K = 4
RADIUS = 30.0
ITERS = 2


def _robust_affine(su, tu, w, iters):
    A = np.column_stack([su, np.ones(len(su))])
    coef = None
    for _ in range(iters):
        coef, *_ = np.linalg.lstsq(A * w[:, None], tu * w[:, None], rcond=None)
        r = np.linalg.norm(A @ coef - tu, axis=1)
        s = 1.4826 * np.median(r) + 1e-6
        w = 1.0 / np.maximum(1.0, r / (1.5 * s))
    return coef


def refine_matches(pps, src_uv, tgt_uv, k=K, radius=RADIUS, iters=ITERS, return_stats=False):
    """Return refined edges (same source index, possibly new target index)."""
    pps = np.asarray(pps, dtype=np.int64)
    n = len(pps)
    stats = dict(n=n, moved=0, changed_targets=0)
    if n <= k + 1:
        return (pps, stats) if return_stats else pps
    su = np.asarray(src_uv, dtype=np.float64)[pps[:, 0]]
    tu = np.asarray(tgt_uv, dtype=np.float64)[pps[:, 1]]
    src_tree = cKDTree(su)
    tgt_tree = cKDTree(np.asarray(tgt_uv, dtype=np.float64))
    out = pps.copy()
    for i in range(n):
        idx = src_tree.query(su[i], k + 1)[1][1:]
        if len(idx) < 3:
            continue
        coef = _robust_affine(su[idx], tu[idx], np.ones(len(idx)), iters)
        pred = np.array([su[i, 0], su[i, 1], 1.0]) @ coef
        d, j = tgt_tree.query(pred)
        if d <= radius and j != pps[i, 1]:
            out[i, 1] = j
            stats['moved'] += 1
    stats['changed_targets'] = len(set(out[:, 1].tolist()) - set(pps[:, 1].tolist()))
    return (out, stats) if return_stats else out
