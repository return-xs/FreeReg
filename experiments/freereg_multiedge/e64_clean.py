"""E64 image-side cleanup: sharpen the 25-px structural edge band.

The 25-px two-sided plane fit produces a ~17-px-wide score band.  Skeletonising
that band gives a wobbly centreline with spurs and many small fragments
(pair 0: 10 components, 7 of them < 20 px, 38 endpoints).  This module

  1. non-maximum suppression along the score gradient (band -> 1-2 px),
  2. skeletonisation + small-component removal,
  3. spur pruning (branches shorter than `max_len` ending at a junction),
  4. visibility gate: both sides of the edge must have valid depth
     (an edge whose far side is occluded is not an observed edge).

It does NOT try to complete edges behind occluders -- that is the user's point
(1): on the image side, only visible structure should be drawn.
"""
import sys

import numpy as np
from scipy import ndimage as ndi
from scipy.ndimage import map_coordinates
from skimage.morphology import skeletonize

sys.path.insert(0, '.')


def nms_ridge(score, thr=8.0, step=2.0):
    """Keep local maxima along the gradient direction (edge normal)."""
    s = score.astype(np.float32)
    gx = ndi.sobel(s, axis=1)
    gy = ndi.sobel(s, axis=0)
    mag = np.hypot(gx, gy) + 1e-9
    nx, ny = gx / mag, gy / mag
    H, W = s.shape
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    sp = map_coordinates(s, [ys + ny, xs + nx], order=1, mode='nearest')
    sm = map_coordinates(s, [ys - ny, xs - nx], order=1, mode='nearest')
    sp2 = map_coordinates(s, [ys + step * ny, xs + step * nx], order=1, mode='nearest')
    sm2 = map_coordinates(s, [ys - step * ny, xs - step * nx], order=1, mode='nearest')
    keep = (s >= sp) & (s >= sm) & (s >= sp2) & (s >= sm2) & (s >= thr)
    return keep


def prune_spurs(sk, max_len=15):
    """Remove endpoint branches shorter than max_len that end at a junction."""
    sk = sk.copy()
    H, W = sk.shape
    offs = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    for _ in range(200):
        nb = ndi.convolve(sk.astype(np.uint8), np.ones((3, 3), np.uint8),
                          mode='constant') - sk.astype(np.uint8)
        ends = np.argwhere(sk & (nb == 1))
        if len(ends) == 0:
            break
        removed = False
        for y0, x0 in ends:
            if not sk[y0, x0]:
                continue
            path = [(y0, x0)]
            prev = None
            cur = (y0, x0)
            hit_junction = False
            while len(path) <= max_len:
                y, x = cur
                nbrs = [(y + dy, x + dx) for dy, dx in offs
                        if 0 <= y + dy < H and 0 <= x + dx < W and sk[y + dy, x + dx]
                        and (y + dy, x + dx) != prev]
                if len(nbrs) == 0:
                    break
                if len(nbrs) > 1:
                    hit_junction = True
                    break
                prev, cur = cur, nbrs[0]
                path.append(cur)
            if hit_junction and len(path) <= max_len:
                for y, x in path[:-1]:
                    sk[y, x] = False
                removed = True
                break
        if not removed:
            break
    return sk


def visible_gate(mask, depth, r=3):
    """Both sides of the edge must have valid depth (no occluded far side)."""
    H, W = mask.shape
    gx = ndi.sobel(mask.astype(np.float32), axis=1)
    gy = ndi.sobel(mask.astype(np.float32), axis=0)
    mag = np.hypot(gx, gy) + 1e-9
    nx, ny = gx / mag, gy / mag
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    d1 = map_coordinates(depth, [ys + r * ny, xs + r * nx], order=0, mode='nearest')
    d2 = map_coordinates(depth, [ys - r * ny, xs - r * nx], order=0, mode='nearest')
    return mask & (d1 > 0.05) & (d2 > 0.05)


def label_edges(S, depth, thr=8.0, max_spur=12, min_comp=20, r=3):
    """1-px plane-label boundaries as the primary edge, with typed visibility.

    Creases (label boundaries) need both sides valid; the 25-px side-angle
    score is used only as a confidence gate, never as the spatial support.
    """
    mask = S['label_mask'] & (S['label_score'] >= thr)
    mask = visible_gate(mask, depth, r=r)
    sk = skeletonize(mask)
    lab, n = ndi.label(sk, structure=np.ones((3, 3)))
    if n:
        sizes = ndi.sum(sk, lab, range(1, n + 1))
        sk = sk & np.isin(lab, np.nonzero(sizes >= min_comp)[0] + 1)
    sk = prune_spurs(sk, max_len=max_spur)
    return sk


def clean_edges(S, depth, thr=10.0, max_spur=15, min_comp=20, r=3):
    ridge = nms_ridge(S['score'], thr=thr)
    ridge = visible_gate(ridge, depth, r=r)
    sk = skeletonize(ridge)
    lab, n = ndi.label(sk, structure=np.ones((3, 3)))
    if n:
        sizes = ndi.sum(sk, lab, range(1, n + 1))
        keep = np.isin(lab, np.nonzero(sizes >= min_comp)[0] + 1)
        sk = sk & keep
    sk = prune_spurs(sk, max_len=max_spur)
    return sk, ridge
