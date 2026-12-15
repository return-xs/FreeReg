"""Structural edges from the monocular NORMAL MAP and the 25-px plane boundary.

This builds on the earlier plane-label work (`idea-stage/pilots/proto_planes.py`,
used by E51/E53/E54) instead of re-deriving it:

  DA3 depth
     -> normals at a 25-px window              (the normal map)
     -> global plane segmentation              (labels + floor/wall/other classes)
     -> 25-px symmetric side-plane angle       (the "d3p" score: plane fitted on
                                                each side of the pixel, angle
                                                between them; planarity gated)
     -> label boundaries                        (dihedral angle of the two planes)
     -> combined score -> skeleton              (the structural edge map)

The side-plane normals come from the moment-based window fit in
`creases._normals_moments`, which is exactly a least-squares plane over the
25x25 window, but vectorised.
"""
import sys

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')

from experiments.freereg_multiedge.common import backproject  # noqa: E402
from experiments.freereg_multiedge.creases import (  # noqa: E402
    _normals_moments, coarse_candidates)


def da3_normals(depth, K, win=25):
    """Per-pixel plane normal at the 25 px scale (the 'normal map')."""
    v = (depth > 0).astype(np.float32)
    X = backproject(depth, K) * v[..., None]
    N, ev, cnt = _normals_moments(X, v, win)
    planarity = np.sqrt(np.maximum(ev[..., 0], 0))
    return N, planarity, X


def plane_labels(depth, K):
    """Reuse the project's earlier plane segmentation (proto_planes)."""
    import proto_planes as PP
    planes, fl = PP.segment_planes(depth, K)
    H, W = depth.shape
    L = np.full((H, W), -1, np.int32)
    if not planes:
        return L, [], None
    valid = (depth > 0) & np.isfinite(depth)
    pix = np.argwhere(valid)
    for j, p in enumerate(planes):
        sel = pix[p['inl']]
        L[sel[:, 0], sel[:, 1]] = j
    return L, planes, fl


def label_boundary_edges(L, planes, min_angle=8.0):
    """Boundary pixels between two labelled planes + their dihedral angle."""
    H, W = L.shape
    score = np.zeros((H, W), np.float32)
    for a, b, axis in ((L[:, :-1], L[:, 1:], 1), (L[:-1, :], L[1:, :], 0)):
        sel = (a >= 0) & (b >= 0) & (a != b)
        if not sel.any():
            continue
        ys, xs = np.nonzero(sel)
        va, vb = a[sel], b[sel]
        ang = np.zeros(len(va), np.float32)
        for k in range(len(va)):
            i, j = int(va[k]), int(vb[k])
            if i < len(planes) and j < len(planes):
                ang[k] = np.degrees(np.arccos(np.clip(
                    abs(planes[i]['n'] @ planes[j]['n']), -1, 1)))
        keep = ang >= min_angle
        # write to both pixels of the pair (boundary is 1 px thick either side)
        # axis==1: pair (y, x)/(y, x+1) -> second pixel is (du,dv)=(1,0)
        # axis==0: pair (y, x)/(y+1, x) -> second pixel is (du,dv)=(0,1)
        # (the two branches were swapped until 2026-12-13; it wrote a cross
        #  instead of a 1-px boundary and inflated the skeleton)
        for du, dv in ((0, 0), (1, 0) if axis == 1 else (0, 1)):
            ui = np.clip(xs[keep] + du, 0, W - 1)
            vi = np.clip(ys[keep] + dv, 0, H - 1)
            np.maximum.at(score, (vi, ui), ang[keep])
    mask = score > 0
    return mask, score


def structural_edges(P, ang_thr=15.0, planarity_max=0.02, max_dz=0.10,
                     win=25, step=10, L=None, planes=None):
    """The full operator: normals -> labels -> 25-px side planes -> edges."""
    depth, K = P['da3'], P['K']
    N, planarity, X = da3_normals(depth, K, win=win)
    if L is None:
        L, planes, fl = plane_labels(depth, K)
    cand, side, bdir, flat = coarse_candidates(
        depth, K, win=win, step=step, ang_deg=ang_thr, max_dz=max_dz,
        planarity_max=planarity_max)
    lb_mask, lb_score = label_boundary_edges(L, planes)
    score = np.maximum(side, lb_score)
    mask = (score > ang_thr) & flat & (depth > 0)
    sk = skeletonize(mask)
    return dict(N=N, planarity=planarity, L=L, planes=planes, side=side,
                side_mask=cand, label_mask=lb_mask, label_score=lb_score,
                score=score, mask=mask, skeleton=sk)
