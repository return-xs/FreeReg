"""E65b: image-side key-structure -> corner chain, with validation.

Chain (all from the image side, no annotations used to build the corners):
  plane label (proto_planes)
    -> label boundary (1 px, e64_clean.label_edges)
    -> minAreaRect of the label component  (quad)
    -> 4 corner candidates
    -> validation by OTHER structures:
         * each corner must be within `tol` px of the label boundary;
         * the quad edge leaving the corner must follow boundary pixels
           (edge support = fraction of sampled edge points within tol);
         * the corner must be convex (interior angle in [40, 140] deg).

The same routine can produce several candidates per corner (component rect,
hull rect, boundary rect); `multi` returns all of them for the averaging vs
multi-candidate comparison.
"""
import sys

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

sys.path.insert(0, '.')

from experiments.freereg_multiedge.e64_clean import label_edges  # noqa: E402


def _rect_corners(xy):
    rect = cv2.minAreaRect(xy.astype(np.float32))
    return cv2.boxPoints(rect), rect


def corner_candidates(S, depth, code_center=None, label=None, tol=3.0):
    """Return candidate corner sets for the label component at `code_center`."""
    L = S['L']
    H, W = L.shape
    out = []
    if label is None:
        if code_center is None:
            return out
        u, v = code_center
        label = int(L[int(v), int(u)])
    if label < 0:
        return out
    li, n = ndi.label(L == label, structure=np.ones((3, 3)))
    if code_center is not None:
        comp = li[int(code_center[1]), int(code_center[0])]
    else:
        sizes = ndi.sum(L == label, li, range(1, n + 1))
        comp = int(np.argmax(sizes)) + 1
    mask = li == comp
    ys, xs = np.nonzero(mask)
    if len(xs) < 50:
        return out

    # candidate 1: rectangle of the filled component
    box1, rect1 = _rect_corners(np.stack([xs, ys], 1))
    out.append(('component_rect', box1, rect1))

    # candidate 2: rectangle of the component's boundary pixels
    er = ndi.binary_erosion(mask, np.ones((3, 3)))
    by, bx = np.nonzero(mask & ~er)
    if len(bx) > 20:
        box2, rect2 = _rect_corners(np.stack([bx, by], 1))
        out.append(('boundary_rect', box2, rect2))

    # candidate 3: rectangle of the convex hull of the component
    hull = cv2.convexHull(np.stack([xs, ys], 1).astype(np.float32))
    box3, rect3 = _rect_corners(hull.reshape(-1, 2))
    out.append(('hull_rect', box3, rect3))
    return out


def validate_corner(corner, box, edge_mask, tol=3.0, ang_range=(35, 145)):
    """Corner must touch the boundary and its two quad edges must be supported."""
    H, W = edge_mask.shape
    ys, xs = np.nonzero(edge_mask)
    if len(xs) == 0:
        return dict(on_edge=False, edge_support=0.0, angle=0.0)
    tree = cKDTree(np.stack([xs, ys], 1))
    d, _ = tree.query(np.asarray(corner, float).reshape(1, 2))
    on_edge = bool(d[0] <= tol)
    # the two edges of the box that meet at this corner
    k = int(np.argmin(np.linalg.norm(box - np.asarray(corner), axis=1)))
    p = box[k]; q1 = box[(k - 1) % 4]; q2 = box[(k + 1) % 4]
    sup = []
    for q in (q1, q2):
        ts = np.linspace(0.1, 0.9, 9)
        pts = p + ts[:, None] * (q - p)
        dd, _ = tree.query(pts)
        sup.append(float((dd <= tol).mean()))
    v1 = q1 - p; v2 = q2 - p
    ang = float(np.degrees(np.arccos(np.clip(
        v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9), -1, 1))))
    return dict(on_edge=on_edge, edge_support=float(np.mean(sup)), angle=ang,
                angle_ok=bool(ang_range[0] <= ang <= ang_range[1]))


def hough_corners(edge_mask, bbox, min_len=15, max_gap=3, min_angle=25.0, tol=3.0):
    """Edges -> Hough segments -> pairwise intersections -> validated corners.

    Returns a list of dicts (x, y, angle, support, score).
    """
    u0, v0, u1, v1 = bbox
    m = (edge_mask.astype(np.uint8) * 255)
    lines = cv2.HoughLinesP(m, 1, np.pi / 180, threshold=12,
                            minLineLength=min_len, maxLineGap=max_gap)
    seg = []
    if lines is not None:
        for x1, y1, x2, y2 in lines[:, 0]:
            if max(x1, x2) < u0 or min(x1, x2) > u1 or max(y1, y2) < v0 or min(y1, y2) > v1:
                continue
            seg.append((float(x1), float(y1), float(x2), float(y2)))
    ys, xs = np.nonzero(edge_mask)
    tree = cKDTree(np.stack([xs, ys], 1)) if len(xs) else None
    out = []
    for i in range(len(seg)):
        for j in range(i + 1, len(seg)):
            x1, y1, x2, y2 = seg[i]; x3, y3, x4, y4 = seg[j]
            d1 = np.array([x2 - x1, y2 - y1]); d2 = np.array([x4 - x3, y4 - y3])
            den = d1[0] * d2[1] - d1[1] * d2[0]
            if abs(den) < 1e-6:
                continue
            t = ((x3 - x1) * d2[1] - (y3 - y1) * d2[0]) / den
            px, py = x1 + t * d1[0], y1 + t * d1[1]
            if not (u0 < px < u1 and v0 < py < v1):
                continue
            ang = float(np.degrees(np.arccos(abs(d1 @ d2) /
                                             (np.linalg.norm(d1) * np.linalg.norm(d2) + 1e-9))))
            if ang < min_angle:
                continue
            d = float(tree.query([[px, py]])[0][0]) if tree is not None else 99.0
            out.append(dict(x=px, y=py, angle=ang, on_edge=d,
                            score=float(d + max(0.0, 90 - ang) * 0.05)))
    out.sort(key=lambda r: r['score'])
    return out


def pick_corners(cands, radius=12.0, k=4):
    """Non-maximum suppression in image space, keep the k best-scoring corners."""
    keep = []
    for c in cands:
        if all(np.hypot(c['x'] - q['x'], c['y'] - q['y']) > radius for q in keep):
            keep.append(c)
        if len(keep) >= k:
            break
    return keep
