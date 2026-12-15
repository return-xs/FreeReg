"""E66: object size / corner geometry — top & bottom cross-sections, OBB, covariance.

For each bin ROI:
  * top cross-section: top-plane inliers, rectified rectangle (w_top, d_top)
  * OBB: body points, gravity + horizontal PCA axes, robust extents (w, d, h)
  * bottom cross-section: side planes intersected with the floor, plus the
    bottom rim points inside the footprint
  * corner covariance: split-half refits of the top rectangle -> corner std

The annotated corners are a REFERENCE OBSERVATION, not ground truth.
"""
import sys

import cv2
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')

from experiments.freereg_elemgraph import e14_nodes as N  # noqa: E402
from experiments.freereg_e64_rotatecorners.e64_g0 import ransac_planes  # noqa: E402
from experiments.freereg_e65_corners.e65_corner_pnp import room_frame  # noqa: E402
from experiments.freereg_multiedge.common import load_pair  # noqa: E402


def top_rect(pts, up):
    m = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - m, full_matrices=False)
    n = vt[-1]
    if n @ up < 0:
        n = -n
    e1 = np.cross(n, np.array([1.0, 0, 0])); e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1)
    uv = np.stack([(pts - m) @ e1, (pts - m) @ e2], 1)
    rect = cv2.minAreaRect(uv.astype(np.float32))
    box = cv2.boxPoints(rect)
    return rect, np.array([m + a * e1 + b * e2 for a, b in box]), n


def main():
    P = load_pair(0); cloud = P['cloud']; A = N.ann_cloud(); E = N.ELEMENTS
    up, dfl, e1b, e2b = room_frame(cloud)
    rows = []
    for code, base in (('LB', 'LW'), ('RB', 'RW')):
        c0 = A[E[code]['cld']].mean(0)
        d = cloud - c0; dh = d - np.outer(d @ up, up)
        cyl = cloud[np.linalg.norm(dh, axis=1) < 0.28]
        h = cyl @ up - dfl
        body = cyl[(h > 0.10) & (h < 0.82)]
        planes = ransac_planes(body, thr=0.012, min_inl=60)
        horiz = [p for p in planes if abs(p['n'] @ up) > 0.9]
        top = max(horiz, key=lambda q: np.median(body[q['inl']] @ up))
        tpts = body[top['inl']]
        htop = float(np.median(tpts @ up - dfl))
        rect, corners, ntop = top_rect(tpts, up)
        w_top, d_top = rect[1]
        # OBB on body points: up + horizontal PCA
        hor = body - np.outer(body @ up, up)
        _, _, vt = np.linalg.svd(hor - hor.mean(0), full_matrices=False)
        a1 = vt[0]; a2 = np.cross(up, a1); a2 /= np.linalg.norm(a2); a1 /= np.linalg.norm(a1)
        u = body @ a1; v = body @ a2; hh = body @ up - dfl
        w_obb = np.percentile(u, 99) - np.percentile(u, 1)
        d_obb = np.percentile(v, 99) - np.percentile(v, 1)
        h_obb = np.percentile(hh, 99) - np.percentile(hh, 1)
        # split-half corner covariance
        rng = np.random.default_rng(0)
        cs = []
        for _ in range(8):
            m = rng.random(len(tpts)) < 0.5
            if m.sum() < 30:
                continue
            r2, c2, _ = top_rect(tpts[m], up)
            cs.append(c2)
        if cs:
            cs = np.stack(cs)             # (K,4,3)
            std = cs.std(0).mean(0)       # per-axis std of corner positions
            std_mm = np.linalg.norm(std) * 1000
        else:
            std_mm = float('nan')
        # annotated reference dimensions
        Tq = A[E[code]['cld']]
        ref_w = float(np.mean([np.linalg.norm(Tq[(i+1) % 4] - Tq[i]) for i in (0, 2)]))
        ref_d = float(np.mean([np.linalg.norm(Tq[(i+1) % 4] - Tq[i]) for i in (1, 3)]))
        rows.append(dict(obj=code, w_top=float(w_top), d_top=float(d_top),
                         w_obb=float(w_obb), d_obb=float(d_obb), h_obb=float(h_obb),
                         htop=htop, ref_w=ref_w, ref_d=ref_d,
                         corner_std_mm=float(std_mm)))
        print('%s  top rect %.2fx%.2f  OBB %.2fx%.2fx%.2f  top h %.2f  '
              'ref top %.2fx%.2f  corner split-half std %.0f mm' % (
                  code, w_top, d_top, w_obb, d_obb, h_obb, htop, ref_w, ref_d, std_mm))
    import json
    json.dump(rows, open('experiments/freereg_e65_corners/e66_object_size.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
