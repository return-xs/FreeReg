"""Plane segmentations on both sides, in one place.

Image : proto_planes.segment_planes(DA3 depth)  -> (n_c, d_c) in the camera frame
Cloud : RANSAC on the cloud                      -> (n_w, d_w) in the world frame
"""
import sys

import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')

from experiments.freereg_elemgraph import detect_elements as DE  # noqa: E402
from experiments.freereg_multiedge.channels import _ransac_planes  # noqa: E402


def canon(n, d):
    """Deterministic sign for a plane (n, d)."""
    n = np.asarray(n, float)
    k = int(np.argmax(np.abs(n)))
    if n[k] < 0:
        return -n, -float(d)
    return n, float(d)


def image_planes(P):
    """Planes of the DA3 depth + the label map."""
    import proto_planes as PP
    planes, fl = PP.segment_planes(P['da3'], P['K'])
    H, W = P['da3'].shape
    L = np.full((H, W), -1, np.int32)
    valid = (P['da3'] > 0) & np.isfinite(P['da3'])
    pix = np.argwhere(valid)
    out = []
    for j, p in enumerate(planes):
        sel = pix[p['inl']]
        L[sel[:, 0], sel[:, 1]] = j
        n, d = canon(p['n'], p['d'])
        out.append(dict(n_c=n, d_c=d, cls=p.get('cls', '?'),
                        floor=bool(p.get('cls') == 'floor' or j == 0),
                        npx=int(len(sel))))
    return out, L


def cloud_planes(cloud, max_planes=12, thr=0.02, min_inl=150, seed=0):
    """RANSAC planes with their inlier points; floor marked by gravity."""
    planes = _ransac_planes(cloud, max_planes=max_planes, thr=thr,
                            min_inl=min_inl, iters=600, seed=seed)
    try:
        nf, df, _ = DE.floor_plane(cloud)
    except Exception:
        nf = np.array([0, 0, 1.0])
    out = []
    for p in planes:
        n, d = canon(p['n'], p['d'])
        sel = np.abs(cloud @ n - d) < max(thr * 1.5, 0.03)
        pts = cloud[sel]
        if len(pts) < min_inl:
            continue
        out.append(dict(n_w=n, d_w=d, pts=pts, npx=int(sel.sum()),
                        floor=bool(abs(n @ nf) > 0.92),
                        horiz=bool(abs(n @ nf) > 0.85)))
    return out


def plane_lines(cloud, planes, near=0.04):
    """Supported intersection segments between cloud planes (boundary points)."""
    out = []
    for i in range(len(planes)):
        for j in range(i + 1, len(planes)):
            n1, d1 = planes[i]['n_w'], planes[i]['d_w']
            n2, d2 = planes[j]['n_w'], planes[j]['d_w']
            if abs(n1 @ n2) > np.cos(np.radians(20)):
                continue
            d = np.cross(n1, n2)
            L = np.linalg.norm(d)
            if L < 1e-9:
                continue
            d /= L
            A = np.stack([n1, n2, d])
            if abs(np.linalg.det(A)) < 1e-9:
                continue
            p0 = np.linalg.solve(A, np.array([d1, d2, 0.0]))
            perp = np.linalg.norm((cloud - p0) - np.outer((cloud - p0) @ d, d), axis=1)
            supp = (perp < near) & (np.abs(cloud @ n1 - d1) < 0.04) & (np.abs(cloud @ n2 - d2) < 0.04)
            if supp.sum() >= 20:
                out.append(dict(i=i, j=j, pts=cloud[supp]))
    return out
