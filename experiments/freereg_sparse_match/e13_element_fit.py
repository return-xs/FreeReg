"""E13 v2: element = (rim plane, vertical-edge anchor C0) + image quad.

Why v1 failed (see e13_pnp.py): the prism footprint came from body percentile
spans, which include the lid's overhang (short side 0.327 vs 0.25 m) and the
rim height was p98 (+3 cm).  Those are *coherent* errors, so at the GT pose the
prism's own corners reproject 25.7 px off, while wrong cyclic assignments can
bend below that (17.7 px) -- min-reprojection over 64 assignments then selects
a 174-degree mirror.  The assignment search was not the fix; the element's
metric size was.

v2 keeps only the well-conditioned 3D quantities:
  * rim plane (normal from the lid surface, offset from the lid band);
  * C0 = two visible vertical side planes x the rim plane (a vertical edge).
The rectangle at C0 has two side directions t1, t2 (in the rim plane, from
n_plane x n_side) and TWO unknowns (a, b).  Pose and (a, b) are solved jointly:
grid over (a, b), EPNP inside, keep the smallest reprojection among the
solutions whose camera is on the visible (upper) side of the lid plane -- that
side test is what rejects the planar-PnP mirror branch, and it is data-only
(we detected the lid because we see its top).

The right element's rim is not visible in the cloud (black bag drapes 9 cm
below the true rim), so it has no metric size; its quad is used afterwards only
as an *identity/verification* check, not as a pose source.
"""
import json
import sys

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
import experiments.freereg_sparse_match.e13_prism_model as M  # noqa: E402
import experiments.freereg_sparse_match.e13_element_rect as E  # noqa: E402
import experiments.freereg_sparse_match.diag_planes_depth as dpd  # noqa: E402
from experiments.freereg_sparse_match.e13_pnp import image_corners_2d, pose_err  # noqa: E402

UP = M.UP


def lid_plane(X, band=0.03):
    h = X @ UP
    sel = X[np.abs(h - np.percentile(h, 99)) < band]
    m, n = sel.mean(0), UP
    for _ in range(3):
        m = sel.mean(0)
        _, _, vt = np.linalg.svd(sel - m, full_matrices=False)
        n = vt[-1] if vt[-1] @ UP >= 0 else -vt[-1]
        r = np.abs((sel - m) @ n)
        sel = sel[r < max(3 * np.median(r), 0.008)]
    m = sel.mean(0)
    _, _, vt = np.linalg.svd(sel - m, full_matrices=False)
    n = vt[-1] if vt[-1] @ UP >= 0 else -vt[-1]
    # the visible top face normal points from the lid towards the camera (UP-side)
    if n @ UP < 0:
        n = -n
    return n, float(m @ n), m


def anchor_corner(X, n_plane, d_plane):
    h = X @ UP
    body = X[h < np.percentile(h, 98) - 0.08]
    pls = dpd.ransac_planes(body, 0.02, 80, 800, 8)
    vert = [(nn, dd, c) for nn, dd, c in pls if abs(nn @ UP) < 0.25]
    if len(vert) < 2:
        return None
    # the two sides of the bin that meet at C0 are ADJACENT planes.  Picking the
    # two strongest vertical planes can pick two nearly parallel faces (4.5 deg
    # apart here), whose intersection is far away -> the v1 "corner" was bogus.
    # Choose the most orthogonal pair instead.
    best = None
    for i in range(len(vert)):
        for j in range(i + 1, len(vert)):
            ang = float(np.degrees(np.arccos(np.clip(abs(vert[i][0] @ vert[j][0]), -1, 1))))
            score = abs(ang - 90.0)
            if best is None or score < best[0]:
                best = (score, vert[i], vert[j])
    if best is None or best[0] > 25:
        return None
    (n1, d1, _), (n2, d2, _) = best[1], best[2]
    A = np.vstack([n1, n2, n_plane])
    if abs(np.linalg.det(A)) < 1e-9:
        return None
    C0 = np.linalg.solve(A, np.array([-d1, -d2, d_plane]))
    t1 = np.cross(n_plane, n1); t1 /= np.linalg.norm(t1)
    t2 = np.cross(n_plane, n2); t2 /= np.linalg.norm(t2)
    cen = body.mean(0)
    # the rectangle must extend INTO the bin: both tangents point from C0
    # towards the body centroid (the previous sign sent it out of the bin, so
    # the grid fit could only reach a 3 px quad half a metre away from the bin).
    if (cen - C0) @ t1 < 0:
        t1 = -t1
    if (cen - C0) @ t2 < 0:
        t2 = -t2
    return C0, t1, t2


def rect(C0, t1, t2, a, b):
    return np.array([C0, C0 + a * t1, C0 + a * t1 + b * t2, C0 + b * t2])


def main():
    img, cloud, K, T = E.load(0)
    ann = np.array(json.load(open('idea-stage/pilots/mit76_cloud3d_annotation.json'))['cloud3d']['points'])
    bins = E.bin_components(img, cloud, K, T)
    uvL = image_corners_2d([0, 1, 2, 3], img)
    uvR = image_corners_2d([10, 11, 12, 13], img)

    n, d, m = lid_plane(bins['left'])
    C0, t1, t2 = anchor_corner(bins['left'], n, d)
    Cg = -T[:3, :3].T @ T[:3, 3]

    rows = []
    for a in np.arange(0.20, 0.75, 0.02):
        for b in np.arange(0.20, 0.60, 0.02):
            base = rect(C0, t1, t2, a, b)
            for s in range(4):
                for dl in (1, -1):
                    P = np.array([base[(s + dl * k) % 4] for k in range(4)])
                    ok, rv, tv = cv2.solvePnP(P, uvL, K, None, flags=cv2.SOLVEPNP_SQPNP)
                    if not ok:
                        continue
                    ok, rv, tv = cv2.solvePnP(P, uvL, K, None, flags=cv2.SOLVEPNP_ITERATIVE,
                                              useExtrinsicGuess=True, rvec=rv, tvec=tv)
                    if not ok:
                        continue
                    pr, _ = cv2.projectPoints(P, rv, tv, K, None)
                    e = float(np.mean(np.linalg.norm(pr[:, 0] - uvL, axis=1)))
                    Rr, _ = cv2.Rodrigues(rv)
                    Cr = -Rr.T @ tv.ravel()
                    above = float(n @ (Cr - P.mean(0)))  # camera on the visible side?
                    Th = np.block([[Rr, tv.reshape(3, 1)], [np.zeros((1, 3)), np.ones((1, 1))]])
                    re, rc = pose_err(T, Th)
                    # a rectangle fit must have positive side lengths
                    rows.append((above <= 0, e, a, b, s, dl, re, rc, Cr, tv))
    rows.sort(key=lambda r: (r[0], r[1]))
    ok_branch, e, a, b, s, dl, re, rc, Cr, tv = rows[0]
    n_mirror = sum(1 for r in rows if r[0])
    errs = np.round(np.linalg.norm(ann[[4, 5, 6, 7]][:, None] - rect(C0, t1, t2, a, b)[None], axis=2).min(1), 3)
    out = dict(pair=0, model='element = lid plane + vertical-edge anchor + (a,b) fitted jointly',
               a=round(float(a), 3), b=round(float(b), 3), assign=[int(s), int(dl)],
               reproj_mean=round(e, 2), n_branch_rejected=n_mirror, n_grid=len(rows),
               rre=round(float(re), 2), rte_center=round(float(rc), 3),
               rte_t=round(float(np.linalg.norm(tv.ravel() - T[:3, 3])), 3),
               corner_err_to_anno=[float(v) for v in errs],
               corner_err_mean=round(float(errs.mean()), 3),
               pass_=bool(re <= 5 and rc <= 0.1))
    print(json.dumps(out, indent=1))
    json.dump(out, open('experiments/freereg_sparse_match/e13_element_fit.json', 'w'), indent=2)
    return out


if __name__ == '__main__':
    main()
