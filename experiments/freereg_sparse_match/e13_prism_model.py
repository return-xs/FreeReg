"""E13 prism model: predict the four bin-top corners from the visible prism.

Left bin (two visible vertical side faces): corner = side1 ∩ side2 ∩ rim plane;
other corners from the body's horizontal cross-section, at the rim height.

Right bin (black bag covers the top; only one side plane is visible): use the
image-side element corners and the rim height shared with the adjacent bin (the
two bins stand on the same floor), anchored by ray-plane intersection.

Room up = -[0.05,0.87,0.5] (the RANSAC floor normal points down).
Evaluation is one-to-one against the frozen identities left {4,5,6,7},
right {9,10,11,14} of the cleaned 16-point annotation.
"""
import json
import sys

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
import experiments.freereg_sparse_match.e13_element_rect as E  # noqa: E402
import experiments.freereg_sparse_match.diag_planes_depth as dpd  # noqa: E402

UP = -E.UP


def side_prism(X, groups_pts):
    h = X @ UP
    htop = np.percentile(h, 98)
    body = X[h < htop - 0.08]
    pls = dpd.ransac_planes(body, 0.02, 80, 800, 8)
    vert = [(n, d, c) for n, d, c in pls if abs(n @ UP) < 0.25]
    if len(vert) < 2:
        return None, htop
    (n1, d1, _), (n2, d2, _) = vert[0], vert[1]
    A = np.vstack([n1, n2, UP])
    if abs(np.linalg.det(A)) < 1e-9:
        return None, htop
    C0 = np.linalg.solve(A, np.array([-d1, -d2, htop]))
    t1 = np.cross(UP, n2); t1 /= np.linalg.norm(t1)
    t2 = np.cross(UP, n1); t2 /= np.linalg.norm(t2)
    W1 = np.percentile(body @ t1, 98) - np.percentile(body @ t1, 2)
    W2 = np.percentile(body @ t2, 98) - np.percentile(body @ t2, 2)
    cen = body.mean(0)
    s1 = np.sign((cen - C0) @ t1); s2 = np.sign((cen - C0) @ t2)
    # cyclic order around the rim: C0 -> +t1 -> +t1+t2 -> +t2.
    # (the previous "Z" order C0,+t1,+t2,+t1+t2 is NOT a cycle, so no cyclic
    #  shift/reflection of the image quad could ever match it -> PnP 116 deg bug)
    C = np.array([C0, C0 + s1 * t1 * W1,
                  C0 + s1 * t1 * W1 + s2 * t2 * W2, C0 + s2 * t2 * W2])
    C = C + ((htop - (C @ UP)) / (UP @ UP))[:, None] * UP
    return C, htop


def image_corners(ids, img, K, T, h_rim):
    R, t = T[:3, :3], T[:3, 3]
    C = -R.T @ t
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    e = cv2.Canny(cv2.GaussianBlur(g, (3, 3), 0), 40, 120)
    ys, xs = np.nonzero(e)
    ann2 = json.load(open('idea-stage/pilots/mit76_annotation.json'))['image']
    P2 = np.array([[p['x'], p['y']] for p in ann2['points']])

    def fl(A, B, rad=2.5):
        dd = B - A; L = np.linalg.norm(dd); u = dd / L
        rel = np.stack([xs - A[0], ys - A[1]], 1)
        tt = rel @ u; pp = np.abs(rel[:, 0] * u[1] - rel[:, 1] * u[0])
        m = (pp < rad) & (tt > -2) & (tt < L + 2)
        if m.sum() < 15:
            return None
        Q = np.stack([xs[m], ys[m]], 1).astype(float)
        c = Q.mean(0)
        _, _, vt = np.linalg.svd(Q - c, full_matrices=False)
        return c, vt[0]

    def li(l1, l2):
        (c1, u1), (c2, u2) = l1, l2
        den = u1[0] * u2[1] - u1[1] * u2[0]
        if abs(den) < 1e-6:
            return None
        tt = ((c2 - c1)[0] * u2[1] - (c2 - c1)[1] * u2[0]) / den
        return c1 + tt * u1

    L = [fl(P2[ids[k]], P2[ids[(k + 1) % 4]]) for k in range(4)]
    out = []
    for k in range(4):
        X2 = li(L[(k - 1) % 4], L[k])
        dr = R.T @ np.array([(X2[0] - K[0, 2]) / K[0, 0],
                             (X2[1] - K[1, 2]) / K[1, 1], 1.0])
        dr /= np.linalg.norm(dr)
        lam = (h_rim - UP @ C) / (UP @ dr)
        out.append(C + lam * dr)
    return np.array(out)


def evaluate(C, P):
    D = np.linalg.norm(P[:, None] - C[None], axis=2)
    r, c = linear_sum_assignment(D)
    return [float(v) for v in D[r, c]]


def main():
    img, cloud, K, T = E.load(0)
    ann = np.array(json.load(open('idea-stage/pilots/mit76_cloud3d_annotation.json'))['cloud3d']['points'])
    bins = E.bin_components(img, cloud, K, T)
    res = {}
    CL, htopL = side_prism(bins['left'], None)
    errsL = evaluate(CL, ann[[4, 5, 6, 7]])
    res['left'] = dict(method='side-plane prism', h_rim=round(float(htopL), 3),
                       corners=[round(v, 3) for v in errsL],
                       mean=round(float(np.mean(errsL)), 3))
    # right: image-side element corners + shared rim height
    CR = image_corners([10, 11, 12, 13], img, K, T, htopL)
    errsR = evaluate(CR, ann[[9, 10, 11, 14]])
    res['right'] = dict(method='2D element + shared rim height', h_rim=round(float(htopL), 3),
                        corners=[round(v, 3) for v in errsR],
                        mean=round(float(np.mean(errsR)), 3))
    print(json.dumps(res, indent=1))
    json.dump(res, open('experiments/freereg_sparse_match/e13_prism_model.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
