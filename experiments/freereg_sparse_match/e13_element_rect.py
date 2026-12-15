"""E13: 3D rectangular element model that predicts the four bin-top corners.

Fix over the previous attempt: do not take a height-percentile slab (it picks the
lid/handle and the min-area rectangle is elongated).  Instead
  1. find the top rim as a thin band around the dominant top height;
  2. fit the rim plane and work in its 2D basis;
  3. fit the rectangle loop with RANSAC lines (4 sides), completing occluded
     sides with the body's cross-section (parallel/equal constraint);
  4. corners = rectangle in the rim plane, compared one-to-one to the frozen
     identities (left top {4,5,6,7}, right top {9,10,11,14} in the cleaned JSON).
"""
import json
import sys

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
import experiments.freereg_sparse_match.diag_planes_depth as dpd  # noqa: E402

UP = np.array([0.05, 0.87, 0.5]); UP /= np.linalg.norm(UP)


def load(pi=0):
    d = np.load(f'idea-stage/pilots/e5v3/{pi}.npz', allow_pickle=True)
    return d['image'], d['cloud'], d['K'], d['T']


def bin_components(img, cloud, K, T):
    img_h, img_w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    hue, sat, val = hsv[:, :, 0].astype(int), hsv[:, :, 1].astype(int), hsv[:, :, 2].astype(int)
    blue = ((hue > 90) & (hue < 140) & (sat > 70) & (val > 25)).astype(np.uint8)
    blue = cv2.morphologyEx(blue, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, cent = cv2.connectedComponentsWithStats(blue, 8)
    comps = sorted([(st[i, 4], i) for i in range(1, n)
                    if cent[i, 0] < 500 and st[i, 4] > 3000], reverse=True)[:2]
    Y = cloud @ T[:3, :3].T + T[:3, 3]
    z = Y[:, 2]
    u = np.round(K[0, 0] * Y[:, 0] / np.maximum(z, 1e-6) + K[0, 2]).astype(int)
    v = np.round(K[1, 1] * Y[:, 1] / np.maximum(z, 1e-6) + K[1, 2]).astype(int)
    ok = (z > 0.1) & (u >= 0) & (u < img_w) & (v >= 0) & (v < img_h)
    # visibility: keep only the nearest surface (z-buffer at the RGB pose), so the
    # wall behind a bin does not join the bin's component
    from cn_crossmodal_pilot import render_depth
    zbuf = render_depth(cloud, K, T, img_h, img_w, splat=1)
    ok &= np.abs(z - zbuf[np.clip(v, 0, img_h - 1), np.clip(u, 0, img_w - 1)]) < 0.05
    idx = np.nonzero(ok)[0]
    out = {}
    for area, ci in comps:
        m = (lab == ci)
        inside = m[np.clip(v[idx], 0, img_h - 1), np.clip(u[idx], 0, img_w - 1)]
        sel = ok.copy(); sel[idx[~inside]] = False
        X = cloud[sel]
        if len(X) < 200:
            continue
        out['left' if cent[ci, 0] < 300 else 'right'] = X
    return out


def top_rim_band(X, frac=0.12):
    h = X @ UP
    hi = np.percentile(h, 98)
    # dominant height in the top part (rim), not the max (handle)
    top = h[h > hi - 0.35]
    hist, edges = np.histogram(top, bins=20)
    k = int(np.argmax(hist))
    c = 0.5 * (edges[k] + edges[k + 1])
    band = X[np.abs(h - c) < 0.035]
    return band, c


def fit_rect_loop(P2):
    """RANSAC lines on the 2D rim points, then a rectangle from the 4 sides.
    Missing sides are completed by mirroring the opposite side through the centre."""
    rng = np.random.default_rng(0)
    lines = []
    for _ in range(400):
        i, j = rng.choice(len(P2), 2, replace=False)
        p, q = P2[i], P2[j]
        d = q - p
        L = np.linalg.norm(d)
        if L < 0.05:
            continue
        n = np.array([-d[1], d[0]]) / L
        dist = np.abs((P2 - p) @ n)
        inl = dist < 0.01
        if inl.sum() < 15:
            continue
        # refit
        Q = P2[inl]
        m = Q.mean(0)
        _, _, vt = np.linalg.svd(Q - m, full_matrices=False)
        u = vt[0]; n = np.array([-u[1], u[0]])
        lines.append((n, n @ m, inl.sum(), u))
    lines.sort(key=lambda x: -x[2])
    keep = []
    for n, c, cnt, u in lines:
        if all(abs(n @ n2) < 0.97 or abs(c - c2) > 0.01 for n2, c2, _, _ in keep):
            keep.append((n, c, cnt, u))
    # dominant orthogonal pair
    best = None
    for i in range(len(keep)):
        for j in range(i + 1, len(keep)):
            a = abs(keep[i][3] @ keep[j][3])
            score = (keep[i][2] + keep[j][2]) * (a < 0.2)
            if best is None or score > best[0]:
                best = (score, keep[i][3], keep[j][3])
    if best is None:
        return None
    u = best[1] / np.linalg.norm(best[1])
    v = np.array([-u[1], u[0]])
    A = np.stack([P2 @ u, P2 @ v], 1)
    lo = np.percentile(A, 2, axis=0)
    hi = np.percentile(A, 98, axis=0)
    c2 = (lo + hi) / 2
    w = hi - lo
    corners2 = np.array([[c2[0] - w[0] / 2, c2[1] - w[1] / 2],
                         [c2[0] + w[0] / 2, c2[1] - w[1] / 2],
                         [c2[0] + w[0] / 2, c2[1] + w[1] / 2],
                         [c2[0] - w[0] / 2, c2[1] + w[1] / 2]])
    return corners2, u, v, w, c2


def main():
    img, cloud, K, T = load(0)
    ann = np.array(json.load(open('idea-stage/pilots/mit76_cloud3d_annotation.json'))['cloud3d']['points'])
    groups = {'left': [4, 5, 6, 7], 'right': [9, 10, 11, 14]}
    bins = bin_components(img, cloud, K, T)
    res = {}
    for name, X in bins.items():
        band, h0 = top_rim_band(X)
        m = band.mean(0)
        _, _, vt = np.linalg.svd(band - m, full_matrices=False)
        e1, e2 = vt[0], vt[1]
        P2 = np.stack([(band - m) @ e1, (band - m) @ e2], 1)
        out = fit_rect_loop(P2)
        if out is None:
            print(name, 'rect fit failed'); res[name] = None; continue
        corners2, u, v, w, c2 = out
        C = np.array([m + p[0] * e1 + p[1] * e2 for p in corners2])
        P = ann[groups[name]]
        D = np.linalg.norm(P[:, None] - C[None], axis=2)
        r, cc = linear_sum_assignment(D)
        errs = D[r, cc]
        res[name] = dict(rect=[round(float(x), 3) for x in w],
                         errs=[round(float(e), 3) for e in errs],
                         mean=round(float(errs.mean()), 3))
        print(name, 'band', len(band), 'h', round(float(h0), 2),
              'rect', np.round(w, 3), 'corners_err', np.round(errs, 3),
              'mean', round(float(errs.mean()), 3))
    json.dump(res, open('experiments/freereg_sparse_match/e13_rect_model.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
