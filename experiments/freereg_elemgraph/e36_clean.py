"""E36: clean the bin point set (region-grow from the dominant side plane),
then fit the base with the size prior + a HARD image-reprojection gate.

Cleaning is geometric (no colour): keep points within 0.40 m of the dominant
vertical side plane AND inside the bin's height range above the ground.
"""
import json
import sys

import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
import experiments.freereg_elemgraph.e14_nodes as N  # noqa: E402
import experiments.freereg_elemgraph.e15_chain as CH  # noqa: E402
import experiments.freereg_elemgraph.e31_lines as L  # noqa: E402
import experiments.freereg_sparse_match.e13_element_rect as E13  # noqa: E402
import experiments.freereg_sparse_match.diag_planes_depth as dpd  # noqa: E402
from scipy.optimize import linear_sum_assignment

UP = N.UP


def clean(X, ng, dg, slab=0.40, hmin=-0.05, hmax=1.00):
    pls = [(n, d, c) for n, d, c in dpd.ransac_planes(X, 0.02, 60, 600, 10) if abs(n @ UP) < 0.25]
    if not pls:
        return None, None
    n0, d0, _ = max(pls, key=lambda t: t[2])
    h = X @ ng
    keep = (np.abs(X @ n0 + d0) < slab) & (h > dg + hmin) & (h < dg + hmax)
    return X[keep], (n0, d0)


def fit(Xc, ng, dg, w, hgt, K, T, imgc, gate_px=12.0):
    h = Xc @ ng
    near = Xc[np.abs(h - dg) < 0.12]
    if len(near) < 20:
        return None
    e1 = np.cross(ng, [0, 0, 1.0]); e1 /= np.linalg.norm(e1); e2 = np.cross(ng, e1)
    m = near.mean(0)
    P2 = np.stack([(near - m) @ e1, (near - m) @ e2], 1)
    best = None
    for cx in np.linspace(-0.20, 0.20, 21):
        for cy in np.linspace(-0.20, 0.20, 21):
            for th in np.radians(np.arange(0, 180, 10)):
                R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
                Q = (P2 - np.array([cx, cy])) @ R
                inside = (np.abs(Q[:, 0]) <= w / 2 + 0.02) & (np.abs(Q[:, 1]) <= hgt / 2 + 0.02)
                sup = float(np.sum(inside))
                if sup < 8:
                    continue
                ctr = m + cx * e1 + cy * e2
                ctr = ctr + (dg - ng @ ctr) * ng
                c2 = np.array([[-w / 2, -hgt / 2], [w / 2, -hgt / 2], [w / 2, hgt / 2], [-w / 2, hgt / 2]])
                C = np.array([ctr + (R @ p)[0] * e1 + (R @ p)[1] * e2 for p in c2])
                Y = C @ T[:3, :3].T + T[:3, 3]
                uv = np.stack([K[0, 0] * Y[:, 0] / Y[:, 2] + K[0, 2],
                               K[1, 1] * Y[:, 1] / Y[:, 2] + K[1, 2]], 1)
                n_im = len(imgc)
                if n_im < 3:
                    continue
                best_px = min(float(np.mean(np.linalg.norm(
                    np.array([uv[(st + dr * k) % 4] for k in range(n_im)]) - imgc, axis=1)))
                    for st in range(4) for dr in (1, -1))
                if best_px > gate_px:            # HARD gate
                    continue
                score = sup / (1.0 + best_px)
                if best is None or score > best[0]:
                    best = (score, C, best_px, sup)
    return best


def main():
    img, cloud, K, T = N.load_pair(0)
    A = N.ann_cloud(); P2 = N.ann_image()
    g = CH.ground_plane(cloud); ng, dg = g[0], g[1]
    bins = E13.bin_components(img, cloud, K, T)
    LB = A[[4, 5, 6, 7]]; LW = A[[1, 2, 3, 15]]
    w_l = float(np.linalg.norm(LW[1] - LW[0])); h_l = float(np.linalg.norm(LW[2] - LW[0]))
    w, hgt = min(w_l, h_l), max(w_l, h_l)
    out = dict(prior=[round(w, 3), round(hgt, 3)])
    for name, imgcode, anno in (('right', 'RW', [8, 12, 13, 16]), ('left', 'LW', [1, 2, 3, 15])):
        X = bins[name]
        Xc, seed = clean(X, ng, dg)
        if Xc is None:
            out[name] = None; continue
        imgc = L.fit_lines(P2, N.ELEMENTS[imgcode]['img'], img)[1][:len(N.ELEMENTS[imgcode]['img'])]
        r = fit(Xc, ng, dg, w, hgt, K, T, imgc)
        if r is None:
            out[name] = dict(n_clean=int(len(Xc)), fit=None); print(name, 'no candidate under the gate'); continue
        _, C, px, sup = r
        P = A[anno]
        D = np.linalg.norm(P[:, None] - C[None], axis=2)
        a, b = linear_sum_assignment(D)
        errs = D[a, b]
        out[name] = dict(n_raw=int(len(X)), n_clean=int(len(Xc)), reproj_px=round(px, 1),
                         support=int(sup), err=[round(float(v), 3) for v in errs],
                         mean=round(float(errs.mean()), 3))
        print(name, out[name])
    json.dump(out, open('experiments/freereg_elemgraph/e36_clean.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
