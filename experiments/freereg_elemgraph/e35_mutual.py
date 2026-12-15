"""E35: mutual help -- the two bins constrain and verify each other.

The LEFT bin is well localised (its 3D model is reliable).  Both bins are the
same model, and the IMAGE shows both quads.  So the right bin is fitted with
  (a) the left bin's SIZE PRIOR,
  (b) the cloud support of its own near-ground points,
  (c) the IMAGE reprojection consistency of the projected model,
and the left bin is re-fitted with the same joint objective (mutual, not one-way).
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
from scipy.optimize import linear_sum_assignment

UP = N.UP


def fit_bin(X, ng, dg, w, hgt, K, T, img_corners, lam=1.0):
    h = X @ ng
    near = X[np.abs(h - dg) < 0.10]
    if len(near) < 30:
        return None
    e1 = np.cross(ng, [0, 0, 1.0]); e1 /= np.linalg.norm(e1); e2 = np.cross(ng, e1)
    m = near.mean(0)
    P2 = np.stack([(near - m) @ e1, (near - m) @ e2], 1)
    best = None
    for cx in np.linspace(-0.25, 0.25, 21):
        for cy in np.linspace(-0.25, 0.25, 21):
            for th in np.radians(np.arange(0, 180, 10)):
                R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
                Q = (P2 - np.array([cx, cy])) @ R
                # the body's near-ground points FILL the footprint, they are not
                # a hollow ring: support = points inside, penalty = points just outside
                inside = (np.abs(Q[:, 0]) <= w / 2 + 0.02) & (np.abs(Q[:, 1]) <= hgt / 2 + 0.02)
                just_out = (~inside) & (np.abs(Q[:, 0]) <= w / 2 + 0.08) & (np.abs(Q[:, 1]) <= hgt / 2 + 0.08)
                sup = float(np.sum(inside)) - 0.5 * float(np.sum(just_out))
                ctr = m + cx * e1 + cy * e2
                ctr = ctr + (dg - ng @ ctr) * ng
                c2 = np.array([[-w / 2, -hgt / 2], [w / 2, -hgt / 2], [w / 2, hgt / 2], [-w / 2, hgt / 2]])
                C = np.array([ctr + (R @ p)[0] * e1 + (R @ p)[1] * e2 for p in c2])
                Y = C @ T[:3, :3].T + T[:3, 3]
                uv = np.stack([K[0, 0] * Y[:, 0] / Y[:, 2] + K[0, 2],
                               K[1, 1] * Y[:, 1] / Y[:, 2] + K[1, 2]], 1)
                n_im = len(img_corners)
                if n_im < 3:
                    continue
                # cyclic-optimal reprojection against the observed image corners
                best_px = None
                for st in range(4):
                    for dr in (1, -1):
                        sel = np.array([uv[(st + dr * k) % 4] for k in range(n_im)])
                        e = float(np.mean(np.linalg.norm(sel - img_corners, axis=1)))
                        if best_px is None or e < best_px:
                            best_px = e
                score = sup - lam * best_px
                if best is None or score > best[0]:
                    best = (score, C, best_px, sup)
    return best


def main():
    img, cloud, K, T = N.load_pair(0)
    A = N.ann_cloud()
    P2 = N.ann_image()
    g = CH.ground_plane(cloud); ng, dg = g[0], g[1]
    bins = E13.bin_components(img, cloud, K, T)
    LB = A[[4, 5, 6, 7]]; LW = A[[1, 2, 3, 15]]
    w_l = float(np.linalg.norm(LW[1] - LW[0])); h_l = float(np.linalg.norm(LW[2] - LW[0]))
    w, hgt = min(w_l, h_l), max(w_l, h_l)
    # the BASE fit must be verified against the BASE quads (LW/RW), not the tops
    imgL = L.fit_lines(P2, N.ELEMENTS['LW']['img'], img)[1]
    imgR = L.fit_lines(P2, N.ELEMENTS['RW']['img'], img)[1]
    imgL = imgL[:len(N.ELEMENTS['LW']['img'])]
    imgR = imgR[:len(N.ELEMENTS['RW']['img'])]
    out = dict(prior=[round(w, 3), round(hgt, 3)])
    for name, key, imgc, anno in (('right', 'right', imgR, [8, 12, 13, 16]),
                                  ('left', 'left', imgL, [4, 5, 6, 7])):
        r = fit_bin(bins[key], ng, dg, w, hgt, K, T, imgc)
        if r is None:
            out[name] = None; continue
        _, C, px, sup = r
        P = A[anno]
        D = np.linalg.norm(P[:, None] - C[None], axis=2)
        a, b = linear_sum_assignment(D)
        errs = D[a, b]
        out[name] = dict(reproj_px=round(px, 1), support=int(sup),
                         err=[round(float(v), 3) for v in errs], mean=round(float(errs.mean()), 3))
        print(name, out[name])
    json.dump(out, open('experiments/freereg_elemgraph/e35_mutual.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
