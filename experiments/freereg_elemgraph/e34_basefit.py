"""E34: right-bin base by SIZE PRIOR + ground plane (review's D first).

Prior from the LEFT bin (same model): base 0.452 x 0.277 m, ground normal UP.
Search over (centre on the ground, yaw) to maximise support of the right bin's
near-ground points; ban pulling in neighbours by scoring on points only.
"""
import json
import sys

import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
import experiments.freereg_elemgraph.e14_nodes as N  # noqa: E402
import experiments.freereg_elemgraph.e15_chain as C  # noqa: E402
import experiments.freereg_sparse_match.e13_element_rect as E13  # noqa: E402
from scipy.optimize import linear_sum_assignment

UP = N.UP


def main():
    img, cloud, K, T = N.load_pair(0)
    A = N.ann_cloud()
    g = C.ground_plane(cloud); ng, dg = g[0], g[1]
    bins = E13.bin_components(img, cloud, K, T)
    X = bins['right']
    h = X @ ng
    near = X[np.abs(h - dg) < 0.10]          # points within 10 cm of the floor
    print('near-ground points', len(near))
    e1 = np.cross(ng, [0, 0, 1.0]); e1 /= np.linalg.norm(e1); e2 = np.cross(ng, e1)
    P2 = np.stack([(near - near.mean(0)) @ e1, (near - near.mean(0)) @ e2], 1)
    # prior from the LEFT bin (same model)
    LB = A[[4, 5, 6, 7]]; LW = A[[1, 2, 3, 15]]
    w_l = float(np.linalg.norm(LW[1] - LW[0])); h_l = float(np.linalg.norm(LW[2] - LW[0]))
    w, hgt = min(w_l, h_l), max(w_l, h_l)
    print('size prior from the left bin: %.3f x %.3f m' % (w, hgt))
    c0 = near.mean(0)
    best = None
    for cx in np.linspace(-0.25, 0.25, 26):
        for cy in np.linspace(-0.25, 0.25, 26):
            for th in np.radians(np.arange(0, 180, 10)):
                R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
                Q = (P2 - np.array([cx, cy])) @ R
                inside = (np.abs(Q[:, 0]) <= w / 2 + 0.02) & (np.abs(Q[:, 1]) <= hgt / 2 + 0.02)
                # support: inside points near the boundary (a hollow base ring)
                bd = np.minimum(np.abs(np.abs(Q[:, 0]) - w / 2), np.abs(np.abs(Q[:, 1]) - hgt / 2))
                score = float(np.sum(inside & (bd < 0.03))) - 0.5 * float(np.sum(~inside & (bd < 0.03)))
                if best is None or score > best[0]:
                    best = (score, cx, cy, th)
    sc, cx, cy, th = best
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    ctr = c0 + cx * e1 + cy * e2
    ctr = ctr + (dg - ng @ ctr) * ng
    corners2 = np.array([[-w / 2, -hgt / 2], [w / 2, -hgt / 2], [w / 2, hgt / 2], [-w / 2, hgt / 2]])
    Cs = np.array([ctr + (R @ p)[0] * e1 + (R @ p)[1] * e2 for p in corners2])
    P = A[[8, 12, 13, 16]]
    D = np.linalg.norm(P[:, None] - Cs[None], axis=2)
    r, cc = linear_sum_assignment(D)
    errs = D[r, cc]
    out = dict(n_near=int(len(near)), prior=[round(w, 3), round(hgt, 3)], score=round(sc, 1),
               yaw_deg=round(float(np.degrees(th)), 1),
               base_err=[round(float(v), 3) for v in errs], mean=round(float(errs.mean()), 3))
    print(json.dumps(out, indent=1))
    json.dump(out, open('experiments/freereg_elemgraph/e34_basefit.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
