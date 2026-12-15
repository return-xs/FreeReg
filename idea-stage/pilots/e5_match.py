"""E5 matching: edge tokens with structural (depth-relation) descriptors.

For each pair, using the GT-pose render as the favourable case:
  - tokens: image edge pixels and cloud edge pixels (every few px);
  - descriptor: two-sided depth contrast (log ratio), edge orientation, and a
    normalised local depth patch — no appearance, no external matcher;
  - match with orientation gating + mutual NN;
  - score against the GT projection of the cloud edge pixel.

This tests the IVR-E premise: can the structural relation of an edge, not its
appearance, identify the corresponding edge across the two modalities?
"""
import json
import sys

import cv2
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, 'idea-stage/pilots')

ROOT = 'idea-stage/pilots/e5'


def orient_map(edge):
    gy, gx = np.gradient(edge.astype(np.float32))
    return np.arctan2(gy, gx)


def descriptors(depth, edge, ys, xs, step=3):
    gy, gx = np.gradient(depth.astype(np.float32))
    n = np.stack([gx[ys, xs], gy[ys, xs]], 1)
    nn = np.linalg.norm(n, axis=1, keepdims=True)
    n = n / np.maximum(nn, 1e-6)
    H, W = depth.shape
    a = depth[np.clip(np.round(ys - step * n[:, 1]).astype(int), 0, H - 1),
              np.clip(np.round(xs - step * n[:, 0]).astype(int), 0, W - 1)]
    b = depth[np.clip(np.round(ys + step * n[:, 1]).astype(int), 0, H - 1),
              np.clip(np.round(xs + step * n[:, 0]).astype(int), 0, W - 1)]
    lc = np.log(np.maximum(a, 1e-6) / np.maximum(b, 1e-6))
    # local 7x7 depth patch, normalised by its median
    patch = []
    for dy in range(-3, 4):
        for dx in range(-3, 4):
            yy = np.clip(ys + dy, 0, H - 1)
            xx = np.clip(xs + dx, 0, W - 1)
            patch.append(depth[yy, xx])
    P = np.stack(patch, 1)
    P = P / np.maximum(np.median(P, axis=1, keepdims=True), 1e-6)
    ori = orient_map(edge)[ys, xs]
    ori_vec = np.stack([np.cos(2 * ori), np.sin(2 * ori)], 1)  # orientation mod pi
    feat = np.hstack([lc[:, None] * 2.0, ori_vec, P * 0.5])
    return feat


def main():
    rows = []
    for pi in range(7):
        d = np.load(f'{ROOT}/{pi}.npz')
        e_img, e_cl = d['edge_img'], d['edge_cloud']
        da3, dr = d['da3'], d['render_depth']
        u, v, ok = d['proj_uv'][:, 0], d['proj_uv'][:, 1], d['proj_ok']
        yi, xi = np.nonzero(e_img)
        yc, xc = np.nonzero(e_cl)
        # subsample
        si = np.linspace(0, len(xi) - 1, min(3000, len(xi))).astype(int)
        sc = np.linspace(0, len(xc) - 1, min(3000, len(xc))).astype(int)
        yi, xi = yi[si], xi[si]
        yc, xc = yc[sc], xc[sc]
        Fi = descriptors(da3, e_img, yi, xi)
        Fc = descriptors(dr, e_cl, yc, xc)
        Fi = Fi / np.linalg.norm(Fi, axis=1, keepdims=True)
        Fc = Fc / np.linalg.norm(Fc, axis=1, keepdims=True)
        S = Fi @ Fc.T
        best_c = S.argmax(1)
        best_i = S.argmax(0)
        pairs = [(i, int(best_c[i]), S[i, best_c[i]]) for i in range(len(xi))
                 if best_i[best_c[i]] == i]
        # GT: cloud edge pixel -> 3D -> image
        Y = np.stack([xc, yc], 1)
        good = 0
        used = set()
        for i, c, s in pairs:
            if c in used:
                continue
            used.add(c)
            # project cloud edge (c) to image
            # find its entry in proj arrays: xc/yc are render pixels; recompute
            z = dr[yc[c], xc[c]]
            Xc = np.array([[0, 0, 0]], np.float64)
            Xw = (np.array([[(xc[c] - d['K'][0, 2]) / d['K'][0, 0] * z,
                             (yc[c] - d['K'][1, 2]) / d['K'][1, 1] * z, z]]) -
                  d['T'][:3, 3]) @ d['T'][:3, :3]
            Yc = Xw @ d['T'][:3, :3].T + d['T'][:3, 3]
            if Yc[0, 2] <= 0:
                continue
            uu = d['K'][0, 0] * Yc[0, 0] / Yc[0, 2] + d['K'][0, 2]
            vv = d['K'][1, 1] * Yc[0, 1] / Yc[0, 2] + d['K'][1, 2]
            if np.hypot(uu - xi[i], vv - yi[i]) < 5:
                good += 1
        rows.append(dict(pair=pi, n_i=len(xi), n_c=len(xc), n_pairs=len(pairs),
                         good=good, precision=good / max(len(pairs), 1)))
        print(json.dumps(rows[-1]), flush=True)
    json.dump(rows, open(f'{ROOT}/e5_match.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
