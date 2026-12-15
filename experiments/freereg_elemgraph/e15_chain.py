"""E15 chain: ground element + bin side planes -> vertical edges -> top/base corners.

Pose-free on the cloud side except for the bin point selection (which uses the
GT pose through e13_element_rect.bin_components -- an oracle label, as in every
E13/E14 run).

For each bin:
  side planes      : RANSAC on the bin's own points, |n.UP| < 0.2
  vertical edges   : adjacent side-plane pairs (60..120 deg), the line n1 x n2
  top corners      : edge x lid plane   (lid plane fitted robustly on the lid band)
  base corners     : edge x GROUND plane (the ground is its own element: the
                     largest |n.UP|>0.9 plane in the whole cloud)
Corners are compared to the annotated identities; the pose is then solved from
the element centroids as in E14.
"""
import json
import sys

import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
import experiments.freereg_elemgraph.e14_nodes as N  # noqa: E402
import experiments.freereg_elemgraph.e14_match as M  # noqa: E402
import experiments.freereg_sparse_match.diag_planes_depth as dpd  # noqa: E402
import experiments.freereg_sparse_match.e13_element_rect as E13  # noqa: E402

UP = N.UP


def ground_plane(cloud):
    """The ground as an ELEMENT: the largest plane whose normal is ~UP."""
    best = None
    for n, d, cnt in dpd.ransac_planes(cloud, 0.02, 800, 800, 10):
        if abs(n @ UP) < 0.9:
            continue
        if best is None or cnt > best[0]:
            best = (cnt, n, d)
    if best is None:
        return None
    cnt, n, d = best
    # RANSAC gives n.x + d = 0; refit the offset on the inliers and use n.x = d_p
    P = cloud[np.abs(cloud @ n + d) < 0.02]
    n = n if n @ UP > 0 else -n
    return (n, float(n @ P.mean(0)), cnt)


def lid_plane(X):
    h = X @ UP
    band = X[np.abs(h - np.percentile(h, 97)) < 0.05]
    m = band.mean(0)
    _, _, vt = np.linalg.svd(band - m, full_matrices=False)
    n = vt[-1] if vt[-1] @ UP > 0 else -vt[-1]
    r = np.abs((band - m) @ n)
    band = band[r < max(3 * np.median(r), 0.010)]
    m = band.mean(0)
    _, _, vt = np.linalg.svd(band - m, full_matrices=False)
    n = vt[-1] if vt[-1] @ UP > 0 else -vt[-1]
    return n, float(n @ m)


def vertical_edges(X, min_inl=120):
    pls = [(n, d, c) for n, d, c in dpd.ransac_planes(X, 0.02, min_inl, 600, 10)
           if abs(n @ UP) < 0.2]
    out = []
    for i in range(len(pls)):
        for j in range(i + 1, len(pls)):
            n1, d1, _ = pls[i]
            n2, d2, _ = pls[j]
            ang = float(np.degrees(np.arccos(np.clip(abs(n1 @ n2), -1, 1))))
            if not (60 <= ang <= 120):
                continue
            if abs(np.linalg.det(np.vstack([n1, n2, UP]))) < 1e-6:
                continue
            out.append((n1, d1, n2, d2, ang))
    return pls, out


def corner_on(line, n_plane, d_plane):
    n1, d1, n2, d2, _ = line
    A = np.vstack([n1, n2, n_plane])
    if abs(np.linalg.det(A)) < 1e-9:
        return None
    return np.linalg.solve(A, np.array([-d1, -d2, d_plane]))


def main(pi=0):
    img, cloud, K, T = N.load_pair(pi)
    A = N.ann_cloud()
    E = N.ELEMENTS
    gp = ground_plane(cloud)
    print('ground element: inliers %d, offset %.3f, |n.UP| %.3f'
          % (gp[2], gp[1], abs(gp[0] @ UP)))
    bins = E13.bin_components(img, cloud, K, T)
    res = {}
    for name, top, base, side in (('left', 'LB', 'LW', 'left'), ('right', 'RB', 'RW', 'right')):
        if side not in bins:
            print(name, 'no bin points'); continue
        X = bins[side]
        nt, dt = lid_plane(X)
        pls, edges = vertical_edges(X)
        rows = []
        for e in edges:
            ct = corner_on(e, nt, dt)
            cb = corner_on(e, gp[0], gp[1])
            if ct is None or cb is None:
                continue
            et = float(np.min(np.linalg.norm(A[E[top]['cld']] - ct, axis=1)))
            eb = float(np.min(np.linalg.norm(A[E[base]['cld']] - cb, axis=1)))
            h_est = float((ct - cb) @ UP)
            rows.append(dict(ang=round(e[4], 1), top_err=round(et, 3), base_err=round(eb, 3),
                             height=round(h_est, 3), c_top=[round(v, 3) for v in ct],
                             c_base=[round(v, 3) for v in cb]))
        rows.sort(key=lambda r: r['top_err'] + r['base_err'])
        res[name] = dict(n_side_planes=len(pls), n_edges=len(edges),
                         lid_offset=round(float(dt), 3), edges=rows)
        print(name, 'side planes', len(pls), 'adjacent edges', len(edges),
              'lid offset %.3f' % dt)
        for r in rows[:3]:
            print('   ', r)
    json.dump(res, open(f'experiments/freereg_elemgraph/e15_chain_pair{pi}.json', 'w'), indent=2)
    return res


if __name__ == '__main__':
    main()
