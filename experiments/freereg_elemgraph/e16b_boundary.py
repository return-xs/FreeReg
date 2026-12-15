"""E16b: contour from MANY boundary points (not 4 annotated corners).

The 4-corner case only validated the implementation.  Here the contour is built
from the element's actual boundary points (~dozens), which is what the user's
idea is for:
  * take the element's plane points (lid band / floor footprint),
  * project to the plane's 2D basis,
  * take the boundary points (convex hull for the lid; points near the
    silhouette for the footprint),
  * order them by angle around the centroid -> a cycle,
  * count non-endpoint crossings of that cycle.
Angular ordering is O(n log n) and is provably crossing-free only for star-shaped
sets; a positive count is itself the signal that the point set is not one
element's contour (the exact exhaustive search is infeasible at n>10).
"""
import json
import sys

import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
import experiments.freereg_elemgraph.e14_nodes as N  # noqa: E402
import experiments.freereg_elemgraph.e16_contour as C  # noqa: E402
import experiments.freereg_sparse_match.e13_element_rect as E13  # noqa: E402


def boundary_cycle(P2):
    c = P2.mean(0)
    ang = np.arctan2(P2[:, 1] - c[1], P2[:, 0] - c[0])
    order = np.argsort(ang)
    cyc = [(int(order[k]), int(order[(k + 1) % len(order)])) for k in range(len(order))]
    return cyc, C.n_crossings(cyc, P2)


def main():
    img, cloud, K, T = N.load_pair(0)
    UP = N.UP
    bins = E13.bin_components(img, cloud, K, T)
    out = {}
    panels = []
    for name, hkey in (('left', 'lid'), ('right', 'lid')):
        X = bins.get(name)
        if X is None:
            continue
        h = X @ UP
        hi = np.percentile(h, 99)
        band = X[np.abs(h - hi) < 0.03]          # top boundary band
        if len(band) < 20:
            continue
        m, e1, e2, n, rms = C.plane_basis(band)
        Q = C.to2d(band, m, e1, e2)
        # boundary points only: convex-hull vertices, subsampled to <= 24
        from scipy.spatial import ConvexHull
        try:
            hv = ConvexHull(Q).vertices
        except Exception:
            continue
        if len(hv) > 24:
            hv = hv[np.linspace(0, len(hv) - 1, 24).astype(int)]
        B = Q[hv]
        cyc, k = boundary_cycle(B)
        out[name] = dict(n_boundary=int(len(B)), plane_rms=round(rms, 4),
                         crossings=int(k), cycle_len=round(float(sum(
                             np.linalg.norm(B[u] - B[v]) for u, v in cyc)), 3))
        panels.append((name, B, cyc, k))
        print(name, out[name])

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4.6))
    for ax, (name, B, cyc, k) in zip(np.atleast_1d(axs), panels):
        for i in range(len(B)):
            for j in range(i + 1, len(B)):
                ax.plot([B[i, 0], B[j, 0]], [B[i, 1], B[j, 1]], '-', color='#e5e7eb', lw=0.6)
        for u, v in cyc:
            ax.plot([B[u, 0], B[v, 0]], [B[u, 1], B[v, 1]], '-', color='#0f766e', lw=2)
        ax.scatter(B[:, 0], B[:, 1], s=18, c='#0f766e')
        ax.set_title(f'{name} lid boundary: {len(B)} pts, {k} crossings (angular order)')
        ax.set_aspect('equal'); ax.axis('off')
    plt.tight_layout()
    plt.savefig('idea-stage/figures/e16b_boundary_contour.png', dpi=150, bbox_inches='tight')
    print('saved idea-stage/figures/e16b_boundary_contour.png')
    json.dump(out, open('experiments/freereg_elemgraph/e16b_boundary.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
