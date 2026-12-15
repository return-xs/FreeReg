"""E16: element contour by connecting points, minimising non-endpoint segment crossings.

User's idea: connect points (preferably co-planar) so that the number of segment
crossings -- intersections NOT at a shared endpoint -- is as small as possible;
the resulting graph traces the (complete or partial) element contour.

Two formulations are compared, because "minimise crossings" alone is NOT enough:
  (a) all edges, min crossings        -> a triangulation has ZERO crossings, so
      the objective is satisfied trivially and selects nothing;
  (b) degree-2 cycle (contour), then  -> this is the meaningful objective: among
      all cycles through the points, prefer fewer crossings, then shorter total
      length (a smoothness/length prior).  For n<=8 this is solved exhaustively.
Points are grouped by a plane (co-planarity is the user's constraint), projected
to that plane's 2D basis, and crossings are counted in 2D.
"""
import itertools
import json
import sys

import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
import experiments.freereg_elemgraph.e14_nodes as N  # noqa: E402


def plane_basis(P):
    m = P.mean(0)
    _, _, vt = np.linalg.svd(P - m, full_matrices=False)
    return m, vt[0], vt[1], vt[2], float(np.sqrt(np.mean(((P - m) @ vt[2]) ** 2)))


def to2d(P, m, e1, e2):
    return np.stack([(P - m) @ e1, (P - m) @ e2], 1)


def _orient(a, b, c):
    return np.sign((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))


def crosses(a, b, c, d, eps=1e-9):
    """Proper crossing (interiors).  Shared endpoints and collinear touching do
    NOT count -- exactly the user's rule."""
    if len({tuple(a), tuple(b), tuple(c), tuple(d)}) < 4:
        return False
    o1, o2 = _orient(a, b, c), _orient(a, b, d)
    o3, o4 = _orient(c, d, a), _orient(c, d, b)
    return o1 * o2 < -eps and o3 * o4 < -eps


def n_crossings(edges, P2):
    k = 0
    for i in range(len(edges)):
        a, b = P2[edges[i][0]], P2[edges[i][1]]
        for j in range(i + 1, len(edges)):
            c, d = P2[edges[j][0]], P2[edges[j][1]]
            k += int(crosses(a, b, c, d))
    return k


def best_cycle(P2):
    n = len(P2)
    if n < 3:
        return None
    best = None
    for perm in itertools.permutations(range(1, n)):
        for seq in ((0,) + perm,):
            edges = [(seq[k], seq[(k + 1) % n]) for k in range(n)]
            # a cycle and its reverse are the same; canonicalise to avoid double work
            if edges[0][0] != 0:
                continue
            c = n_crossings(edges, P2)
            L = float(sum(np.linalg.norm(P2[u] - P2[v]) for u, v in edges))
            key = (c, L)
            if best is None or key < best[0]:
                best = (key, edges)
    return best


def run():
    A = N.ann_cloud()
    P2i = N.ann_image()
    res = {}
    fig_data = []
    for code, e in N.ELEMENTS.items():
        c = e['cld']
        P = A[c]
        if len(P) < 3:
            res[code] = dict(n=len(P), skipped='fewer than 3 points (no contour)')
            print(code, res[code]); continue
        m, e1, e2, n, rms = plane_basis(P)
        Q = to2d(P, m, e1, e2)
        bc = best_cycle(Q)
        # (a) the trivial formulation: a triangulation has zero crossings
        tri = [(i, j) for i in range(len(P)) for j in range(i + 1, len(P))][:6]
        res[code] = dict(n=len(P), plane_rms=round(rms, 4),
                         cycle_crossings=int(bc[0][0]) if bc else None,
                         cycle_length=round(float(bc[0][1]), 3) if bc else None,
                         cycle=[list(x) for x in bc[1]] if bc else None,
                         all_pairs_crossings=int(n_crossings(
                             [(i, j) for i in range(len(P)) for j in range(i + 1, len(P))], Q)),
                         anno_edges_n=len(e['cld']) - 1)
        fig_data.append((code, Q, bc[1] if bc else [], P, m, e1, e2, rms))
        print(code, res[code])
    json.dump(res, open('experiments/freereg_elemgraph/e16_contour.json', 'w'), indent=2)

    # ---- visualisation: cloud-plane contours + the image-side contours
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, len(fig_data), figsize=(4.0 * len(fig_data), 4.0))
    for ax, (code, Q, cyc, P, m, e1, e2, rms) in zip(np.atleast_1d(axs), fig_data):
        for i in range(len(Q)):
            for j in range(i + 1, len(Q)):
                ax.plot([Q[i, 0], Q[j, 0]], [Q[i, 1], Q[j, 1]], '-', color='#e5e7eb', lw=0.8)
        for u, v in cyc:
            ax.plot([Q[u, 0], Q[v, 0]], [Q[u, 1], Q[v, 1]], '-o', color='#0f766e', lw=2)
        ax.set_title(f'{code}: min-crossing cycle (rms {rms*100:.1f} cm)')
        ax.set_aspect('equal'); ax.axis('off')
    plt.tight_layout()
    plt.savefig('idea-stage/figures/e16_contour_cloud.png', dpi=150, bbox_inches='tight')
    print('saved idea-stage/figures/e16_contour_cloud.png')
    return res


if __name__ == '__main__':
    run()
