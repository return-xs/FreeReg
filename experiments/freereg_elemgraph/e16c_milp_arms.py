"""E16c: (1) MILP contour selection, (2) three-arm comparison.

(1) MILP (scipy/HiGHS): binary edge vars x_e, point vars y_i,
    degree:  sum_{e~i} x_e = 2 y_i,  sum y_i >= 3,
    planarity: x_e + x_f <= 1 for every properly crossing pair,
    objective: sum_e len_e * (1 + 2*(1 - support_e))   [support = fraction of the
    edge within 4 px of a merged LSD segment].  This is the review's
    "crossing as constraint + observation support as data term" formulation
    (extent/corner terms omitted; reported as such).

(2) Three arms for element representation, same matcher (nearest feature vector):
      arm0  no contour  : (n_nodes, n_edges)
      arm1  edges only  : length/orientation histograms
      arm2  + topology  : arm1 + degree sequence + cycle count + mean corner angle
    Identity accuracy over the 5 annotated elements.
"""
import json
import sys

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
import experiments.freereg_elemgraph.e14_nodes as N  # noqa: E402
import experiments.freereg_elemgraph.e16_contour as C  # noqa: E402
import experiments.freereg_sparse_match.e13_elements as E13  # noqa: E402

R = 4.0


def seg_cover(a, b, segs):
    """Fraction of segment ab within R px of any merged LSD segment."""
    L = np.linalg.norm(b - a)
    if L < 1e-6:
        return 0.0
    ts = np.linspace(0.02, 0.98, max(8, int(L / 6)))
    P = a + ts[:, None] * (b - a)
    k = 0
    for p in P:
        if any(E13.seg_dist(p, s) < R for s in segs):
            k += 1
    return k / len(P)


def milp_contour(nodes, segs):
    n = len(nodes)
    if n < 3 or n > 30:
        return None
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    m = len(pairs)
    idx = {p: k for k, p in enumerate(pairs)}
    L = np.array([np.linalg.norm(nodes[j] - nodes[i]) for i, j in pairs])
    S = np.array([seg_cover(nodes[i], nodes[j], segs) for i, j in pairs])
    w = L * (1.0 + 2.0 * (1.0 - S))
    nv = m + n                      # x_e then y_i
    cost = np.r_[w, np.zeros(n)]
    rows, lb, ub = [], [], []
    for i in range(n):
        r = np.zeros(nv)
        for k, (a, b) in enumerate(pairs):
            if a == i or b == i:
                r[k] = 1.0
        r[m + i] = -2.0
        rows.append(r); lb.append(0); ub.append(0)
    r = np.zeros(nv); r[m:] = 1.0
    rows.append(r); lb.append(3); ub.append(np.inf)
    for i in range(m):
        for j in range(i + 1, m):
            if C.crosses(nodes[pairs[i][0]], nodes[pairs[i][1]],
                         nodes[pairs[j][0]], nodes[pairs[j][1]]):
                r = np.zeros(nv); r[i] = 1.0; r[j] = 1.0
                rows.append(r); lb.append(-np.inf); ub.append(1)
    res = milp(c=cost, constraints=LinearConstraint(np.array(rows), lb, ub),
               integrality=np.ones(nv), bounds=Bounds(0, 1),
               options=dict(time_limit=20.0))
    if res.x is None:
        return None
    x = np.round(res.x[:m]).astype(int)
    chosen = [pairs[k] for k in range(m) if x[k]]
    return dict(n_nodes=int(n), n_edges=int(sum(x)), edges=[[int(a), int(b)] for a, b in chosen],
                crossings=int(C.n_crossings(chosen, nodes)),
                mean_support=float(np.mean([S[idx[tuple(sorted(p))]] for p in chosen])) if chosen else 0.0,
                length=float(sum(L[idx[tuple(sorted(p))]] for p in chosen)))


def features(nodes, edges):
    if not edges:
        return dict(n_nodes=len(nodes), n_edges=0, ln=np.zeros(0), ang=np.zeros(0),
                    deg=np.zeros(len(nodes)), edges=[], nodes=nodes)
    ang = []
    ln = []
    deg = np.zeros(len(nodes))
    for a, b in edges:
        v = nodes[b] - nodes[a]
        ang.append(np.degrees(np.arctan2(v[1], v[0])) % 180)
        ln.append(np.linalg.norm(v))
        deg[a] += 1; deg[b] += 1
    return dict(n_nodes=len(nodes), n_edges=len(edges), ln=np.array(ln), ang=np.array(ang),
                deg=deg, edges=edges, nodes=nodes)


def arm_vec(f, arm):
    if arm == 0:
        return np.array([f['n_nodes'], f['n_edges']], float)
    ne = max(f['n_edges'], 1)
    h_l = np.histogram(f['ln'], bins=4, range=(0, 1.5))[0] / ne
    h_a = np.histogram(f['ang'], bins=4, range=(0, 180))[0] / ne
    v = np.r_[h_l, h_a]
    if arm == 1:
        return v
    # topology: degree histogram + cycles (edges - nodes + components)
    deg_h = np.histogram(f['deg'], bins=[0, 1, 2, 3, 9])[0] / max(f['n_nodes'], 1)
    return np.r_[v, deg_h, (f['n_edges'] - f['n_nodes'] + 1.0)]


def main():
    img, cloud, K, T = N.load_pair(0)
    P2 = N.ann_image()
    segs = E13.merge_segments(E13.lsd_multichannel(img))
    out = {'milp': {}, 'arms': {}}
    # candidates: LSD nodes near each element's 2D quad, plus the annotated corners
    seg_pts = np.array([[s[0], s[1]] for s in segs] + [[s[2], s[3]] for s in segs])
    for code, e in N.ELEMENTS.items():
        if e['type'] != 'quad':
            continue
        Q = P2[e['img']]
        lo, hi = Q.min(0) - 18, Q.max(0) + 18
        cand = [p for p in seg_pts if lo[0] <= p[0] <= hi[0] and lo[1] <= p[1] <= hi[1]]
        cand = np.array(cand + list(Q), float)
        # dedupe within 6 px
        keep = []
        for p in cand:
            if all(np.linalg.norm(p - q) > 6 for q in keep):
                keep.append(p)
        nodes = np.array(keep, float)
        r = milp_contour(nodes, segs)
        out['milp'][code] = r
        if r:
            hit = sum(1 for q in Q if min(np.linalg.norm(nodes[a] - q) for a, b in r['edges']) < 8)
            out['milp'][code]['anno_corners_on_contour'] = int(hit)
        print(code, 'cands', len(nodes), r)
        # three arms: the element graph = contour edges (arm2) / all LSD edges (arm1) / none
        all_edges = [(i, j) for i in range(len(nodes)) for j in range(i + 1, len(nodes))
                     if np.linalg.norm(nodes[i] - nodes[j]) < 60]
        out['arms'].setdefault(code, {})['n_cand'] = len(nodes)
        out['arms'][code]['arm0'] = arm_vec(features(nodes, []), 0).tolist()
        out['arms'][code]['arm1'] = arm_vec(features(nodes, all_edges), 1).tolist()
        out['arms'][code]['arm2'] = arm_vec(features(nodes, r['edges'] if r else all_edges), 2).tolist()

    # identity accuracy: nearest feature among the 4 elements
    codes = [c for c in ('LB', 'RB', 'LW', 'RW') if c in out['arms']]
    acc = {}
    for arm in (0, 1, 2):
        ok = 0
        for a in codes:
            va = np.array(out['arms'][a][f'arm{arm}'])
            best = None
            for b in codes:
                vb = np.array(out['arms'][b][f'arm{arm}'])
                d = np.linalg.norm(va - vb) if len(va) == len(vb) else 9
                if best is None or d < best[0]:
                    best = (d, b)
            ok += int(best[1] == a)
        acc[f'arm{arm}'] = f'{ok}/{len(codes)}'
    out['arms']['identity_accuracy'] = acc
    print('identity accuracy', acc)
    json.dump(out, open('experiments/freereg_elemgraph/e16c_milp_arms.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
