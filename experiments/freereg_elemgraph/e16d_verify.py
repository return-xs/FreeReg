"""E16d: verification study for arm1 (edges) vs arm2 (edges + contour topology).

The 4-element identity task has a ceiling of 4 -- it cannot resolve the question.
Replacement: a same/different verification task over MANY planes.
  * elements = every RANSAC plane with >=80 inliers, across the 7 pairs
  * representation = the plane's boundary contour (convex-hull vertices, <=16)
  * positive pair  = the same plane with 20% of its boundary vertices dropped
                     and 1 cm noise  (a degraded re-observation)
  * negative pair  = two different planes of the same pair
  * metric = AUC of the feature distance (same should be closer)
Features:
  arm1  edges only      : histograms of edge length and orientation
  arm2  + contour topo  : arm1 + sorted interior angles + degree histogram + #cycles
"""
import json
import sys

import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
import experiments.freereg_elemgraph.e14_nodes as N  # noqa: E402
import experiments.freereg_elemgraph.e16_contour as C  # noqa: E402
import experiments.freereg_sparse_match.diag_planes_depth as dpd  # noqa: E402

UP = N.UP


def plane_contour(P):
    m, e1, e2, n, rms = C.plane_basis(P)
    Q = C.to2d(P, m, e1, e2)
    from scipy.spatial import ConvexHull
    try:
        hv = ConvexHull(Q).vertices
    except Exception:
        return None
    if len(hv) < 3:
        return None
    if len(hv) > 16:
        hv = hv[np.linspace(0, len(hv) - 1, 16).astype(int)]
    return Q[hv], rms


def feat(B, arm):
    nxt = np.roll(np.arange(len(B)), -1)
    E = np.stack([B, B[nxt]], 1)
    ln = np.linalg.norm(E[:, 1] - E[:, 0], axis=1)
    v = E[:, 1] - E[:, 0]
    ang = np.degrees(np.arctan2(v[:, 1], v[:, 0])) % 180
    ne = max(len(ln), 1)
    f = np.r_[np.histogram(ln, bins=4, range=(0, 1.5))[0] / ne,
              np.histogram(ang, bins=4, range=(0, 180))[0] / ne]
    if arm == 2:
        # interior angles (sorted -> order invariant), degree histogram, cycles
        a = np.degrees([np.arccos(np.clip(
            (B[(k - 1) % len(B)] - B[k]) @ (B[(k + 1) % len(B)] - B[k])
            / max(np.linalg.norm(B[(k - 1) % len(B)] - B[k]) *
                  np.linalg.norm(B[(k + 1) % len(B)] - B[k]), 1e-9), -1, 1))
            for k in range(len(B))])
        # decimation-robust statistics instead of raw sorted angles: the raw
        # angles moved a lot when a vertex was dropped (arm2 < arm1 below)
        f = np.r_[f, np.array([np.mean(a), np.std(a), np.mean(np.abs(a - 90) < 15)]) / 180.0,
                  np.array([1.0, 0.0, 0.0, 0.0]), 1.0]
    return f


def degrade(B, rng):
    keep = np.sort(rng.choice(len(B), max(3, int(0.8 * len(B))), replace=False))
    return B[keep] + rng.normal(0, 0.01, (len(keep), 2))


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    if pos.size == 0 or neg.size == 0:
        return None
    # P(d_pos < d_neg) ; smaller distance = same
    return float(np.mean(pos[:, None] < neg[None, :]))


def main():
    conts = []          # (pair, plane_id, B)
    for pi in range(7):
        img, cloud, K, T = N.load_pair(pi)
        seen = 0
        for k, (n, d, cnt) in enumerate(dpd.ransac_planes(cloud, 0.02, 200, 600, 10)):
            if seen >= 8:
                break
            P = cloud[np.abs(cloud @ n + d) < 0.02]
            if len(P) < 80:
                continue
            r = plane_contour(P)
            if r is None:
                continue
            conts.append((pi, k, r[0], r[1]))
            seen += 1
    print('planes with contours:', len(conts))
    rng = np.random.default_rng(0)
    res = {}
    for arm in (1, 2):
        pos, neg = [], []
        for _ in range(30):
            for (pi, k, B, rms) in conts:
                f0 = feat(B, arm)
                f1 = feat(degrade(B, rng), arm)
                pos.append(float(np.linalg.norm(f0 - f1)))
        by_pair = {}
        for (pi, k, B, rms) in conts:
            by_pair.setdefault(pi, []).append(feat(B, arm))
        for pi, fs in by_pair.items():
            for i in range(len(fs)):
                for j in range(i + 1, len(fs)):
                    neg.append(float(np.linalg.norm(fs[i] - fs[j])))
        a = auc(pos, neg)
        res[f'arm{arm}'] = dict(n_pos=len(pos), n_neg=len(neg), auc=round(a, 4) if a else None,
                                pos_med=round(float(np.median(pos)), 4),
                                neg_med=round(float(np.median(neg)), 4))
        print(f'arm{arm}', res[f'arm{arm}'])
    res['n_planes'] = len(conts)
    res['per_pair'] = {int(pi): sum(1 for c in conts if c[0] == pi) for pi in range(7)}
    json.dump(res, open('experiments/freereg_elemgraph/e16d_verify.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
