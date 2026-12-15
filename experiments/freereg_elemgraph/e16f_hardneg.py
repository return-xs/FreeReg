"""E16f: arm1 vs arm2 with (a) noise-robust topology features and (b) hard negatives.

arm2r replaces raw angles with noise-robust descriptors:
  * sorted edge-length RATIOS (scale-free, order statistics)
  * fraction of near-right interior angles (90 +- 20 deg)
  * interior-angle std (normalised)
Hard negatives = the 5 most similar *different* planes by the arm1 feature, i.e.
the confusable pairs, which is where a topology term must earn its keep.
"""
import json
import sys

import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
import experiments.freereg_elemgraph.e14_nodes as N  # noqa: E402
import experiments.freereg_elemgraph.e16d_verify as V  # noqa: E402
import experiments.freereg_sparse_match.diag_planes_depth as dpd  # noqa: E402


def feat2r(B):
    nxt = np.roll(np.arange(len(B)), -1)
    E = np.stack([B, B[nxt]], 1)
    ln = np.linalg.norm(E[:, 1] - E[:, 0], axis=1)
    v = E[:, 1] - E[:, 0]
    ang = np.degrees(np.arctan2(v[:, 1], v[:, 0])) % 180
    a = np.degrees([np.arccos(np.clip(
        (B[(k - 1) % len(B)] - B[k]) @ (B[(k + 1) % len(B)] - B[k])
        / max(np.linalg.norm(B[(k - 1) % len(B)] - B[k]) *
              np.linalg.norm(B[(k + 1) % len(B)] - B[k]), 1e-9), -1, 1)) for k in range(len(B))])
    s = np.sort(ln)[::-1]
    ratios = s[1:] / max(s[0], 1e-9)
    ne = max(len(ln), 1)
    base = np.r_[np.histogram(ln, bins=4, range=(0, 1.5))[0] / ne,
                 np.histogram(ang, bins=4, range=(0, 180))[0] / ne]
    return np.r_[base, np.percentile(ratios, [25, 50, 75]), np.mean(np.abs(a - 90) < 20), np.std(a) / 180]


def regime(B, rng):
    keep = np.sort(rng.choice(len(B), max(3, int(0.8 * len(B))), replace=False))
    return B[keep] + rng.normal(0, 0.01, (len(keep), 2))


def collect():
    conts = []
    for pi in range(7):
        _, cloud, _, _ = N.load_pair(pi)
        seen = 0
        for k, (n, d, cnt) in enumerate(dpd.ransac_planes(cloud, 0.02, 200, 600, 10)):
            if seen >= 8:
                break
            P = cloud[np.abs(cloud @ n + d) < 0.02]
            if len(P) < 80:
                continue
            r = V.plane_contour(P)
            if r is None:
                continue
            conts.append((pi, r[0]))
            seen += 1
    return conts


def main():
    conts = collect()
    rng = np.random.default_rng(0)
    by = {}
    for pi, B in conts:
        by.setdefault(pi, []).append(B)
    F = {arm: {pi: [V.feat(B, 1) if arm == 1 else feat2r(B) for B in Bs] for pi, Bs in by.items()}
         for arm in (1, 2)}
    out = {'n_planes': len(conts)}
    for kind in ('none', 'both'):
        pos, groups = {1: [], 2: []}, {1: [], 2: []}
        g = 0
        for pi, Bs in by.items():
            for B in Bs:
                for arm in (1, 2):
                    f0 = F[arm][pi][Bs.index(B)] if False else (V.feat(B, 1) if arm == 1 else feat2r(B))
                    for _ in range(10):
                        Bp = B if kind == 'none' else regime(B, rng)
                        pos[arm].append(float(np.linalg.norm(f0 - (V.feat(Bp, 1) if arm == 1 else feat2r(Bp)))))
                        groups[arm].append(g)
                g += 1
        for arm in (1, 2):
            pos[arm] = np.array(pos[arm])
        # negatives: all cross-plane, and hard (top-5 nearest by arm1)
        all_neg, hard_neg = {1: [], 2: []}, {1: [], 2: []}
        for pi, Bs in by.items():
            for i in range(len(Bs)):
                for j in range(i + 1, len(Bs)):
                    for arm in (1, 2):
                        all_neg[arm].append(float(np.linalg.norm(F[arm][pi][i] - F[arm][pi][j])))
        for arm in (1, 2):
            all_neg[arm] = np.array(all_neg[arm])
        for pi, Bs in by.items():
            for i in range(len(Bs)):
                d = [np.linalg.norm(F[1][pi][i] - F[1][pi][j]) for j in range(len(Bs)) if j != i]
                if not d:
                    continue
                for j in np.argsort(d)[:min(5, len(d))]:
                    jj = [k for k in range(len(Bs)) if k != i][j]
                    for arm in (1, 2):
                        hard_neg[arm].append(float(np.linalg.norm(F[arm][pi][i] - F[arm][pi][jj])))
        for arm in (1, 2):
            hard_neg[arm] = np.array(hard_neg[arm])
        r = {}
        for arm in (1, 2):
            r[f'arm{arm}'] = dict(auc_all=round(V.auc(pos[arm], all_neg[arm]), 4),
                                  auc_hard=round(V.auc(pos[arm], hard_neg[arm]), 4))
        # paired bootstrap on hard-negative AUC, clustered by plane group
        gl = np.array(groups[1])
        dlt = []
        for _ in range(300):
            sel = rng.integers(0, gl.max() + 1, gl.max() + 1)
            m = np.isin(gl, sel)
            a1 = V.auc(pos[1][m], hard_neg[1]); a2 = V.auc(pos[2][m], hard_neg[2])
            if a1 is not None and a2 is not None:
                dlt.append(a2 - a1)
        r['delta_hard'] = dict(mean=round(float(np.mean(dlt)), 4),
                               ci=[round(float(np.percentile(dlt, 2.5)), 4),
                                   round(float(np.percentile(dlt, 97.5)), 4)])
        out[kind] = r
        print(kind, json.dumps(r))
    json.dump(out, open('experiments/freereg_elemgraph/e16f_hardneg.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
