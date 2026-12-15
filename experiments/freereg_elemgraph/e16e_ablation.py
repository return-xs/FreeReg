"""E16e: perturbation ablation + paired dAUC bootstrap (review 01a26355).

Regimes: none / drop 20% vertices / 1 cm noise / both.  Positives are grouped by
plane (clusters), so the bootstrap resamples PLANES, not pairs -- the 1440 pairs
share contours and are not independent.
"""
import json
import sys

import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
import experiments.freereg_elemgraph.e14_nodes as N  # noqa: E402
import experiments.freereg_elemgraph.e16d_verify as V  # noqa: E402
import experiments.freereg_sparse_match.diag_planes_depth as dpd  # noqa: E402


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


def regime(B, kind, rng):
    if kind == 'none':
        return B
    if kind == 'drop':
        keep = np.sort(rng.choice(len(B), max(3, int(0.8 * len(B))), replace=False))
        return B[keep]
    if kind == 'noise':
        return B + rng.normal(0, 0.01, B.shape)
    keep = np.sort(rng.choice(len(B), max(3, int(0.8 * len(B))), replace=False))
    return B[keep] + rng.normal(0, 0.01, (len(keep), 2))


def main():
    conts = collect()
    rng = np.random.default_rng(0)
    by_plane = {}
    for pi, B in conts:
        by_plane.setdefault(pi, []).append(B)
    neg = {}
    for arm in (1, 2):
        d = []
        for pi, Bs in by_plane.items():
            fs = [V.feat(B, arm) for B in Bs]
            for i in range(len(fs)):
                for j in range(i + 1, len(fs)):
                    d.append(float(np.linalg.norm(fs[i] - fs[j])))
        neg[arm] = np.array(d)
    out = {'n_planes': len(conts), 'regimes': {}}
    for kind in ('none', 'drop', 'noise', 'both'):
        pos, cluster = {}, {}
        for arm in (1, 2):
            p, c = [], []
            for pi, Bs in by_plane.items():
                for B in Bs:
                    f0 = V.feat(B, arm)
                    for _ in range(10):
                        p.append(float(np.linalg.norm(f0 - V.feat(regime(B, kind, rng), arm))))
                        c.append(Bs.index(B) if False else len(c))
            pos[arm], cluster[arm] = np.array(p), np.array(c)
        au = {a: V.auc(pos[a], neg[a]) for a in (1, 2)}
        # cluster bootstrap over planes: resample positive groups by their origin
        groups = []
        idx = 0
        for pi, Bs in by_plane.items():
            for _ in Bs:
                groups.append(np.arange(idx, idx + 10)); idx += 10
        dlt = []
        for _ in range(400):
            sel = rng.integers(0, len(groups), len(groups))
            rows = np.concatenate([groups[g] for g in sel])
            a1 = V.auc(pos[1][rows], neg[1]); a2 = V.auc(pos[2][rows], neg[2])
            if a1 is not None and a2 is not None:
                dlt.append(a2 - a1)
        lo, hi = np.percentile(dlt, [2.5, 97.5])
        out['regimes'][kind] = dict(auc_arm1=round(au[1], 4), auc_arm2=round(au[2], 4),
                                    delta_auc=round(au[2] - au[1], 4),
                                    delta_ci=[round(float(lo), 4), round(float(hi), 4)])
        print(kind, out['regimes'][kind])
    json.dump(out, open('experiments/freereg_elemgraph/e16e_ablation.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
