"""E32: structural keypoints (corners ON our fitted element edges) -> pose.

Keypoints are NOT generic detectors: they are the corners of the elements we
built -- intersections of the 4 fitted side lines (image) and the annotated
3D corners (cloud).  Correspondence = element identity + cyclic order, i.e. the
edges are implied by the keypoints (the user's point).
"""
import json
import sys

import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
import experiments.freereg_elemgraph.e14_nodes as N  # noqa: E402
import experiments.freereg_elemgraph.e14_mit76 as D  # noqa: E402
import experiments.freereg_elemgraph.e14_match as M  # noqa: E402
import experiments.freereg_elemgraph.e31_lines as L  # noqa: E402

CODES = ['LB', 'RB', 'LW', 'RW']


def solve(img, cloud, K, T, rng=None, px=0.0, cm=0.0):
    H, W = img.shape[:2]
    depth = D.dense_depth(cloud, K, T, H, W)
    A = N.ann_cloud()
    P2 = N.ann_image()
    X, Y, used = [], [], []
    for code in CODES:
        e = N.ELEMENTS[code]
        lines, corners, n_obs = L.fit_lines(P2, e['img'], img)
        uv = corners[:n_obs]
        if rng is not None and px > 0:
            uv = uv + rng.normal(0, px, uv.shape)
        C = A[e['cld']]
        if rng is not None and cm > 0:
            C = C + rng.normal(0, cm, C.shape)
        # lift image corners with the metric render depth (3x3 min)
        zs = []
        for u, v in uv:
            ui, vi = int(round(u)), int(round(v))
            patch = depth[max(0, vi - 1):vi + 2, max(0, ui - 1):ui + 2]
            patch = patch[np.isfinite(patch)]
            zs.append(patch.min() if len(patch) else np.nan)
        zs = np.array(zs)
        if not np.all(np.isfinite(zs) & (zs > 0.1)):
            continue
        Yi = np.stack([(uv[:, 0] - K[0, 2]) / K[0, 0] * zs,
                       (uv[:, 1] - K[1, 2]) / K[1, 1] * zs, zs], 1)
        # cyclic order correspondence (edges implied by the keypoints)
        s0, R0, t0 = 1.0, np.eye(3), np.zeros(3)
        idx, d = M.cyclic_corner_pairs(C, Yi, R0, t0, s0)
        for k in range(len(idx)):
            X.append(C[idx[k]]); Y.append(Yi[k])
        used.append((code, len(idx)))
    if len(X) < 4:
        return None
    # the render depth is METRIC, so the scale must be fixed at 1; letting it
    # float absorbs the silhouette-depth bias into a wrong scale (s=0.813) and
    # corrupts the translation
    s, R, t = M.umeyama(np.array(X), np.array(Y), with_scale=False)
    return s, R, t, used


def main():
    img, cloud, K, T = N.load_pair(0)
    r = solve(img, cloud, K, T)
    if r is None:
        print('failed'); return
    s, R, t, used = r
    re, rte, rce = M.pose_err(R, t, T, s)
    rng = np.random.default_rng(0)
    passes, errs = 0, []
    for _ in range(20):
        rr = solve(img, cloud, K, T, rng=rng, px=1.5, cm=0.02)
        if rr is None:
            errs.append((180, 9)); continue
        s2, R2, t2, _ = rr
        e2, t2v, _ = M.pose_err(R2, t2, T, 1.0)
        errs.append((e2, t2v)); passes += bool(e2 <= 5 and t2v <= 0.1)
    out = dict(n_kp=sum(u[1] for u in used), used=used, s=round(float(s), 3),
               rre=round(re, 2), rte=round(rte, 3), rce=round(rce, 3),
               pass_=bool(re <= 5 and rte <= 0.1),
               perturb=dict(n=20, passes=int(passes),
                            med_rre=round(float(np.median([e[0] for e in errs])), 2),
                            med_rte=round(float(np.median([e[1] for e in errs])), 3)))
    print(json.dumps(out, indent=1))
    json.dump(out, open('experiments/freereg_elemgraph/e32_struct_kp.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
