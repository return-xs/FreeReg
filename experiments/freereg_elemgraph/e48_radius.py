"""E48: the right-base footprint radius is a free parameter and it moved the
right-top error from 13.8 cm (r=0.65) to 5.6 cm (r=0.55).  A single lucky value
is not a result, so sweep it.

For each r: measure the T-free footprint centroid, its distance to the
annotated base centroid, the pose it produces, and the right-bin errors.
"""
import json
import sys

import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
import experiments.freereg_elemgraph.e14_nodes as N  # noqa: E402
import experiments.freereg_elemgraph.e31_lines as L  # noqa: E402
from experiments.freereg_elemgraph.e38_floor import fit_plane  # noqa: E402
from experiments.freereg_elemgraph.e42_centroid import (  # noqa: E402
    quad_complete, score_like_for_like, solve_pose)
from experiments.freereg_elemgraph.e39_leftanchor import pose_err, rays  # noqa: E402


def main():
    img, cloud, K, T = N.load_pair(0)
    P2, A = N.ann_image(), N.ann_cloud()
    R, t = T[:3, :3], T[:3, 3]
    Lw = A[N.ELEMENTS['LW']['cld']]
    n, p0, _ = fit_plane(cloud[np.linalg.norm(cloud - Lw.mean(0), axis=1) < 0.9])
    n, p0, _ = fit_plane(cloud[np.abs(cloud @ n - p0) < 0.10])
    hL = float(np.mean(A[N.ELEMENTS['LB']['cld']] @ n) - p0)
    QL = L.fit_lines(P2, N.ELEMENTS['LB']['img'], img)[1][:4]
    QW = L.fit_lines(P2, N.ELEMENTS['LW']['img'], img)[1][:len(N.ELEMENTS['LW']['img'])]
    Qb = L.fit_lines(P2, N.ELEMENTS['RW']['img'], img)[1][:len(N.ELEMENTS['RW']['img'])]
    Qt = L.fit_lines(P2, N.ELEMENTS['RB']['img'], img)[1][:len(N.ELEMENTS['RB']['img'])]
    CL, CW = A[N.ELEMENTS['LB']['cld']], A[N.ELEMENTS['LW']['cld']]
    Yb = A[N.ELEMENTS['RW']['cld']] @ R.T + t
    Yt = A[N.ELEMENTS['RB']['cld']] @ R.T + t
    Rc = np.vstack([A[N.ELEMENTS['RB']['cld']], A[N.ELEMENTS['RW']['cld']]]).mean(0)
    cb_img = quad_complete(Qb).mean(0)
    ann_b = A[N.ELEMENTS['RW']['cld']].mean(0)

    rows = []
    for rad in np.arange(0.35, 0.86, 0.05):
        reg = cloud[np.linalg.norm(cloud - Rc, axis=1) < rad]
        hh = (reg @ n - p0) * np.sign(hL)
        foot = reg[(hh > 0.03) & (hh < 0.12)]
        if len(foot) < 20:
            rows.append(dict(r=round(float(rad), 2), n=int(len(foot)), ok=False)); continue
        cb_cld = foot.mean(0)
        e, Th, _, _ = solve_pose(CL, CW, QL, QW, K, (cb_cld, cb_img), w_extra=0.3)
        Rh, th = Th[:3, :3], Th[:3, 3]
        nc = Rh @ n; pc = p0 + float(nc @ th)
        Xb = rays(Qb, K) * (pc / (rays(Qb, K) @ nc))[:, None]
        Xt = rays(Qt, K) * ((pc + hL) / (rays(Qt, K) @ nc))[:, None]
        rre, rte = pose_err(T, Th)
        d = dict(r=round(float(rad), 2), n=int(len(foot)),
                 cld_vs_ann=round(float(np.linalg.norm(cb_cld - ann_b)), 3),
                 pnp=round(float(e), 2), rre=round(rre, 2), rte=round(rte, 3),
                 n_err=round(float(np.degrees(np.arccos(np.clip(nc @ (R @ n), -1, 1)))), 2),
                 base=round(score_like_for_like(Xb, Yb)[1], 3),
                 top=round(score_like_for_like(Xt, Yt)[1], 3))
        rows.append(d)
        print(json.dumps(d))
    json.dump(rows, open('experiments/freereg_elemgraph/e48_radius.json', 'w'), indent=2)
    tops = [r['top'] for r in rows if 'top' in r]
    print('\ntop range %.3f - %.3f, median %.3f' % (min(tops), max(tops), float(np.median(tops))))
    print('base range %.3f - %.3f' % (min(r['base'] for r in rows if 'base' in r),
                                      max(r['base'] for r in rows if 'base' in r)))


if __name__ == '__main__':
    main()
