"""E44: is the remaining pose error noise or systematic?

If the 7 left-bin corners + the right-base centroid are perturbed only by
measurement noise, what pose error do we get?  Compare with the observed
7.48 deg / 0.239 m.  If noise alone gives ~1 deg, the observed error is
systematic (the two modalities do not describe the same physical points), and
adding more correspondences of the same kind cannot fix it.

Also reports the right-bin top error under each perturbed pose, i.e. the
quantity the goal actually cares about.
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
    reg = cloud[np.linalg.norm(cloud - Rc, axis=1) < 0.65]
    hh = (reg @ n - p0) * np.sign(hL)
    cb_cld = reg[(hh > 0.03) & (hh < 0.12)].mean(0)
    cb_img = quad_complete(Qb).mean(0)

    out = {}
    e0, Th0, _, _ = solve_pose(CL, CW, QL, QW, K, (cb_cld, cb_img), w_extra=0.3)
    rre0, rte0 = pose_err(T, Th0)
    Rh, th = Th0[:3, :3], Th0[:3, 3]
    nc = Rh @ n; pc = p0 + float(nc @ th)
    Xt0 = rays(Qt, K) * ((pc + hL) / (rays(Qt, K) @ nc))[:, None]
    out['baseline'] = dict(rre=round(rre0, 2), rte=round(rte0, 3),
                           top=round(score_like_for_like(Xt0, Yt)[1], 3))
    print('baseline', out['baseline'])

    rng = np.random.default_rng(0)
    for spx in (0.5, 1.0, 2.0, 3.0):
        for scm in (0.0, 0.01, 0.02):
            rr, tt, tp = [], [], []
            for _ in range(40):
                QLp = QL + rng.normal(0, spx, QL.shape)
                QWp = QW + rng.normal(0, spx, QW.shape)
                CLp = CL + (rng.normal(0, scm, CL.shape) if scm > 0 else 0)
                CWp = CW + (rng.normal(0, scm, CW.shape) if scm > 0 else 0)
                cbp = cb_cld + (rng.normal(0, scm, 3) if scm > 0 else 0)
                cbi = cb_img + rng.normal(0, spx, 2)
                r = solve_pose(CLp, CWp, QLp, QWp, K, (cbp, cbi), w_extra=0.3)
                if r is None: continue
                _, Th, _, _ = r
                a, b = pose_err(T, Th)
                Rh, th = Th[:3, :3], Th[:3, 3]
                nc = Rh @ n; pc = p0 + float(nc @ th)
                Xt = rays(Qt, K) * ((pc + hL) / (rays(Qt, K) @ nc))[:, None]
                rr.append(a); tt.append(b); tp.append(score_like_for_like(Xt, Yt)[1])
            key = f'px{spx}_cm{scm}'
            out[key] = dict(n=len(rr), rre_med=round(float(np.median(rr)), 2),
                            rre_p90=round(float(np.percentile(rr, 90)), 2),
                            rte_med=round(float(np.median(tt)), 3),
                            top_med=round(float(np.median(tp)), 3),
                            top_p90=round(float(np.percentile(tp, 90)), 3))
            print(key, out[key])
    json.dump(out, open('experiments/freereg_elemgraph/e44_noise.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
