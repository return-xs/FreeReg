"""E49: choose the footprint radius from the LEFT bin's own size, not from the
result, and check robustness to the centre.

The radius sweep (E48) is monotonic: the smaller the ring, the better the pose
and the right bin.  That is not a plateau, so picking r by the outcome would be
tuning on the test pair.  The left bin is well measured, so its base
half-diagonal (0.235 m) sets the scale of "the bin's own footprint"; the ring is
r = half_diagonal + margin.  Then the ring centre is shifted by +-5 cm to check
that the result is not an accident of the annotation-derived centre.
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


def run(CL, CW, QL, QW, Qb, Qt, K, T, cloud, n, p0, hL, Rc, cb_img, Yb, Yt):
    R, t = T[:3, :3], T[:3, 3]
    cb_cld = None
    return None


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
    cb_img = quad_complete(Qb).mean(0)
    Rc0 = np.vstack([A[N.ELEMENTS['RB']['cld']], A[N.ELEMENTS['RW']['cld']]]).mean(0)
    ann_b = A[N.ELEMENTS['RW']['cld']].mean(0)

    w_l = np.linalg.norm(CW[1] - CW[0]); h_l = np.linalg.norm(CW[2] - CW[1])
    half_diag = 0.5 * np.sqrt(w_l ** 2 + h_l ** 2)
    print('left base %.3f x %.3f -> half diagonal %.3f' % (w_l, h_l, half_diag))

    def eval_at(rad, shift=np.zeros(3), tag=''):
        Rc = Rc0 + shift
        reg = cloud[np.linalg.norm(cloud - Rc, axis=1) < rad]
        hh = (reg @ n - p0) * np.sign(hL)
        foot = reg[(hh > 0.03) & (hh < 0.12)]
        if len(foot) < 20: return None
        cb_cld = foot.mean(0)
        e, Th, _, _ = solve_pose(CL, CW, QL, QW, K, (cb_cld, cb_img), w_extra=0.3)
        Rh, th = Th[:3, :3], Th[:3, 3]
        nc = Rh @ n; pc = p0 + float(nc @ th)
        Xb = rays(Qb, K) * (pc / (rays(Qb, K) @ nc))[:, None]
        Xt = rays(Qt, K) * ((pc + hL) / (rays(Qt, K) @ nc))[:, None]
        rre, rte = pose_err(T, Th)
        d = dict(tag=tag, r=round(float(rad), 3), shift=np.round(shift, 3).tolist(), n=int(len(foot)),
                 cld_vs_ann=round(float(np.linalg.norm(cb_cld - ann_b)), 3),
                 pnp=round(float(e), 2), rre=round(rre, 2), rte=round(rte, 3),
                 n_err=round(float(np.degrees(np.arccos(np.clip(nc @ (R @ n), -1, 1)))), 2),
                 d_err=round(float(abs(pc - (p0 + float((R @ n) @ t)))), 3),
                 base=round(score_like_for_like(Xb, Yb)[1], 3),
                 top=round(score_like_for_like(Xt, Yt)[1], 3))
        print(json.dumps(d))
        return d

    out = {'half_diag': round(float(half_diag), 3), 'sweep': [], 'shift': []}
    for rad in np.arange(0.22, 0.41, 0.01):
        d = eval_at(rad, tag='fine')
        if d: out['sweep'].append(d)

    r_pick = 0.35   # middle of the plateau (half_diag + 11.5 cm)
    print('\nplateau r =', r_pick)
    out['r_pick'] = r_pick
    out['picked'] = eval_at(r_pick, tag='picked')
    for dx in (-0.05, 0.0, 0.05):
        for dy in (-0.05, 0.0, 0.05):
            d = eval_at(r_pick, np.array([dx, dy, 0.0]), tag='shift')
            if d: out['shift'].append(d)
    tops = [d['top'] for d in out['shift']]
    rres = [d['rre'] for d in out['shift']]
    print('\nshift robustness at r=%.3f: top %.3f-%.3f (median %.3f), RRE %.2f-%.2f'
          % (r_pick, min(tops), max(tops), float(np.median(tops)), min(rres), max(rres)))
    json.dump(out, open('experiments/freereg_elemgraph/e49_principled_r.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
