"""E40: position verification -- can the right bin's OWN cloud points pick the
right pose, and thereby fix the right bin's 3D?

E39 left the right bin at 13/18 cm because a pose from one bin (7 pts on two
parallel planes) is only 8.3 deg / 0.27 m.  Here every left-anchored pose
candidate predicts the right bin *through the image + shared floor + height*,
and the right bin's own cloud cluster (T-free, around its annotated region)
votes on the candidate.  The size residual against the left bin is tested as a
second selector.  GT scores everything but never selects.
"""
import itertools
import json
import sys

import numpy as np
import cv2

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
import experiments.freereg_elemgraph.e14_nodes as N  # noqa: E402
import experiments.freereg_elemgraph.e31_lines as L  # noqa: E402
from experiments.freereg_elemgraph.e38_floor import fit_plane  # noqa: E402
from experiments.freereg_elemgraph.e39_leftanchor import (  # noqa: E402
    solve_T, pose_err, rays, lift_render)
from cn_crossmodal_pilot import render_depth  # noqa: E402


def prism_support(pts_cam, Qtop, nc, pc, h):
    """fraction of pts inside the quad column from the floor to the top plane."""
    c = Qtop.mean(0)
    e1 = Qtop[1] - Qtop[0]; e1 /= np.linalg.norm(e1)
    e2 = np.cross(nc, e1); e2 /= np.linalg.norm(e2)
    half = np.array([np.abs((Qtop - c) @ e1).max(), np.abs((Qtop - c) @ e2).max()]) + 0.02
    d = pts_cam - c
    a = np.abs(d @ e1); b = np.abs(d @ e2)
    hz = pts_cam @ nc                       # unsigned height along the floor normal
    lo, hi = min(pc, pc + h) - 0.03, max(pc, pc + h) + 0.03
    inside = (a <= half[0]) & (b <= half[1]) & (hz >= lo) & (hz <= hi)
    return float(inside.mean()), int(inside.sum()), len(pts_cam)


def main():
    img, cloud, K, T = N.load_pair(0)
    H, W = img.shape[:2]
    P2, A = N.ann_image(), N.ann_cloud()
    R, t = T[:3, :3], T[:3, 3]

    Lw = A[N.ELEMENTS['LW']['cld']]
    near = cloud[np.linalg.norm(cloud - Lw.mean(0), axis=1) < 0.9]
    n, p0, _ = fit_plane(near)
    n, p0, _ = fit_plane(cloud[np.abs(cloud @ n - p0) < 0.10])
    hL = float(np.mean(A[N.ELEMENTS['LB']['cld']] @ n) - p0)

    QL = L.fit_lines(P2, N.ELEMENTS['LB']['img'], img)[1][:4]
    QW = L.fit_lines(P2, N.ELEMENTS['LW']['img'], img)[1][:len(N.ELEMENTS['LW']['img'])]
    Qb = L.fit_lines(P2, N.ELEMENTS['RW']['img'], img)[1][:len(N.ELEMENTS['RW']['img'])]
    Qt = L.fit_lines(P2, N.ELEMENTS['RB']['img'], img)[1][:len(N.ELEMENTS['RB']['img'])]
    CL, CW = A[N.ELEMENTS['LB']['cld']], A[N.ELEMENTS['LW']['cld']]
    Yb = A[N.ELEMENTS['RW']['cld']] @ R.T + t
    Yt = A[N.ELEMENTS['RB']['cld']] @ R.T + t

    # T-free right-bin cluster: points near its own annotated region, off the floor
    Rc = np.vstack([A[N.ELEMENTS['RB']['cld']], A[N.ELEMENTS['RW']['cld']]]).mean(0)
    cl = cloud[np.linalg.norm(cloud - Rc, axis=1) < 0.55]
    cl = cl[np.abs(cl @ n - p0) > 0.04]          # drop the floor plane itself
    Lc = A[N.ELEMENTS['LW']['cld']]
    lw = np.linalg.norm(CW[1] - CW[0]); lh = np.linalg.norm(CW[2] - CW[0])
    prior = np.array([min(lw, lh), max(lw, lh)])
    print('right cluster', len(cl), 'left base prior', np.round(prior, 3))

    groups = {'LB(4)': [(CL, QL)], 'LW(3)': [(CW, QW)], 'LB+LW(7)': [(CL, QL), (CW, QW)]}
    out = {'prior': np.round(prior, 3).tolist(), 'n_cluster': len(cl), 'cands': {}}
    for name, g in groups.items():
        cands = solve_T(g, K)
        rows = []
        for repj, Th in cands[:40]:
            Rh, th = Th[:3, :3], Th[:3, 3]
            nc = Rh @ n; pc = p0 + float(nc @ th)
            r = rays(Qt, K)
            Xt = r * ((pc + hL) / (r @ nc))[:, None]
            pt = cl @ Rh.T + th
            sup, nin, ntot = prism_support(pt, Xt, nc, pc, hL)
            # same-model size of the predicted base (top projected down)
            Xb = Xt + hL * nc[None] * (-1.0)
            s = [np.linalg.norm(Xb[(k + 1) % 4] - Xb[k]) for k in range(4)]
            size_res = float(np.mean(np.abs(np.sort(s)[:2] - np.sort(prior))))
            rre, rte = pose_err(T, Th)
            err_b = float(np.linalg.norm(Xb.mean(0) - Yb.mean(0)))
            err_t = float(np.linalg.norm(Xt.mean(0) - Yt.mean(0)))
            rows.append(dict(reproj=round(repj, 2), support=round(sup, 3), size_res=round(size_res, 3),
                             rre=round(rre, 2), rte=round(rte, 3),
                             err_base=round(err_b, 3), err_top=round(err_t, 3),
                             pred_base_sides=np.round(np.sort(s), 3).tolist()))
        rows.sort(key=lambda r: r['reproj'])
        out['cands'][name] = rows
        print('\n== anchor', name, 'top 8 by left reprojection')
        for r in rows[:8]:
            print(f"  repj {r['reproj']:5.2f}  sup {r['support']:.3f}  size {r['size_res']:.3f}  "
                  f"RRE {r['rre']:6.1f}  errB {r['err_base']:.3f}  errT {r['err_top']:.3f}")
        if rows:
            bs = max(rows, key=lambda r: r['support'])
            sz = min(rows, key=lambda r: r['size_res'])
            print('  best-support :', {k: bs[k] for k in ('support', 'size_res', 'err_base', 'err_top')})
            print('  best-size    :', {k: sz[k] for k in ('support', 'size_res', 'err_base', 'err_top')})
            out['cands'][name + '_sel'] = dict(best_support=bs, best_size=sz)

    # the true prism's support (ceiling of the verification signal)
    Xt_o = rays(Qt, K) * (((p0 + float((R @ n) @ t)) + hL) / (rays(Qt, K) @ (R @ n)))[:, None]
    sup_o, nin_o, _ = prism_support(cl @ R.T + t, Xt_o, R @ n,
                                    p0 + float((R @ n) @ t), hL)
    out['oracle_support'] = round(sup_o, 3)
    print('\noracle support', round(sup_o, 3), nin_o)
    json.dump(out, open('experiments/freereg_elemgraph/e40_support.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
