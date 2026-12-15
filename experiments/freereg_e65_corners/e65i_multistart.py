"""E65i: multi-start ICP with a GT-free selector.

Inits: centroid (E14), corner PnP, corner-rotation + centroid-translation,
centroid-rotation + corner-translation.  Each init gets its own frozen scale
(log-depth ratio at that pose), then point-to-plane ICP (uniform and
inverse-uncertainty weights).

Per candidate we record: inlier residual, held-out residual (ICP on half the
cloud, scored on the other half), overlap, and (evaluation only) RRE/RTE.
The GT-free selector picks by held-out residual + overlap; the oracle over the
candidate set tells whether a good solution exists at all.
"""
import sys

import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
sys.path.insert(0, '/home/data/return/paper_exam/MatchAnything')

from experiments.freereg_elemgraph import e14_mit76 as E14, e14_match as M  # noqa: E402
from experiments.freereg_elemgraph import e14_nodes as N  # noqa: E402
from experiments.freereg_multiedge.common import load_pair, backproject  # noqa: E402
from experiments.freereg_multiedge.structedge import da3_normals  # noqa: E402
from experiments.freereg_e65_corners.e65h_icp_arms import corner_pose  # noqa: E402
from experiments.freereg_e65_corners.e65g_fine_ablation import (  # noqa: E402
    render, icp_point_plane, pose_err)

CODES = ['LB', 'RB', 'LW', 'RW', 'WC']


def residual(cloud, s, R, t, Dm, Nm, K, mask=None):
    from scipy.spatial import cKDTree
    X = cloud if mask is None else cloud[mask]
    Y = s * (X @ R.T) + t
    z = Y[:, 2]
    u = np.round(K[0, 0] * Y[:, 0] / np.maximum(z, 1e-6) + K[0, 2]).astype(int)
    v = np.round(K[1, 1] * Y[:, 1] / np.maximum(z, 1e-6) + K[1, 2]).astype(int)
    ok = (z > 0.2) & (u >= 0) & (u < 640) & (v >= 0) & (v < 480)
    P3 = backproject(Dm, K)[Dm > 0]
    N3 = Nm[Dm > 0]
    tree = cKDTree(P3)
    d, j = tree.query(Y[ok])
    good = d < 0.10
    if good.sum() < 20:
        return float('inf'), 0.0
    r = np.abs(np.sum((Y[ok][good] - P3[j[good]]) * N3[j[good]], axis=1))
    return float(np.median(r)), float(good.mean())


def main():
    P = load_pair(0); cloud = P['cloud']; K = P['K']; D = P['da3']; T = P['T']
    A = N.ann_cloud(); A2 = N.ann_image(); E = N.ELEMENTS

    ni, nc, _, _, _ = E14.build('render', 0)
    asg = M.match(ni, nc, CODES)
    s0, R0, t0 = E14.fit_nodes(ni, nc, asg, CODES)
    R1, t1, _ = corner_pose(P, cloud, K, A, A2, E)
    inits = {
        'centroid': (s0, R0, t0),
        'corner': (1.0, R1, t1),
        'corner_R + centroid_t': (1.0, R1, t0),
        'centroid_R + corner_t': (s0, R0, t1),
    }
    rng = np.random.default_rng(0)
    half = rng.random(len(cloud)) < 0.5
    cands = []
    for name, (s, R, t) in inits.items():
        Dc = render(cloud, s, R, t, K)
        ok = (Dc > 0) & (D > 0)
        s_fr = float(np.exp(np.median(np.log(D[ok]) - np.log(Dc[ok]))))
        Dm = D / s_fr
        Nm, _, _ = da3_normals(Dm, K, win=13)
        for wname in ('uniform', 'inv_unc'):
            w = None if wname == 'uniform' else 1.0 / np.maximum(cloud[:, 2], 0.3) ** 2
            # ICP on one half, score on the other
            w2 = None if w is None else w[half]
            Rr, tr = icp_point_plane(cloud[half], s, R, t, Dm, Nm, K, iters=6, weights=w2)
            res_hold, ov = residual(cloud, s, Rr, tr, Dm, Nm, K, mask=~half)
            rre, rte = pose_err(T, Rr, tr, s)
            cands.append(dict(init=name, w=wname, s=s_fr, res=res_hold, ov=ov,
                              rre=float(rre), rte=float(rte), R=Rr, t=tr, s_use=s))
            print('%-24s %-8s hold %.4f ov %.2f  RRE %.2f RTE %.3f' % (
                name, wname, res_hold, ov, rre, rte))

    # GT-free selector: lowest held-out residual, tie-break by overlap
    sel = min(cands, key=lambda c: (c['res'], -c['ov']))
    orc = min(cands, key=lambda c: c['rte'])
    print('\nselected (no GT): %s/%s  RRE %.2f RTE %.3f' % (sel['init'], sel['w'], sel['rre'], sel['rte']))
    print('oracle over candidates: %s/%s  RRE %.2f RTE %.3f' % (orc['init'], orc['w'], orc['rre'], orc['rte']))
    import json
    json.dump([{k: c[k] for k in ('init', 'w', 's', 'res', 'ov', 'rre', 'rte')} for c in cands],
              open('experiments/freereg_e65_corners/e65i_multistart.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
