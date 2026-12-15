"""E-A v2b: rotation sensitivity with the intercept REFIT under the perturbed R.

The earlier sensitivity test was vacuous: it kept d' fixed, so the camera centre
is invariant to R by construction.  Here, for R' = Q R we recompute the locked
intercept on the same pixels, d'_i = -mean((Q m_i)^T X_p), then solve (t,s).
This is the realistic condition (R error 1-4 deg).
"""
import sys

import cv2
import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
import experiments.freereg_sparse_match.diag_planes_depth as dpd  # noqa: E402
import experiments.freereg_sparse_match.ea_attribution_v2 as v2  # noqa: E402
from cn_crossmodal_pilot import render_depth  # noqa: E402


def prepare(pi):
    dpd.RNG = np.random.default_rng(0)
    d = np.load(f'idea-stage/pilots/e5v4/{pi}.npz', allow_pickle=True)
    cloud, K, T = d['cloud'], d['K'], d['T']
    H, W = d['image'].shape[:2]
    R, t = T[:3, :3], T[:3, 3]
    da3 = np.load(f'idea-stage/pilots/da3_depth/{pi}.npy').astype(np.float64)
    if da3.shape != (H, W):
        da3 = cv2.resize(da3, (W, H), interpolation=cv2.INTER_NEAREST)
    zbuf = render_depth(cloud, K, T, H, W, splat=1).astype(np.float64)
    planes = dpd.ransac_planes(cloud, 0.02, 400, 600, 6)
    plab = v2.plane_labels(cloud, planes)
    masks, _ = v2.ownership_masks(cloud, plab, R, t, K, H, W, erode=0)
    data = {}
    for k, (n, d_c, _) in enumerate(planes):
        mask = masks.get(k)
        if mask is None:
            continue
        valid = mask & np.isfinite(zbuf) & np.isfinite(da3) & (zbuf > 0) & (da3 > 0)
        if valid.sum() < 200:
            continue
        for src, depth in (('render', zbuf), ('da3', da3)):
            X, np_used = v2.backproject(depth, K, valid, H, W)
            if np_used < 200:
                continue
            data.setdefault(src, []).append(dict(k=k, n=n, d=float(d_c), X=X))
    return d, R, t, data


def rot(axis, deg):
    a = np.zeros(3); a['xyz'.index(axis)] = 1.0
    ang = np.deg2rad(deg)
    Kx = np.array([[1, 0, 0], [0, np.cos(ang), -np.sin(ang)],
                   [0, np.sin(ang), np.cos(ang)]]) if axis == 'x' else None
    if axis == 'x':
        return Kx
    if axis == 'y':
        return np.array([[np.cos(ang), 0, np.sin(ang)], [0, 1, 0],
                         [-np.sin(ang), 0, np.cos(ang)]])
    return np.array([[np.cos(ang), -np.sin(ang), 0],
                     [np.sin(ang), np.cos(ang), 0], [0, 0, 1]])


def run(pi):
    d, R, t, data = prepare(pi)
    T4 = np.block([[R, t[:, None]], [np.zeros((1, 3)), 1]])
    sens = {'render': {}, 'da3': {}}
    print(f'===== p{pi}')
    for src, rows in data.items():
        for deg in (0, 1, 2, 4):
            out = []
            for axis in ('x', 'y', 'z'):
                Q = rot(axis, deg)
                R2 = Q @ R
                rs = []
                for r in rows:
                    m2 = R2 @ r['n']
                    dp = -float(np.mean(r['X'] @ m2))
                    rs.append(dict(m=m2, d=r['d'], dp=dp))
                x, info = v2.solve_ts(rs)
                if x is None:
                    continue
                Th = np.eye(4); Th[:3, :3] = R2; Th[:3, 3] = x[:3]
                _, rte = v2.pose_err(T4, Th)
                out.append(rte)
            sens[src][deg] = out
            print(f'  {src:6s} {deg}deg  RTE per axis x/y/z = ' +
                  ' / '.join(f'{v:.3f}' for v in out))
    # reference: exact R
    for src, rows in data.items():
        rs = []
        for r in rows:
            m = R @ r['n']
            rs.append(dict(m=m, d=r['d'], dp=-float(np.mean(r['X'] @ m))))
        x, info = v2.solve_ts(rs)
        Th = np.eye(4); Th[:3, :3] = R; Th[:3, 3] = x[:3]
        _, rte = v2.pose_err(T4, Th)
        print(f'  {src:6s} 0deg  RTE={rte:.3f} s={x[3]:.3f} cond={info["cond"]:.1f}')
    jf = f'experiments/freereg_sparse_match/ea_v2_pair{pi}.json'
    import json
    d = json.load(open(jf))
    d['rot_sens'] = {k: {str(a): [round(v, 4) for v in vs] for a, vs in vv.items()}
                     for k, vv in sens.items()}
    json.dump(d, open(jf, 'w'), indent=2)


if __name__ == '__main__':
    for pi in (int(x) for x in sys.argv[1:]) if len(sys.argv) > 1 else (5, 6, 0):
        run(pi)
