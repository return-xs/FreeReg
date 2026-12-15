"""E-A v3: fixed visibility (one pass gives depth AND label) + paired R replay.

Review 01a25dd9 round 2 found:
  * labels came from centre-pixel projection while depth used splat=1, so a
    pixel's label and depth could belong to different points/planes;
  * numpy fancy assignment with duplicate indices does not guarantee order;
  * the R sensitivity only used positive axes and mixed RTE_center with RTE_t.
Here one deterministic pass picks the nearest point per pixel and emits its depth
and label together.  Masks are closed, then claimed exclusively.  Four cells:
{depth source} x {GT R, R_est} where R_est = Wahba(observed normals, cloud
normals) under the known association; every cell uses the locked intercept
  d' = -mean(m^T X_p),  m = R n_c.
Saved: camera-centre error vectors, depth effect, R effect, interaction.
"""
import json
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
import experiments.freereg_sparse_match.diag_planes_depth as dpd  # noqa: E402
import experiments.freereg_sparse_match.ea_attribution_v2 as v2  # noqa: E402


def zbuf_pass(cloud, plab, R, t, K, H, W):
    """nearest projected point per pixel -> depth and label from the SAME point."""
    Y = cloud @ R.T + t
    z = Y[:, 2]
    u = K[0, 0] * Y[:, 0] / np.maximum(z, 1e-6) + K[0, 2]
    v = K[1, 1] * Y[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
    ok = (z > 0.1) & np.isfinite(u) & np.isfinite(v)
    ui = np.round(u).astype(np.int64); vi = np.round(v).astype(np.int64)
    ok &= (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
    idx = np.nonzero(ok)[0]
    flat = vi[idx] * W + ui[idx]
    order = np.lexsort((z[idx], flat))          # by pixel, then nearest
    fidx = flat[order]
    first = order[np.r_[True, fidx[1:] != fidx[:-1]]]
    sel = idx[first]
    depth = np.full(H * W, np.nan, np.float64)
    lab = np.full(H * W, -1, np.int64)
    depth[flat[first]] = z[sel]
    lab[flat[first]] = plab[sel]
    return depth.reshape(H, W), lab.reshape(H, W)


def exclusive_masks(lab, n_labels, close=0):
    # close=0: use the winner label exactly. Closing would let an earlier plane
    # steal pixels from another plane's original label (order-dependent), and
    # holes in the render depth are filtered anyway.
    return {k: (lab == k) for k in range(n_labels)}


def wahba(obs_n, cloud_n):
    R, _ = Rot.align_vectors(obs_n, cloud_n)
    return R.as_matrix()


def solve(rows, R, t_gt):
    H = np.array([np.r_[r['m'], r['dp']] for r in rows])
    d = np.array([r['d'] for r in rows])
    sv = np.linalg.svd(H, compute_uv=False)
    if (sv > sv[0] * 1e-6).sum() < 4 or len(rows) < 4:
        return None, None
    x, *_ = np.linalg.lstsq(H, d, rcond=None)
    return x, float(sv[0] / max(sv[-1], 1e-12))


def centre_err(T, x, R):
    Chat = -R.T @ x[:3]
    T4 = np.block([[T[:3, :3], T[:3, 3:4]], [np.zeros((1, 3)), 1]])
    Cgt = -T4[:3, :3].T @ T4[:3, 3]
    return Chat - Cgt


def run(pi):
    dpd.RNG = np.random.default_rng(0)
    d = np.load(f'idea-stage/pilots/e5v4/{pi}.npz', allow_pickle=True)
    cloud, K, T = d['cloud'], d['K'], d['T']
    H, W = d['image'].shape[:2]
    R, t = T[:3, :3], T[:3, 3]
    da3 = np.load(f'idea-stage/pilots/da3_depth/{pi}.npy').astype(np.float64)
    if da3.shape != (H, W):
        da3 = cv2.resize(da3, (W, H), interpolation=cv2.INTER_NEAREST)
    planes = dpd.ransac_planes(cloud, 0.02, 400, 600, 6)
    plab = v2.plane_labels(cloud, planes)
    zbuf, lab = zbuf_pass(cloud, plab, R, t, K, H, W)
    masks = exclusive_masks(lab, len(planes))

    per_plane, sets = [], {'render': [], 'da3': []}
    for k, (n_c, d_c, _) in enumerate(planes):
        mask = masks.get(k)
        if mask is None:
            continue
        valid = mask & np.isfinite(zbuf) & np.isfinite(da3) & (zbuf > 0) & (da3 > 0)
        npx = int(valid.sum())
        if npx < 200:
            per_plane.append(dict(k=k, support=npx, fail='support'))
            continue
        entry = dict(k=k, support=npx)
        for src, depth in (('render', zbuf), ('da3', da3)):
            X, np_used = v2.backproject(depth, K, valid, H, W)
            if np_used < 200:
                entry[src] = dict(fail='pix')
                continue
            # local plane fit for the R estimate (free normal)
            n_f, d_f, rms_f = v2.fit_free(X)
            if (R @ n_c) @ n_f < 0:
                n_f, d_f = -n_f, -d_f
            entry[src] = dict(npx=int(np_used), angle_free=round(
                float(np.degrees(np.arccos(np.clip(n_f @ (R @ n_c), -1, 1)))), 2))
            sets[src].append(dict(k=k, n_c=n_c, d_c=float(d_c), n_f=n_f, X=X))
        per_plane.append(entry)

    out = dict(pair=pi, planes=per_plane, cells={})
    # ONE estimated R from the DA3 normals, shared by both depth sources, so the
    # 2x2 design is crossed on the same rotation.
    B = np.stack([r['n_f'] for r in sets['da3']])
    A = np.stack([r['n_c'] for r in sets['da3']])
    Rest = wahba(B, A)
    out['Rest_rre'] = round(float(np.degrees(np.arccos(np.clip(
        (np.trace(Rest @ R.T) - 1) / 2, -1, 1)))), 2)

    for src, rows in sets.items():
        if len(rows) < 4:
            continue
        for rname, Ruse in (('gt', R), ('est', Rest)):
            if Ruse is None:
                continue
            rr, rows4 = [], []
            for r in rows:
                m = Ruse @ r['n_c']
                dp = -float(np.mean(r['X'] @ m))
                rr.append(dict(m=m, d=r['d_c'], dp=dp))
                rows4.append((r['k'], m, dp, r['d_c']))
            x, cond = solve(rr, Ruse, t)
            if x is None:
                out['cells'][f'{src}_{rname}'] = dict(fail='rank')
                continue
            ce = centre_err(T, x, Ruse)
            res = [d0 - m @ x[:3] - x[3] * dp for _, m, dp, d0 in rows4]
            out['cells'][f'{src}_{rname}'] = dict(
                n=len(rr), cond=round(cond, 2),
                s=round(float(x[3]), 4),
                centre_err=[round(float(v), 3) for v in ce],
                centre_err_norm=round(float(np.linalg.norm(ce)), 3),
                resident_rms=round(float(np.sqrt(np.mean(np.square(res)))), 4),
                resid_max=round(float(np.max(np.abs(res))), 4))
    # paired effects on the same set of planes (only where all four exist)
    need = ('render_gt', 'render_est', 'da3_gt', 'da3_est')
    if all(k in out['cells'] and 'centre_err' in out['cells'][k] for k in need):
        def vec(k): return np.array(out['cells'][k]['centre_err'])
        depth_gt = vec('da3_gt') - vec('render_gt')
        depth_est = vec('da3_est') - vec('render_est')
        r_ren = vec('render_est') - vec('render_gt')
        r_da3 = vec('da3_est') - vec('da3_gt')
        inter = depth_est - depth_gt
        out['effects'] = dict(
            depth_at_gt=dict(norm=round(float(np.linalg.norm(depth_gt)), 3),
                             vec=[round(float(v), 3) for v in depth_gt]),
            depth_at_est=dict(norm=round(float(np.linalg.norm(depth_est)), 3),
                              vec=[round(float(v), 3) for v in depth_est]),
            R_on_render=dict(norm=round(float(np.linalg.norm(r_ren)), 3),
                             vec=[round(float(v), 3) for v in r_ren]),
            R_on_da3=dict(norm=round(float(np.linalg.norm(r_da3)), 3),
                          vec=[round(float(v), 3) for v in r_da3]),
            interaction=dict(norm=round(float(np.linalg.norm(inter)), 3),
                             vec=[round(float(v), 3) for v in inter]),
            shared_R=True)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    json.dump(out, open(f'experiments/freereg_sparse_match/ea_v3_pair{pi}.json', 'w'), indent=2)


if __name__ == '__main__':
    for pi in (int(x) for x in sys.argv[1:]) if len(sys.argv) > 1 else (5, 6, 0):
        run(pi)
