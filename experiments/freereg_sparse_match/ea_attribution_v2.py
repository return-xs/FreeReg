"""E-A v2: four-cell control (depth source x normal treatment) on common pixels.

Review 01a25dd9 found two confounds in v1:
  * the two depth sources used different effective pixels and independent trims;
  * the solver used m = R_GT n but the intercept d' of a FREE-fit normal, so
    d'_free - d'_locked = -(n_hat - m)^T X_bar  mixes normal tilt into the offset.
This script fixes both: one ownership mask (z-buffer label from the cloud), the
same pixels for both depths, no independent trim, and four cells:
    {render, DA3} x {free normal SVD, locked normal m = R_GT n}
For the locked cell only the intercept is fitted: d' = -mean(m^T X_p).
Reported per cell: solve (t,s) -> RTE_t, s, cond; metric residual at GT pose
e_i = d_i - m_i^T t_GT - s0 d'_i; and the error decomposition
    x0 = (t_GT, s0),  e = d - H x0,  dx = H^+ e = sum_i (u_i^T e / sigma_i) v_i.
"""
import json
import sys

import cv2
import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
sys.path.insert(0, 'experiments')
import experiments.freereg_sparse_match.diag_planes_depth as dpd  # noqa: E402
from cn_crossmodal_pilot import render_depth  # noqa: E402


def pose_err(T1, T2):
    R1, t1 = T1[:3, :3], T1[:3, 3]
    R2, t2 = T2[:3, :3], T2[:3, 3]
    re = np.degrees(np.arccos(np.clip((np.trace(R1.T @ R2) - 1) / 2, -1, 1)))
    C1 = -R1.T @ t1; C2 = -R2.T @ t2
    return float(re), float(np.linalg.norm(C1 - C2))


def plane_labels(cloud, planes, thr=0.02):
    lab = -np.ones(len(cloud), int)
    for k, (n, d, _) in enumerate(planes):
        inl = np.abs(cloud @ n + d) < thr
        lab[(lab < 0) & inl] = k
    return lab


def ownership_masks(cloud, plab, R, t, K, H, W, erode=1):
    """per-pixel label of the nearest projected cloud point (z-buffer)."""
    Y = cloud @ R.T + t
    z = Y[:, 2]
    u = K[0, 0] * Y[:, 0] / np.maximum(z, 1e-6) + K[0, 2]
    v = K[1, 1] * Y[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
    ok = (z > 0.1) & np.isfinite(u) & np.isfinite(v)
    ui = np.round(u).astype(np.int64); vi = np.round(v).astype(np.int64)
    ok &= (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
    zbuf = np.full(H * W, np.inf, np.float64)
    lbuf = np.full(H * W, -1, np.int64)
    idx = np.nonzero(ok)[0]
    order = idx[np.argsort(z[idx])[::-1]]          # far first, near last
    flat = vi[order] * W + ui[order]
    zbuf[flat] = z[order]
    lbuf[flat] = plab[order]
    lbuf = lbuf.reshape(H, W)
    out = {}
    kk = np.ones((3, 3), np.uint8)          # bridge 1-px projection gaps
    for lab in np.unique(lbuf):
        if lab < 0:
            continue
        m = (lbuf == lab).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kk)
        if erode > 0:
            m = cv2.erode(m, np.ones((3, 3), np.uint8), iterations=erode)
        out[int(lab)] = m.astype(bool)
    return out, lbuf


def patch_masks(cloud, planes, R, t, K, H, W, zbuf, thr=0.05, dilate=2):
    """pixels covered by plane k's own points, kept only where the render depth
    lies within thr of that plane (geometric ownership)."""
    out = {}
    kk = np.ones((2 * dilate + 1, 2 * dilate + 1), np.uint8)
    for k, (n, d, _) in enumerate(planes):
        X = cloud[np.abs(cloud @ n + d) < 0.02]
        Y = X @ R.T + t
        z = Y[:, 2]
        u = K[0, 0] * Y[:, 0] / np.maximum(z, 1e-6) + K[0, 2]
        v = K[1, 1] * Y[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
        ok = (z > 0.1) & np.isfinite(u) & np.isfinite(v)
        ui = np.round(u).astype(np.int64); vi = np.round(v).astype(np.int64)
        ok &= (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
        m = np.zeros((H, W), np.uint8)
        m[vi[ok], ui[ok]] = 1
        m = cv2.dilate(m, kk)
        vv, uu = np.nonzero(m)
        zz = zbuf[vv, uu]
        good = np.isfinite(zz) & (zz > 0)
        Xr = np.stack([(uu - K[0, 2]) / K[0, 0] * zz,
                       (vv - K[1, 2]) / K[1, 1] * zz, zz], 1)
        good &= np.abs(Xr @ n + d) < thr
        keep = np.zeros((H, W), bool)
        keep[vv[good], uu[good]] = True
        out[k] = keep
    return out


def backproject(depth, K, mask, H, W):
    vv, uu = np.nonzero(mask)
    z = depth[vv, uu]
    ok = np.isfinite(z) & (z > 0)
    z = z[ok]; u = uu[ok].astype(np.float64); v = vv[ok].astype(np.float64)
    X = np.stack([(u - K[0, 2]) / K[0, 0] * z,
                  (v - K[1, 2]) / K[1, 1] * z, z], 1)
    return X, ok.sum()


def fit_free(X):
    c = X.mean(0)
    _, _, vt = np.linalg.svd(X - c, full_matrices=False)
    n = vt[-1]
    n = n / (np.linalg.norm(n) + 1e-12)
    d = -float(n @ c)
    rms = float(np.sqrt(np.mean((X @ n + d) ** 2)))
    return n, d, rms


def fit_locked(X, m):
    d = -float(np.mean(X @ m))
    r = X @ m + d
    return m, d, float(np.sqrt(np.mean(r ** 2)))


def solve_ts(rows):
    Hm = np.array([np.r_[r['m'], r['dp']] for r in rows])
    rhs = np.array([r['d'] for r in rows])
    U, sv, Vt = np.linalg.svd(Hm, full_matrices=False)
    rank = int((sv > sv[0] * 1e-6).sum())
    cond = float(sv[0] / max(sv[-1], 1e-12))
    x = None
    if rank >= 4 and len(rows) >= 4:
        x, *_ = np.linalg.lstsq(Hm, rhs, rcond=None)
    return x, dict(rank=rank, cond=cond, sv=sv.tolist(), U=U, Vt=Vt)


def decompose(Hm, rhs, x0):
    """e = d - H x0, dx = H^+ e; per singular mode contribution."""
    e = rhs - Hm @ x0
    U, sv, Vt = np.linalg.svd(Hm, full_matrices=False)
    coef = (U.T @ e) / np.maximum(sv, 1e-12)
    dx = Vt.T @ coef
    modes = []
    for i in range(len(sv)):
        modes.append(dict(sigma=float(sv[i]),
                          coef=float(coef[i]),
                          v= [float(_) for _ in Vt[i]],
                          frac=float((coef[i] ** 2) / (np.sum(coef ** 2) + 1e-18))))
    return dict(e=[float(v) for v in e], dx=[float(v) for v in dx],
                dx_norm=float(np.linalg.norm(dx)),
                modes=modes)


def run(pi, erode=1, suffix='v2'):
    dpd.RNG = np.random.default_rng(0)
    d = np.load(f'idea-stage/pilots/e5v4/{pi}.npz', allow_pickle=True)
    cloud = d['cloud']; K = d['K']; T = d['T']; H, W = d['image'].shape[:2]
    R, t = T[:3, :3], T[:3, 3]
    da3 = np.load(f'idea-stage/pilots/da3_depth/{pi}.npy').astype(np.float64)
    if da3.shape != (H, W):
        da3 = cv2.resize(da3, (W, H), interpolation=cv2.INTER_NEAREST)
    zbuf = render_depth(cloud, K, T, H, W, splat=1).astype(np.float64)

    planes = dpd.ransac_planes(cloud, 0.02, 400, 600, 6)
    plab = plane_labels(cloud, planes)
    masks, _ = ownership_masks(cloud, plab, R, t, K, H, W, erode=0)

    cells = {f'{src}_{fit}': [] for src in ('render', 'da3')
             for fit in ('free', 'locked')}
    per_plane = []
    for k, (n_c, d_c, cnt) in enumerate(planes):
        mask = masks.get(k)
        if mask is None:
            continue
        valid = mask & np.isfinite(zbuf) & np.isfinite(da3) & (zbuf > 0) & (da3 > 0)
        npx = int(valid.sum())
        if npx < 200:
            per_plane.append(dict(k=k, support=npx, fail='support'))
            continue
        m = R @ n_c
        entry = dict(k=k, support=npx)
        for src, depth in (('render', zbuf), ('da3', da3)):
            X, np_used = backproject(depth, K, valid, H, W)
            if np_used < 200:
                entry[src] = dict(fail='pix')
                continue
            n_f, d_f, rms_f = fit_free(X)
            if m @ n_f < 0:                 # unify the plane sign before comparing
                n_f, d_f = -n_f, -d_f
            n_l, d_l, rms_l = fit_locked(X, m)
            ang_f = float(np.degrees(np.arccos(np.clip(n_f @ m, -1, 1))))
            entry[src] = dict(npx=int(np_used), angle_free=round(ang_f, 2),
                              d_free=round(float(d_f), 4),
                              d_locked=round(float(d_l), 4),
                              dd=round(float(d_f - d_l), 4),
                              rms_free=round(rms_f, 4),
                              rms_locked=round(rms_l, 4))
            cells[f'{src}_free'].append(dict(k=k, m=m, d=float(d_c), dp=float(d_f)))
            cells[f'{src}_locked'].append(dict(k=k, m=m, d=float(d_c), dp=float(d_l)))
        per_plane.append(entry)

    out = dict(pair=pi, erode=erode, planes=per_plane, cells={})
    T4 = np.block([[R, t[:, None]], [np.zeros((1, 3)), 1]])
    for name, rows in cells.items():
        if len(rows) < 4:
            out['cells'][name] = dict(fail='few', n=len(rows))
            continue
        x, info = solve_ts(rows)
        if x is None:
            out['cells'][name] = dict(fail='rank', n=len(rows), cond=round(info['cond'], 2))
            continue
        Th = np.eye(4); Th[:3, :3] = R; Th[:3, 3] = x[:3]
        rre, rte_c = pose_err(T4, Th)
        # scale with GT pose
        num = sum(r['dp'] * (r['d'] - r['m'] @ t) for r in rows)
        den = sum(r['dp'] ** 2 for r in rows)
        s0 = num / den
        e0 = [r['d'] - r['m'] @ t - s0 * r['dp'] for r in rows]
        Hm = np.array([np.r_[r['m'], r['dp']] for r in rows])
        rhs = np.array([r['d'] for r in rows])
        x0 = np.r_[t, s0]
        dec = decompose(Hm, rhs, x0)
        out['cells'][name] = dict(
            n=len(rows), cond=round(info['cond'], 2), rank=info['rank'],
            rte_t=round(float(np.linalg.norm(x[:3] - t)), 3),
            rte_center=round(float(rte_c), 3), rre=round(float(rre), 2),
            s_solve=round(float(x[3]), 4), s_gtpose=round(float(s0), 4),
            resid_gtpose=[round(v, 4) for v in e0],
            resid_rms=round(float(np.sqrt(np.mean(np.square(e0)))), 4),
            resid_max=round(float(np.max(np.abs(e0))), 4),
            dx_norm=round(dec['dx_norm'], 3),
            dx=dec['dx'],
            modes=[dict(sigma=round(m['sigma'], 3), coef=round(m['coef'], 3),
                        frac=round(m['frac'], 3), v=[round(v, 2) for v in m['v']])
                   for m in dec['modes']])
    print(json.dumps(out, ensure_ascii=False, indent=1))
    json.dump(out, open(f'experiments/freereg_sparse_match/ea_{suffix}_pair{pi}.json', 'w'), indent=2)
    return out


if __name__ == '__main__':
    for pi in (int(x) for x in sys.argv[1:]) if len(sys.argv) > 1 else (5, 6, 0):
        run(pi)
