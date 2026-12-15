"""E-A: is the real-data (t,s) failure DA3 depth bias or plane-association ambiguity?

For each pair: take cloud planes, project each plane's inlier points at the GT
pose, keep only visible pixels (z-buffer at GT), and use that common pixel support
to fit the SAME physical patch twice: once on the metric render depth, once on
the DA3 monocular depth.  Association is then known by construction (plane i <->
image plane i).  Under GT R we report
  * s_i = (d_i - m_i^T t_GT) / d'_i  per plane  (does one global scale explain it?)
  * solve (t,s)              -> RTE_t, s, cond, per-plane residual
  * fit scale only (GT pose) -> s, residual spread
  * fit (t,s,b)              -> common offset b
Render depth is the sanity gate; DA3 is the question.  GT is used only as the
control (offline); nothing here is part of the inference method.
"""
import json
import sys

import cv2
import numpy as np

sys.path.insert(0, 'idea-stage/pilots')
sys.path.insert(0, 'experiments')
from cn_crossmodal_pilot import render_depth  # noqa: E402
import experiments.freereg_sparse_match.diag_planes_depth as dpd  # noqa: E402
from experiments.freereg_sparse_match.diag_planes_depth import ransac_planes  # noqa: E402


def pose_err(T1, T2):
    R1, t1 = T1[:3, :3], T1[:3, 3]
    R2, t2 = T2[:3, :3], T2[:3, 3]
    re = np.degrees(np.arccos(np.clip((np.trace(R1.T @ R2) - 1) / 2, -1, 1)))
    C1 = -R1.T @ t1; C2 = -R2.T @ t2
    return float(re), float(np.linalg.norm(C1 - C2))


def plane_inliers(cloud, planes, thr=0.02):
    """greedy assignment: each point goes to the first plane within thr."""
    lab = -np.ones(len(cloud), int)
    for k, (n, d, _) in enumerate(planes):
        free = lab < 0
        inl = np.abs(cloud @ n + d) < thr
        lab[free & inl] = k
    return lab


def fit_ls(X):
    c = X.mean(0)
    _, _, vt = np.linalg.svd(X - c, full_matrices=False)
    n = vt[-1]
    return n / (np.linalg.norm(n) + 1e-12), -n @ c


def fit_robust(X, iters=4):
    Xc = X
    for _ in range(iters):
        n, d = fit_ls(Xc)
        r = np.abs(Xc @ n + d)
        th = max(3.0 * np.median(r), 1e-4)
        keep = r <= th
        if keep.sum() < max(50, 0.3 * len(Xc)):
            break
        Xc = Xc[keep]
    n, d = fit_ls(Xc)
    rms = float(np.sqrt(np.mean((Xc @ n + d) ** 2)))
    return n, d, rms, int(len(Xc))


def fit_depth_plane(depth, K, mask, stride=2, min_pts=300):
    H, W = depth.shape
    vv, uu = np.mgrid[0:H:stride, 0:W:stride]
    ok = mask[vv, uu] & np.isfinite(depth[vv, uu]) & (depth[vv, uu] > 0)
    u, v, z = uu[ok], vv[ok], depth[vv, uu][ok]
    if len(z) < min_pts:
        return None
    X = np.stack([(u - K[0, 2]) / K[0, 0] * z,
                  (v - K[1, 2]) / K[1, 1] * z, z], 1)
    n, d, rms, npts = fit_robust(X.astype(np.float64))
    return dict(n=n, d=float(d), rms=rms, npts=npts)


def project_support(cloud, plane, R, t, K, H, W, zbuf, thr=0.05, dilate=2, erode=0):
    """pixels where this physical plane is visible at the GT pose."""
    n, d, _ = plane
    X = cloud[np.abs(cloud @ n + d) < 0.02]
    Y = X @ R.T + t
    z = Y[:, 2]
    ok = z > 0.1
    u = K[0, 0] * Y[:, 0] / np.maximum(z, 1e-6) + K[0, 2]
    v = K[1, 1] * Y[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
    ui = np.round(u).astype(int)
    vi = np.round(v).astype(int)
    ok &= (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
    ui = np.clip(ui, 0, W - 1)
    vi = np.clip(vi, 0, H - 1)
    ok &= np.isfinite(zbuf[vi, ui]) & (z <= zbuf[vi, ui] + thr)
    m = np.zeros((H, W), np.uint8)
    m[vi[ok], ui[ok]] = 1
    if m.sum() < 50:
        return m.astype(bool), 0
    if dilate > 0:
        m = cv2.dilate(m, np.ones((2 * dilate + 1, 2 * dilate + 1), np.uint8))
    if erode > 0:
        m = cv2.erode(m, np.ones((2 * erode + 1, 2 * erode + 1), np.uint8))
    return m.astype(bool), int(m.sum())


def solve_ts(rows):
    Hm = np.array([np.r_[r['m'], r['dp']] for r in rows])
    rhs = np.array([r['d'] for r in rows])
    sv = np.linalg.svd(Hm, compute_uv=False)
    rank = int((sv > sv[0] * 1e-6).sum())
    cond = float(sv[0] / max(sv[-1], 1e-12))
    if rank < 4:
        return None, dict(rank=rank, cond=cond)
    x, *_ = np.linalg.lstsq(Hm, rhs, rcond=None)
    return x, dict(rank=rank, cond=cond)


def solve_tsb(rows):
    Hm = np.array([np.r_[r['m'], r['dp'], 1.0] for r in rows])
    rhs = np.array([r['d'] for r in rows])
    x, *_ = np.linalg.lstsq(Hm, rhs, rcond=None)
    res = Hm @ x - rhs
    return x, float(np.sqrt(np.mean(res ** 2)))


def scale_only(rows, t_gt):
    """s with the GT pose fixed: d - m.t = s d'."""
    num = sum(r['dp'] * (r['d'] - r['m'] @ t_gt) for r in rows)
    den = sum(r['dp'] ** 2 for r in rows)
    s = num / den
    res = [r['d'] - r['m'] @ t_gt - s * r['dp'] for r in rows]
    return float(s), [float(x) for x in res]


def run(pi, erode=0, tag_suffix=''):
    dpd.RNG = np.random.default_rng(0)          # deterministic plane RANSAC per pair
    d = np.load(f'idea-stage/pilots/e5v4/{pi}.npz', allow_pickle=True)
    img = d['image']; cloud = d['cloud']; K = d['K']; T = d['T']
    H, W = img.shape[:2]
    R, t = T[:3, :3], T[:3, 3]
    da3 = np.load(f'idea-stage/pilots/da3_depth/{pi}.npy').astype(np.float64)
    if da3.shape != (H, W):
        da3 = cv2.resize(da3, (W, H), interpolation=cv2.INTER_NEAREST)
    zbuf = render_depth(cloud, K, T, H, W, splat=1).astype(np.float64)

    planes = ransac_planes(cloud, 0.02, 400, 600, 6)
    lab = plane_inliers(cloud, planes)
    out = dict(pair=pi, n_cloud=len(cloud), n_planes=len(planes),
               plane_counts=[int((lab == k).sum()) for k in range(len(planes))],
               planes=[])
    rows_r, rows_a = [], []
    for k, pl in enumerate(planes):
        n_c, d_c, cnt = pl
        mask, npix = project_support(cloud, pl, R, t, K, H, W, zbuf, erode=erode)
        row = dict(k=k, count=int(cnt), support_px=int(npix))
        if npix < 100:
            row['fail'] = 'support'
            out['planes'].append(row)
            continue
        fr = fit_depth_plane(zbuf, K, mask)
        fa = fit_depth_plane(da3, K, mask)
        m = R @ n_c
        for tag, f in (('render', fr), ('da3', fa)):
            if f is None:
                row[tag] = None
                continue
            n2 = f['n'].copy(); d2 = f['d']
            if m @ n2 < 0:                       # unify the plane sign
                n2, d2 = -n2, -d2
            ang = float(np.degrees(np.arccos(np.clip(m @ n2, -1, 1))))
            s_i = float((d_c - m @ t) / d2) if abs(d2) > 1e-9 else np.nan
            row[tag] = dict(angle=round(ang, 2), d=round(float(d2), 4),
                            s_i=round(s_i, 4), rms=round(float(f['rms']), 4),
                            npts=int(f['npts']))
            r = dict(k=k, m=m, d=float(d_c), dp=float(d2), n_c=n_c, n2=n2)
            (rows_r if tag == 'render' else rows_a).append(r)
        out['planes'].append(row)

    res = {}
    for tag, rows in (('render', rows_r), ('da3', rows_a)):
        if len(rows) < 4:
            res[tag] = dict(fail='few_planes', n=len(rows))
            continue
        x, info = solve_ts(rows)
        e = dict(n=len(rows), rank=info['rank'], cond=round(info['cond'], 2))
        if x is not None:
            Th = np.eye(4); Th[:3, :3] = R; Th[:3, 3] = x[:3]
            rre, rte_c = pose_err(T, Th)
            e.update(t_hat=[round(float(v), 3) for v in x[:3]],
                     t_gt=[round(float(v), 3) for v in t],
                     rte_t=round(float(np.linalg.norm(x[:3] - t)), 3),
                     rte_center=round(float(rte_c), 3),
                     rre=round(float(rre), 2), s=round(float(x[3]), 4),
                     residual=[round(float(r['d'] - r['m'] @ x[:3] - x[3] * r['dp']), 4)
                               for r in rows])
        s_gt, res_gt = scale_only(rows, t)
        e['scale_only'] = dict(s=round(s_gt, 4),
                               residual_rms=round(float(np.sqrt(np.mean(np.square(res_gt)))), 4),
                               residual=[round(v, 4) for v in res_gt])
        s_vals = [r['d'] - r['m'] @ t for r in rows]
        s_vals = [v / r['dp'] for v, r in zip(s_vals, rows)]
        med = float(np.median(s_vals))
        e['s_i'] = dict(values=[round(v, 4) for v in s_vals],
                        median=round(med, 4),
                        spread=round(float(np.std(s_vals) / (abs(med) + 1e-12)), 4))
        if len(rows) >= 5:
            xb, rmsb = solve_tsb(rows)
            e['tsb'] = dict(t=[round(float(v), 3) for v in xb[:3]],
                            s=round(float(xb[3]), 4), b=round(float(xb[4]), 4),
                            rms=round(rmsb, 4))
        res[tag] = e
    out['result'] = res

    # gates
    g = {}
    rr = res.get('render', {})
    if 'rte_t' in rr:
        g['render_ok'] = bool(rr['rte_t'] < 0.10 and abs(rr['s'] - 1) < 0.05)
        g['render_note'] = ('render recovers metric scale and GT translation'
                            if g['render_ok'] else 'RENDER SANITY FAILED: check projection/visibility')
    da = res.get('da3', {})
    if 's_i' in da:
        g['da3_spread'] = da['s_i']['spread']
        g['da3_scale_only'] = da['scale_only']
        if 'rte_t' in rr and rr['rte_t'] > 1e-9:
            g['amplification_da3_over_render'] = round(da['rte_t'] / rr['rte_t'], 2)
        if rr.get('rte_t', 0) > 0.10:
            g['verdict'] = 'conditioning dominates (metric render also fails)'
        elif da['s_i']['spread'] < 0.02 and da['scale_only']['residual_rms'] < 0.02:
            g['verdict'] = 'DA3 consistent with a global scale (association/conditioning, not bias)'
        else:
            g['verdict'] = 'DA3 per-plane offset bias (amplified by conditioning)'
    out['gates'] = g
    print(json.dumps(out, ensure_ascii=False, indent=1))
    json.dump(out, open(f'experiments/freereg_sparse_match/ea_pair{pi}{tag_suffix}.json', 'w'), indent=2)
    return out


if __name__ == '__main__':
    erode = 0
    args = sys.argv[1:]
    if '--erode' in args:
        args.remove('--erode')
        erode = 2
    for pi in (int(x) for x in args) if args else (5, 6, 0):
        run(pi, erode=erode, tag_suffix='_erode%d' % erode if erode else '')
