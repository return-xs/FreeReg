"""Hierarchical / robust 2D-3D pose solve on a fixed correspondence set.

Stage 1: EPNP + RANSAC at a wide threshold (20 px) to pick the correct basin.
Stage 2: re-select correspondences under the current pose at a tighter
threshold and re-run LM, starting from the current pose (never re-running
RANSAC, so the basin cannot jump).
Optionally refine with a robust soft-L1 loss over all correspondences.

Conventions match freereg_pnp: image points are source RGB pixels, object
points are target-frame 3D points, and the returned transform is
source -> target (the inverse of solvePnP's target -> source pose).
"""
import numpy as np

import cv2

CONF = 0.999
MIN_EDGES = 6


def _raw(uv, obj, K, thresh, iters, seed):
    cv2.setRNGSeed(int(seed))
    ok, rvec, tvec, inl = cv2.solvePnPRansac(
        obj, uv, K, None, iterationsCount=int(iters),
        reprojectionError=float(thresh), confidence=CONF,
        flags=cv2.SOLVEPNP_EPNP)
    if not ok or inl is None:
        return None
    return rvec, tvec, np.asarray(inl).reshape(-1)


def reproj_errors(uv, obj, K, rvec, tvec):
    pred, _ = cv2.projectPoints(obj, rvec, tvec, K, None)
    return np.linalg.norm(pred.reshape(-1, 2) - uv, axis=1)


def _to_T(rvec, tvec):
    R, _ = cv2.Rodrigues(rvec)
    T_ts = np.eye(4)
    T_ts[:3, :3] = R
    T_ts[:3, 3] = tvec.reshape(3)
    return np.linalg.inv(T_ts)


def refine_stages(uv, obj, K, rvec, tvec, stages=(10.0, 5.0),
                  min_inliers=MIN_EDGES):
    """Tighten from an existing pose without re-running RANSAC."""
    uv = np.asarray(uv, np.float64)
    obj = np.asarray(obj, np.float64)
    err = reproj_errors(uv, obj, K, rvec, tvec)
    info = dict(stages=[], inliers=[])
    for th in stages:
        keep = err < th
        if int(keep.sum()) < min_inliers:
            info['stopped_at'] = float(th)
            break
        r2, t2 = cv2.solvePnPRefineLM(obj[keep], uv[keep], K, None,
                                      rvec.copy(), tvec.copy())
        e2 = reproj_errors(uv, obj, K, r2, t2)
        c1 = np.minimum(err, th) ** 2
        c2 = np.minimum(e2, th) ** 2
        if c2.sum() <= c1.sum():
            rvec, tvec, err = r2, t2, e2
        info['stages'].append(float(th))
        info['inliers'].append(int(keep.sum()))
    info['median_reproj'] = float(np.median(err))
    info['frac_lt10'] = float((err < 10).mean())
    info['frac_lt5'] = float((err < 5).mean())
    return rvec, tvec, info


def _weighted_ls(uv, obj, K, rvec, tvec, weights, thresh, max_nfev=100):
    from scipy.optimize import least_squares

    uv = np.asarray(uv, np.float64)
    obj = np.asarray(obj, np.float64)
    w = np.asarray(weights, np.float64)
    err = reproj_errors(uv, obj, K, rvec, tvec)
    keep = err < thresh
    if int(keep.sum()) < MIN_EDGES:
        return None
    wk = w[keep]
    wk = np.sqrt(wk / max(wk.mean(), 1e-9))

    def fun(p):
        pred, _ = cv2.projectPoints(obj[keep], p[:3], p[3:], K, None)
        return ((pred.reshape(-1, 2) - uv[keep]) * wk[:, None]).ravel()

    x0 = np.concatenate([np.asarray(rvec).ravel(), np.asarray(tvec).ravel()])
    res = least_squares(fun, x0, loss='linear', method='trf', max_nfev=int(max_nfev))
    return res.x[:3], res.x[3:]


def refine_stages_weighted(uv, obj, K, rvec, tvec, weights,
                           stages=(10.0, 5.0), min_inliers=MIN_EDGES):
    """Weighted nonlinear refinement at each stage; never re-runs RANSAC."""
    uv = np.asarray(uv, np.float64)
    obj = np.asarray(obj, np.float64)
    w = np.asarray(weights, np.float64)
    err = reproj_errors(uv, obj, K, rvec, tvec)
    info = dict(stages=[], inliers=[], weighted=True)
    for th in stages:
        keep = err < th
        if int(keep.sum()) < min_inliers:
            info['stopped_at'] = float(th)
            break
        out = _weighted_ls(uv, obj, K, rvec, tvec, w, th)
        if out is not None:
            r2, t2 = out
            e2 = reproj_errors(uv, obj, K, r2, t2)
            c1 = np.minimum(err, th) ** 2
            c2 = np.minimum(e2, th) ** 2
            if c2.sum() <= c1.sum():
                rvec, tvec, err = r2, t2, e2
        info['stages'].append(float(th))
        info['inliers'].append(int(keep.sum()))
    info['median_reproj'] = float(np.median(err))
    return rvec, tvec, info


def refine_weighted(uv, obj, K, rvec, tvec, weights, thresh=20.0, max_nfev=100):
    """Weighted nonlinear refinement on the current inlier set."""
    from scipy.optimize import least_squares

    uv = np.asarray(uv, np.float64)
    obj = np.asarray(obj, np.float64)
    w = np.asarray(weights, np.float64)
    err = reproj_errors(uv, obj, K, rvec, tvec)
    keep = err < thresh
    if int(keep.sum()) < MIN_EDGES:
        return rvec, tvec
    wk = w[keep]
    wk = np.sqrt(wk / max(wk.mean(), 1e-9))

    def fun(p):
        pred, _ = cv2.projectPoints(obj[keep], p[:3], p[3:], K, None)
        return ((pred.reshape(-1, 2) - uv[keep]) * wk[:, None]).ravel()

    x0 = np.concatenate([np.asarray(rvec).ravel(), np.asarray(tvec).ravel()])
    res = least_squares(fun, x0, loss='linear', method='trf', max_nfev=int(max_nfev))
    return res.x[:3], res.x[3:]


def solve_hier(uv, obj, K, stages=(20.0, 10.0, 5.0), iters=2000, seed=0,
               min_inliers=MIN_EDGES):
    """Return (T_source_to_target, info) or (None, info)."""
    uv = np.asarray(uv, np.float64)
    obj = np.asarray(obj, np.float64)
    info = dict(n_edges=len(uv), ok=False, stages=[], inliers=[])
    if len(uv) < min_inliers:
        info['error'] = 'too_few_edges'
        return None, info
    raw = _raw(uv, obj, K, stages[0], iters, seed)
    if raw is None:
        info['error'] = 'pnp_failed'
        return None, info
    rvec, tvec, inl = raw
    info['stages'].append(float(stages[0]))
    info['inliers'].append(int(len(inl)))
    if len(inl) < min_inliers:
        info['error'] = 'too_few_inliers'
        return None, info
    rvec, tvec = cv2.solvePnPRefineLM(obj[inl], uv[inl], K, None, rvec, tvec)
    err = reproj_errors(uv, obj, K, rvec, tvec)
    for th in stages[1:]:
        keep = err < th
        if int(keep.sum()) < min_inliers:
            info['stopped_at'] = float(th)
            break
        r2, t2 = cv2.solvePnPRefineLM(obj[keep], uv[keep], K, None, rvec.copy(), tvec.copy())
        e2 = reproj_errors(uv, obj, K, r2, t2)
        # accept only when the truncated squared error at this threshold improves
        c1 = np.minimum(err, th) ** 2
        c2 = np.minimum(e2, th) ** 2
        if c2.sum() <= c1.sum():
            rvec, tvec, err = r2, t2, e2
        info['stages'].append(float(th))
        info['inliers'].append(int(keep.sum()))
    T = _to_T(rvec, tvec)
    if not np.isfinite(T).all():
        info['error'] = 'nonfinite'
        return None, info
    info['ok'] = True
    info['median_reproj'] = float(np.median(err))
    info['frac_lt10'] = float((err < 10).mean())
    info['frac_lt5'] = float((err < 5).mean())
    return T, info


def solve_robust(uv, obj, K, base_thresh=20.0, iters=2000, seed=0, f_scale=10.0):
    """Wide RANSAC, then robust soft-L1 LM over all correspondences."""
    from scipy.optimize import least_squares

    uv = np.asarray(uv, np.float64)
    obj = np.asarray(obj, np.float64)
    raw = _raw(uv, obj, K, base_thresh, iters, seed)
    if raw is None:
        return None, dict(n_edges=len(uv), ok=False, error='pnp_failed')
    rvec, tvec, inl = raw
    rvec, tvec = cv2.solvePnPRefineLM(obj[inl], uv[inl], K, None, rvec, tvec)

    def fun(p):
        R, _ = cv2.Rodrigues(p[:3])
        pred, _ = cv2.projectPoints(obj, R, p[3:], K, None)
        return (pred.reshape(-1, 2) - uv).ravel()

    x0 = np.concatenate([rvec.ravel(), tvec.ravel()])
    res = least_squares(fun, x0, loss='soft_l1', f_scale=float(f_scale),
                        method='trf', max_nfev=200)
    T = _to_T(res.x[:3], res.x[3:])
    if not np.isfinite(T).all():
        return None, dict(n_edges=len(uv), ok=False, error='nonfinite')
    err = reproj_errors(uv, obj, K, res.x[:3], res.x[3:])
    return T, dict(n_edges=len(uv), ok=True, base_inliers=int(len(inl)),
                   median_reproj=float(np.median(err)),
                   frac_lt10=float((err < 10).mean()),
                   frac_lt5=float((err < 5).mean()))
