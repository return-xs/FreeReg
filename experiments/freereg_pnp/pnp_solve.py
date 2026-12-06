"""Robust 2D-3D pose solve for a fixed set of correspondences.

Object points are the target frame's measured 3D keypoints; image points are the
source RGB pixels; the source RGB intrinsics are used. solvePnP returns the
target->source camera pose, and its inverse is returned as the source->target
transform, matching the 3D-3D arm's convention.

Frozen parameters (see refine-logs/PNP_PLAN_20261130.md): EPNP + RANSAC with a
20-pixel reprojection threshold, 2000 iterations, confidence 0.999, then one LM
refinement on the inlier set. Fewer than 6 edges or inliers returns None.
"""
import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

THRESH = 20.0
ITERS = 2000
CONF = 0.999
MIN_EDGES = 6


def solve_pnp(pps, sitem, titem, cfg, seed=0, thresh=THRESH, iters=ITERS):
    """Return (T_source_to_target, info) or (None, info)."""
    info = dict(n_edges=len(pps), inliers=0, ok=False)
    if cv2 is None:
        info['error'] = 'cv2_missing'
        return None, info
    if len(pps) < MIN_EDGES:
        info['error'] = 'too_few_edges'
        return None, info
    uv = np.asarray(sitem['rgb_kpts_uv'])[pps[:, 0]].astype(np.float64)
    obj = np.asarray(titem['dpt_kpts_xyz'])[pps[:, 1]].astype(np.float64)
    K = np.asarray(cfg.meta.rgb_intrinsic, dtype=np.float64)
    if uv.shape[0] != obj.shape[0] or not np.isfinite(obj).all():
        info['error'] = 'bad_input'
        return None, info
    cv2.setRNGSeed(int(seed))
    ok, rvec, tvec, inl = cv2.solvePnPRansac(
        obj, uv, K, None, iterationsCount=int(iters),
        reprojectionError=float(thresh), confidence=CONF,
        flags=cv2.SOLVEPNP_EPNP)
    if not ok or inl is None:
        info['error'] = 'pnp_failed'
        return None, info
    inl = np.asarray(inl).reshape(-1)
    info['inliers'] = int(len(inl))
    if len(inl) < MIN_EDGES:
        info['error'] = 'too_few_inliers'
        return None, info
    rvec, tvec = cv2.solvePnPRefineLM(obj[inl], uv[inl], K, None, rvec, tvec)
    R, _ = cv2.Rodrigues(rvec)
    T_ts = np.eye(4)
    T_ts[:3, :3] = R
    T_ts[:3, 3] = tvec.reshape(3)
    T = np.linalg.inv(T_ts)
    if not np.isfinite(T).all():
        info['error'] = 'nonfinite'
        return None, info
    info['ok'] = True
    return T, info
