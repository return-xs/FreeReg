"""One calibrated linear pose fit. No RANSAC, refinement, or random fallback."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PoseConfig:
    min_matches: int = 8
    residual_px: float = 12.0
    min_inlier_fraction: float = 0.40

    def __post_init__(self):
        if self.min_matches < 6 or self.residual_px <= 0 or not 0 < self.min_inlier_fraction <= 1:
            raise ValueError('Invalid pose acceptance thresholds')


def _rigid_rotation(camera):
    if np.linalg.det(camera[:, :3]) < 0:
        camera = -camera
    u, d, vt = np.linalg.svd(camera[:, :3])
    if d[-1] < d[0] * 1e-3 or np.linalg.det(u @ vt) <= 0:
        return None
    return u @ vt


def solve_pose(uv, xyz, K, weight, cfg=PoseConfig()):
    """Return (T_point_to_camera or None, diagnostics) using real metric XYZ."""
    uv, xyz, K, weight = [np.asarray(x, dtype=np.float64) for x in (uv, xyz, K, weight)]
    n = len(uv)
    if uv.shape != (n, 2) or xyz.shape != (n, 3) or K.shape != (3, 3) or weight.shape != (n,):
        raise ValueError('Expected uv Nx2, xyz Nx3, intrinsics 3x3 and weights N')
    if not all(np.isfinite(x).all() for x in (uv, xyz, K, weight)) or (weight <= 0).any():
        raise ValueError('Pose inputs must be finite with positive weights')
    if (np.abs(K[2] - [0, 0, 1]) > 1e-8).any() or K[0, 0] <= 0 or K[1, 1] <= 0:
        raise ValueError('Invalid pinhole intrinsics; undistort inputs before inference')
    if n < cfg.min_matches:
        return None, {'reason': 'too_few_matches'}
    p = np.column_stack((uv, np.ones(n))) @ np.linalg.inv(K).T
    p = p[:, :2] / p[:, 2:]
    center = np.average(xyz, axis=0, weights=weight)
    X = xyz - center
    sv = np.linalg.svd(X * np.sqrt(weight[:, None]), compute_uv=False)
    sv2 = np.linalg.svd(p - p.mean(axis=0), compute_uv=False)
    if sv[0] <= 1e-8 or sv[-1] / sv[0] < 0.005 or sv2[0] < 1e-6 or sv2[-1] / sv2[0] < 0.02:
        return None, {'reason': 'degenerate_match_geometry'}
    scale = np.sqrt(np.average(np.sum(X * X, axis=1), weights=weight))
    X = np.column_stack((X / scale, np.ones(n)))
    pc = p.mean(axis=0)
    ps = np.sqrt(np.mean(np.sum((p - pc) ** 2, axis=1)))
    x, y = ((p - pc) / ps).T
    A = np.zeros((n, 2, 12))
    A[:, 0, :4] = X
    A[:, 1, 4:8] = X
    A[:, 0, 8:] = -x[:, None] * X
    A[:, 1, 8:] = -y[:, None] * X
    _, singular, vh = np.linalg.svd((A * np.sqrt(weight[:, None, None])).reshape(-1, 12), full_matrices=False)
    if singular[-2] / singular[0] <= 1e-6:
        return None, {'reason': 'ill_conditioned_pose'}
    unnormalize = np.array([[ps, 0, pc[0]], [0, ps, pc[1]], [0, 0, 1]])
    R = _rigid_rotation(unnormalize @ vh[-1].reshape(3, 4))
    if R is None:
        return None, {'reason': 'non_rigid_linear_solution'}
    # Once R is fixed, metric translation follows by linear back-substitution
    # using the same correspondences. This is part of the fit, not pose iteration.
    rotation_xyz = (xyz - center) @ R.T
    M = np.zeros((n, 2, 3))
    M[:, 0, 0] = M[:, 1, 1] = 1
    M[:, :, 2] = -p
    b = p * rotation_xyz[:, 2:] - rotation_xyz[:, :2]
    w = np.sqrt(weight[:, None])
    translation = np.linalg.lstsq((M * w[:, :, None]).reshape(-1, 3), (b * w).ravel(), rcond=None)[0]
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = translation - R @ center
    xyzcam = rotation_xyz + translation
    xyw = xyzcam @ K.T
    depth_good = xyzcam[:, 2] > 1e-6
    residual = np.full(n, np.inf)
    residual[depth_good] = np.linalg.norm(xyw[depth_good, :2] / xyw[depth_good, 2:] - uv[depth_good], axis=1)
    inlier = residual <= cfg.residual_px
    diag = {'positive_depth_fraction': float(depth_good.mean()), 'reprojection_inliers': int(inlier.sum()),
            'reprojection_inlier_fraction': float(inlier.mean()),
            'reprojection_median_px': float(np.median(residual[depth_good])) if depth_good.any() else None}
    if depth_good.mean() < 0.9 or inlier.mean() < cfg.min_inlier_fraction or inlier.sum() < cfg.min_matches:
        return None, dict(diag, reason='reprojection_rejected')
    spread = np.linalg.svd(p[inlier] - p[inlier].mean(axis=0), compute_uv=False)
    if spread[0] < 1e-6 or spread[-1] / spread[0] < 0.02:
        return None, dict(diag, reason='insufficient_inlier_coverage')
    return T, dict(diag, reason='ok')
