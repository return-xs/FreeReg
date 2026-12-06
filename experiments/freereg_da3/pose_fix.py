"""Determinant-corrected SVD rotation for the pose refiner.

The inherited refiner returns U @ V^T without excluding reflections, so a
degenerate correspondence subset can produce a transform with det(R) = -1.
This wrapper flips the last singular vector when needed, keeping the fitted
translation consistent. Enable before constructing any matcher.
"""
import numpy as np

from tools.pose import refiner


def _svdr_w_fixed(self, beforerot, afterrot, scores):
    weight = np.diag(scores)
    H = np.matmul(np.matmul(np.transpose(afterrot), weight), beforerot)
    U, _, VT = np.linalg.svd(H)
    R = np.matmul(U, VT)
    if np.linalg.det(R) < 0:
        U = U.copy()
        U[:, -1] *= -1
        R = np.matmul(U, VT)
    return R


def enable():
    refiner.SVDR_w = _svdr_w_fixed


def valid_pose(T):
    if not np.isfinite(T).all() or T.shape != (4, 4):
        return False
    R = T[:3, :3]
    return (abs(np.linalg.det(R) - 1.0) < 1e-6 and
            np.allclose(R.T @ R, np.eye(3), atol=1e-5) and
            np.allclose(T[3], [0, 0, 0, 1], atol=1e-9))
