"""TF_GLOBAL optimization candidates: target-cloud structural field & flexible solver settings."""
from __future__ import annotations
import numpy as np
from scipy.spatial import cKDTree
from scipy.optimize import differential_evolution
from scipy.spatial.transform import Rotation as Rot

from experiments.freereg_coarsepose import continuous_global as CG


def _rank_amp(v):
    v = np.asarray(v, float)
    n = len(v)
    if n == 0:
        return v
    sv = np.sort(v)
    lo = np.searchsorted(sv, v, side='left')
    hi = np.searchsorted(sv, v, side='right')
    rank = (lo + hi) / (2.0 * max(n, 1))
    med = float(np.median(sv))
    amp = v / (v + med + 1e-6)
    return rank * amp


def build_cloud_structural(C, maxpts=2500, k=25, seed=1):
    """Target structural points directly from raw cloud: kNN PCA normals +
    continuous boundary evidence (plane residual + local curvature), no rendering."""
    C = np.asarray(C, float)
    C = C[np.isfinite(C).all(1)]
    rs = np.random.RandomState(seed)
    if len(C) > maxpts:
        sel = np.sort(rs.choice(len(C), maxpts, replace=False))
    else:
        sel = np.arange(len(C))
    Q = C[sel]
    tree = cKDTree(C)
    k_eff = min(int(k), len(C))
    dist, idx = tree.query(Q, k=k_eff)
    if k_eff == 1:
        idx = idx[:, None]
    nb = C[idx]  # (M, k, 3), first is self
    mu = nb.mean(1)
    X = nb - mu[:, None, :]
    cov = np.einsum('mki,mkj->mij', X, X) / max(k_eff, 1)
    w, v = np.linalg.eigh(cov)  # ascending eigenvalues
    n = v[:, :, 0].copy()
    # orient toward camera at origin: n . (-Q) > 0 => n . Q < 0
    flip = np.sum(n * Q, axis=1) > 0
    n[flip] *= -1.0
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    w = np.maximum(w, 0.0)
    plane_res = np.sqrt(w[:, 0])
    curv = w[:, 0] / np.maximum(w.sum(1), 1e-9)
    tr = plane_res
    ew = 0.5 * (_rank_amp(plane_res) + _rank_amp(curv))
    ew = ew / max(float(ew.max()), 1e-6)
    return Q, n, ew.astype(np.float64), tr.astype(np.float64)
