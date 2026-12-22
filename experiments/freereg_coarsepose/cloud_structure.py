"""Direct 3D structural field for a target point cloud (training-free, continuous).

Replaces target-cloud depth rasterization + grid D1-D3 with kNN local PCA normals,
continuous curvature/normal/depth-spread evidence (tie-aware rank * amplitude),
and uniform sampling. No thresholds; target cloud is used in its native camera frame.
"""
from __future__ import annotations
import numpy as np
from scipy.spatial import cKDTree


def _rank_amp(v):
    v = np.asarray(v, np.float64)
    sv = np.sort(v); n = max(len(v), 1)
    lo = np.searchsorted(sv, v, side='left')
    hi = np.searchsorted(sv, v, side='right')
    rank = (lo + hi) / (2.0 * n)
    med = float(np.median(v)) if len(v) else 0.0
    amp = v / (v + med + 1e-6)
    return rank * amp


def build_cloud_structural_cloud(cloud, k=20, maxpts=2500, seed=1):
    C = np.asarray(cloud, np.float64)
    if C.ndim != 2 or C.shape[1] != 3:
        raise ValueError('cloud must have shape (N,3)')
    # validity: finite and in front of camera (positive depth) only; no distance cutoff
    m = np.isfinite(C).all(1) & (C[:, 2] > 0.0)
    C = C[m]
    if len(C) < 4:
        raise ValueError('too few cloud points')
    k = int(k)
    if k < 3:
        raise ValueError('k must be >= 3 for local PCA')
    k = min(k, len(C) - 1)
    tree = cKDTree(C)
    _, idx_all = tree.query(C, k=k + 1)       # include self, then remove own index
    if idx_all.ndim == 1:
        idx_all = idx_all[:, None]
    self_mask = idx_all == np.arange(len(C))[:, None]
    order = np.argsort(self_mask, axis=1, kind='stable')
    idx = np.take_along_axis(idx_all, order, axis=1)[:, :k]
    # local plane PCA over k non-self neighbors (each feature still at own point)
    Nbs = C[idx]                              # (N,k,3)
    mu = Nbs.mean(1)
    X = Nbs - mu[:, None, :]
    cov = np.einsum('nki,nkj->nij', X, X) / float(k)
    evals, evecs = np.linalg.eigh(cov)        # ascending eigenvalues
    evals = np.maximum(evals, 0.0)
    N = evecs[:, :, 0].copy()
    dot = np.sum(N * C, 1)
    N[dot > 0] *= -1.0                         # orient toward camera (same as depth field)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    # continuous local features
    resid = np.sqrt(evals[:, 0])
    thickness = evals[:, 0] / np.maximum(evals.sum(1), 1e-12)
    Nn = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    nbrN = Nn[idx]                             # (N,k,3)
    dots = np.clip(np.abs(np.sum(nbrN * Nn[:, None, :], 2)), 0.0, 1.0)
    ndiff = np.mean(1.0 - dots, axis=1)
    z = np.maximum(C[:, 2], 1e-3)
    logz = np.log(z)
    logz_std = np.std(logz[idx], axis=1)
    edge = np.mean([_rank_amp(resid), _rank_amp(thickness),
                    _rank_amp(ndiff), _rank_amp(logz_std)], axis=0)
    edge = edge / max(float(edge.max()), 1e-6)
    rs = np.random.RandomState(seed)
    ii = np.sort(rs.choice(len(C), min(maxpts, len(C)), replace=False))
    return C[ii], N[ii], edge[ii], resid[ii]
