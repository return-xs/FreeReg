"""Second-order (SC2-style) correspondence filtering for the I2P matches.

Build a pairwise compatibility graph from 3D distance consistency between the
source (DA3-lifted) and target (measured) keypoints, then score each
correspondence by the leading eigenvector of that graph. This is the SC2 idea
used by SparseGraph-I2P, without its learned parts.

No ground truth and no training; distances only.
"""
import numpy as np

EPS = 1e-9
RATIO = 0.10
ITERS = 100


def compatibility(src_xyz, tgt_xyz, ratio=RATIO):
    q = np.asarray(src_xyz, np.float64)
    p = np.asarray(tgt_xyz, np.float64)
    dq = np.linalg.norm(q[:, None, :] - q[None, :, :], axis=-1)
    dp = np.linalg.norm(p[:, None, :] - p[None, :, :], axis=-1)
    scale = np.maximum(dq, dp)
    with np.errstate(divide='ignore', invalid='ignore'):
        rel = np.abs(dq - dp) / (scale + EPS)
    C = (rel <= ratio) & (scale > EPS)
    np.fill_diagonal(C, False)
    return C.astype(np.float64)


def sc2_scores(src_xyz, tgt_xyz, ratio=RATIO, iters=ITERS, scale=1.0,
               second_order=True):
    """Spectral scores. second_order uses S=(A@A)*A as in SC2-PCR."""
    q = np.asarray(src_xyz, np.float64) * float(scale)
    C = compatibility(q, tgt_xyz, ratio)
    if second_order:
        S = (C @ C) * C
    else:
        S = C
    n = len(S)
    if n == 0:
        return np.zeros(0), S
    v = np.ones(n, np.float64) / np.sqrt(n)
    for _ in range(int(iters)):
        nv = S @ v
        norm = np.linalg.norm(nv)
        if norm < EPS:
            break
        v = nv / norm
    return v, S


def select_top(scores, k, min_edges=6):
    k = int(max(min_edges, min(k, len(scores))))
    return np.argsort(-np.asarray(scores))[:k]


def select_threshold(scores, k_sigma=1.0, min_edges=6):
    s = np.asarray(scores, np.float64)
    if len(s) == 0:
        return np.zeros(0, int)
    thr = s.mean() + k_sigma * s.std()
    keep = np.where(s > thr)[0]
    if len(keep) < min_edges:
        keep = select_top(s, min_edges)
    return keep
