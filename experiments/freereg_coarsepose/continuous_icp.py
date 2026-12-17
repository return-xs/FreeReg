"""Threshold-free D4/D5: continuous robust edge-weighted GNC-ICP + posterior."""
from __future__ import annotations
import numpy as np
from scipy.spatial import cKDTree
from experiments.freereg_biedge.baseline_fixes import umeyama_points


def cloud_from_depth(D, valid, K, stride=6, weights=None):
    ys, xs = np.nonzero(valid[::stride, ::stride])
    ys = ys * stride; xs = xs * stride
    if len(ys) == 0:
        return np.zeros((0, 3)), np.zeros(0)
    z = D[ys, xs].astype(float)
    X = np.stack([(xs - K[0, 2]) / K[0, 0] * z,
                  (ys - K[1, 2]) / K[1, 1] * z, z], 1)
    w = np.ones(len(z)) if weights is None else np.asarray(weights[ys, xs], float)
    return X, w


def gnc_icp(P, Q, wP, init_T=None, iters=20, multi_starts=6, seed=0):
    """Continuous edge-weighted GNC/IRLS ICP similarity (no distance cutoff)."""
    rng = np.random.RandomState(seed)
    if len(P) < 6 or len(Q) < 6:
        return np.eye(4), -1e9, 0.5, []
    tree = cKDTree(Q)
    starts = [np.eye(4) if init_T is None else np.asarray(init_T, float)]
    for _ in range(max(0, int(multi_starts) - 1)):
        T = np.eye(4)
        # small continuous random perturbations around identity/init
        ang = rng.normal(0, 0.18, 3)
        ca, sa = np.cos(ang), np.sin(ang)
        Rx = np.array([[1,0,0],[0,ca[0],-sa[0]],[0,sa[0],ca[0]]])
        Ry = np.array([[ca[1],0,sa[1]],[0,1,0],[-sa[1],0,ca[1]]])
        Rz = np.array([[ca[2],-sa[2],0],[sa[2],ca[2],0],[0,0,1]])
        T[:3, :3] = Rz @ Ry @ Rx
        T[:3, 3] = rng.normal(0, 0.15, 3)
        if init_T is not None:
            T = np.asarray(init_T, float) @ T
        starts.append(T)
    cands = []
    for T0 in starts:
        R, t = T0[:3, :3].copy(), T0[:3, 3].copy()
        s = float(np.linalg.det(R) ** (1/3)) if abs(np.linalg.det(R)) > 1e-9 else 1.0
        s = max(s, 1e-3)
        R = R / s
        for it in range(int(iters)):
            Pt = s * (P @ R.T) + t
            dist, idx = tree.query(Pt, k=1)
            # continuous GNC Cauchy weights; scale estimated from weighted median residual
            wbase = wP * wP
            if wbase.sum() < 1e-12: break
            order = np.argsort(dist); cw = np.cumsum(wbase[order]); med = dist[order[np.searchsorted(cw, 0.5 * cw[-1])]]
            sc = max(float(med), 1e-4)
            w = wbase / (1.0 + (dist / sc) ** 2) + 1e-12
            if w.sum() < 1e-12: break
            try:
                Rn, tn, sn = umeyama_points(P, Q[idx], w)
            except Exception:
                break
            if not np.isfinite(sn) or sn <= 1e-6:
                break
            R, t, s = Rn, tn, float(sn)
        Pt = s * (P @ R.T) + t
        dist, idx = tree.query(Pt, k=1)
        wbase = wP * wP
        sc = max(float(np.median(dist)), 1e-4)
        w = wbase / (1.0 + (dist / sc) ** 2)
        loss = float((w * np.log1p((dist / sc) ** 2)).sum() / max(w.sum(), 1e-12))
        evidence = -loss
        cands.append((loss, R, t, s, dist, idx, w, sc))
    cands.sort(key=lambda z: z[0])
    loss, R, t, s, dist, idx, w, sc = cands[0]
    T = np.eye(4); T[:3, :3] = s * R; T[:3, 3] = t
    # D5 continuous posterior across starts (softmax of negative loss spread)
    losses = np.array([z[0] for z in cands], float)
    post = np.exp(-(losses - losses.min()) / max(np.std(losses), 1e-6)); post /= max(post.sum(), 1e-12)
    ent = float(-(post * np.log(np.maximum(post, 1e-12))).sum() / np.log(max(len(post), 2)))
    return T, float(evidence), ent, cands
