"""Matching-level fusion of FreeReg and MatchAnything correspondences.

Unlike a plain union, each candidate gets a reliability weight:
  - FreeReg edges: weight 1.
  - MatchAnything edges: confidence (normalized), multiplied by a cross-source
    agreement bonus/penalty and by a source-budget factor so the total MA weight
    cannot exceed the total FreeReg weight.
A weighted RANSAC samples hypotheses proportionally to these weights and scores
them by weighted inlier mass, then the hierarchical pose refinement runs.

The point is to let a small set of reliable new correspondences help without a
large set of confident-but-wrong ones outvoting the FreeReg edges.
"""
import numpy as np

import cv2

CONF = 0.999
MIN_EDGES = 6


def cross_source_support(fr_uv, fr_tu, u0, u1, r_src=8.0, r_tgt=10.0):
    """For each MA edge, whether ANY FreeReg edge agrees in both source and target."""
    if len(fr_uv) == 0:
        return np.zeros(len(u0), bool)
    from scipy.spatial import cKDTree
    tree = cKDTree(fr_uv)
    support = np.zeros(len(u0), bool)
    for i, (u, v) in enumerate(zip(u0, u1)):
        cand = tree.query_ball_point(u, r_src)
        for j in cand:
            if np.linalg.norm(v - fr_tu[j]) <= r_tgt:
                support[i] = True
                break
    return support


def build_weights(fr_uv, fr_tu, u0, u1, conf, support,
                  bonus=1.5, penalty=0.7, budget=1.0,
                  support_gamma=0.0, support_floor=0.0):
    w_fr = np.ones(len(fr_uv), np.float64)
    conf = np.asarray(conf, np.float64)
    med = np.median(conf) if len(conf) else 1.0
    w_ma = (conf / max(med, 1e-6)) * np.where(support, bonus, penalty)
    w_ma = np.clip(w_ma, 0.1, 3.0)
    # Support-aware budget: with no cross-source agreement the MA arm should
    # not be able to claim the full FreeReg-weight budget.
    if support_gamma <= 0:
        scale = 1.0
    else:
        frac = float(np.mean(support)) if len(support) else 0.0
        scale = max(frac, 0.0) ** float(support_gamma)
    scale = max(scale, float(support_floor))
    cap = budget * w_fr.sum() * scale
    if w_ma.sum() > cap:
        w_ma *= cap / max(w_ma.sum(), 1e-9)
    uv = np.vstack([fr_uv, u0])
    tu = np.vstack([fr_tu, u1])
    w = np.concatenate([w_fr, w_ma])
    src = np.concatenate([np.zeros(len(w_fr), int), np.ones(len(w_ma), int)])
    return uv, tu, w, src


def weighted_ransac(uv, X, K, weights, thresh=20.0, iters=2000, sample=6,
                    seed=0, weighted=True, src=None, mix=None):
    """Hypotheses sampled by weight; scored by weighted inlier mass.

    mix=(n_fr, n_ma) draws a fixed number of edges from each source per
    hypothesis instead of sampling the pooled pool.
    """
    rng = np.random.RandomState(int(seed))
    uv = np.asarray(uv, np.float64)
    X = np.asarray(X, np.float64)
    w = np.asarray(weights, np.float64) if weighted else np.ones(len(uv))
    n = len(uv)
    if n < sample:
        return None, dict(ok=False, error='too_few')
    groups = None
    if mix is not None and src is not None:
        groups = [np.where(src == s)[0] for s in (0, 1)]
        if any(len(g) < k for g, k in zip(groups, mix)):
            groups = None
    if groups is None:
        p = w / w.sum()
        def draw(_):
            return rng.choice(n, size=sample, replace=False, p=p)
    else:
        def draw(_):
            parts = []
            for g, k in zip(groups, mix):
                pg = w[g] / w[g].sum()
                parts.append(rng.choice(g, size=k, replace=False, p=pg))
            return np.concatenate(parts)
    best = None
    best_score = -1.0
    for _ in range(int(iters)):
        idx = draw(None)
        try:
            ok, rv, tv = cv2.solvePnP(X[idx], uv[idx], K, None, flags=cv2.SOLVEPNP_EPNP)
        except cv2.error:
            continue
        if not ok:
            continue
        pred, _ = cv2.projectPoints(X, rv, tv, K, None)
        err = np.linalg.norm(pred.reshape(-1, 2) - uv, axis=1)
        inl = err < thresh
        score = float(w[inl].sum())
        if score > best_score:
            best_score = score
            best = (rv, tv)
    if best is None:
        return None, dict(ok=False, error='no_hypothesis')
    rv, tv = best
    pred, _ = cv2.projectPoints(X, rv, tv, K, None)
    err = np.linalg.norm(pred.reshape(-1, 2) - uv, axis=1)
    inl = err < thresh
    if inl.sum() < MIN_EDGES:
        return None, dict(ok=False, error='too_few_inliers')
    if not weighted:
        rv, tv = cv2.solvePnPRefineLM(X[inl], uv[inl], K, None, rv, tv)
    return (rv, tv), dict(ok=True, inliers=int(inl.sum()), score=best_score,
                          n=len(uv), n_fr=int((w > 0).sum()))


def pose_matrix(rvec, tvec):
    R, _ = cv2.Rodrigues(rvec)
    T_ts = np.eye(4)
    T_ts[:3, :3] = R
    T_ts[:3, 3] = np.asarray(tvec).reshape(3)
    return np.linalg.inv(T_ts)


def fuse_solve(fr_uv, fr_tu, fr_x, u0, u1, ma_x, conf, K,
               thresh=20.0, iters=2000, seed=0, weighted=True,
               stages=(10.0, 5.0), bonus=1.5, penalty=0.7, budget=1.0,
               r_src=8.0, r_tgt=10.0, mix=None, support_gamma=0.0,
               support_floor=0.0, weighted_refine=False):
    """Return (T_source_to_target, info) for one fused pair."""
    from experiments.freereg_pnp_hier.solve import refine_stages, refine_stages_weighted

    support = cross_source_support(fr_uv, fr_tu, u0, u1, r_src=r_src, r_tgt=r_tgt)
    uv, tu, w, src = build_weights(fr_uv, fr_tu, u0, u1, conf, support,
                                   bonus=bonus, penalty=penalty, budget=budget,
                                   support_gamma=support_gamma,
                                   support_floor=support_floor)
    if not weighted:
        w = np.ones_like(w)
    X = np.vstack([fr_x, ma_x])
    # If the support-aware budget zeroed the MA arm, fall back to the FreeReg
    # edges alone through the same weighted solver (no zero-weight edges enter
    # the refinement).
    if weighted and len(u0) and w[len(fr_uv):].sum() <= 0:
        uv, tu = np.asarray(fr_uv, np.float64), np.asarray(fr_tu, np.float64)
        X = np.asarray(fr_x, np.float64)
        w = np.ones(len(fr_uv), np.float64)
        src = np.zeros(len(fr_uv), int)
    raw, info = weighted_ransac(uv, X, K, w, thresh=thresh, iters=iters,
                                seed=seed, weighted=weighted, src=src, mix=mix)
    if raw is None:
        return None, info
    if weighted and weighted_refine:
        rv, tv, info2 = refine_stages_weighted(uv, X, K, raw[0], raw[1], w,
                                               stages=stages)
    else:
        rv, tv, info2 = refine_stages(uv, X, K, raw[0], raw[1], stages=stages)
    info.update(info2)
    info['n_edges'] = len(uv)
    info['n_fr'] = len(fr_uv)
    info['n_ma'] = len(u0)
    info['n_support'] = int(support.sum())
    return pose_matrix(rv, tv), info
