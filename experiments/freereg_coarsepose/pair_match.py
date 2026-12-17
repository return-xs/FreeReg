"""Edge-point pair descriptor, voting, 3-point similarity RANSAC + refinement.

Training-free / no GT / no FreeReg branches.
Pose model: similarity x_t = s R x_s + t (metric-depth prior, s near 1).

Written descriptor:
  base = [2.25 * log d, |u_p.e|, |u_q.e|, |u_p.u_q|, ctx_p, ctx_q?]
  full = base + [|n_p.e|, |n_q.e|, |n_p.n_q|, |n_p.u_q|, |n_q.u_p|]
`log d` is NOT scale-invariant; both inputs are metric depth maps. Absolute
normal terms avoid sign/side ambiguity. Two target banks are used: a base
geometry bank for all pairs (missing-normal safe) and a full normal bank for
pairs with valid normals on both endpoints. Proposals respect a unified
proposal_budget (max quick-scored transforms); directions are treated as
undirected in fitting.
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional

import numpy as np
from scipy.spatial import cKDTree

from experiments.freereg_biedge.baseline_fixes import umeyama_points

TYPE_COST = np.array([
    [0.0, 0.22, 0.45],   # B
    [0.22, 0.0, 0.35],   # C
    [0.45, 0.35, 0.0],   # P
], float)

MATCH_CFG = dict(
    maxpts_s=500,
    maxpts_t=500,
    proposal_s=260,
    proposal_t=260,
    nq_pairs=2000,
    topk_raw=120,
    topk_unique=40,
    topk_unique_base=20,
    n_corr=800,
    proposal_budget=8000,
    sim_batch=4000,
    quick_keep=24,
    quick_stride=4,
    thr_quick=0.16,
    thr_quick_deg=25.0,
    thr=0.15,
    dir_thr=25.0,
    scale_lo=0.80,
    scale_hi=1.25,
    refine_dir_weight=0.15,
    refine_n=40,
    refine_iters=4,
    proposals='3pt',        # 3pt | 2pt | both
    type_compat_cost=0.35,
    use_type_compat=True,
    use_normals=True,
    use_context=False,
    max_feat_dist=0.80,
    max_feat_dist_base=0.45,
    min_proposal_support=3,
    seed=0,
)


def _type_id(t):
    s = str(t)
    return 0 if s == 'B' else (1 if s == 'C' else 2)


def _compat_matrix(c0: float = 0.35):
    return TYPE_COST <= c0 + 1e-9


def _unit_rows(A):
    return A / np.maximum(np.linalg.norm(A, axis=-1, keepdims=True), 1e-9)


def _context_val(kind: str) -> float:
    k = str(kind)
    if k == 'T':
        return 1.0
    if k == 'corner':
        return 0.75
    if k == 'endpoint' or k == 'end':
        return 0.5
    return 0.0


def _pair_feature(p, q, u_p, u_q, n_p, n_q):
    v = q - p
    d = float(np.linalg.norm(v))
    if d <= 1e-9:
        return None
    e = v / d
    return np.array([
        np.log(d),
        abs(float(u_p @ e)), abs(float(u_q @ e)), abs(float(u_p @ u_q)),
        abs(float(n_p @ e)), abs(float(n_q @ e)), abs(float(n_p @ n_q)),
        abs(float(n_p @ u_q)), abs(float(n_q @ u_p)),
    ], float)


def _normal_list(NS_row, max_k):
    out = []
    for k in range(NS_row.shape[0]):
        if float(np.linalg.norm(NS_row[k])) > 0.5:
            out.append(NS_row[k])
            if len(out) >= max_k:
                break
    return out


def _build_target_banks(P, U, NS, KIND, sel, use_normals=True, use_context=False):
    P2 = P[sel]; U2 = U[sel]; NS2 = NS[sel]; K2 = KIND[sel]
    base_rows, base_pairs = [], []
    full_rows, full_pairs = [], []
    n = len(sel)
    for ii in range(n):
        for jj in range(ii + 1, n):
            v = P2[jj] - P2[ii]
            d = float(np.linalg.norm(v))
            if d <= 0.15 or d > 3.5:
                continue
            e = v / d
            base = [np.log(d), abs(float(U2[ii] @ e)),
                    abs(float(U2[jj] @ e)), abs(float(U2[ii] @ U2[jj]))]
            if use_context:
                base += [_context_val(K2[ii]), _context_val(K2[jj])]
            base_rows.append(base)
            base_pairs.append((int(sel[ii]), int(sel[jj])))
            if use_normals:
                nis = _normal_list(NS2[ii], 3)
                njs = _normal_list(NS2[jj], 3)
                for ni in nis:
                    for nj in njs:
                        full_rows.append(base + [
                            abs(float(ni @ e)), abs(float(nj @ e)),
                            abs(float(ni @ nj)),
                            abs(float(ni @ U2[jj])), abs(float(nj @ U2[ii]))])
                        full_pairs.append((int(sel[ii]), int(sel[jj])))
    base_rows = np.asarray(base_rows, float) if base_rows else np.zeros((0, 0))
    full_rows = np.asarray(full_rows, float) if full_rows else np.zeros((0, 0))
    return (base_rows, np.asarray(base_pairs, int).reshape(-1, 2),
            full_rows, np.asarray(full_pairs, int).reshape(-1, 2))


def _source_queries(P, U, NS, KIND, ssel, rng, nq_pairs, max_sides=2,
                    use_normals=True, use_context=False):
    nps = len(ssel)
    ii = rng.choice(nps, nq_pairs, replace=True)
    jj = rng.choice(nps, nq_pairs, replace=True)
    ok = ii != jj
    ii, jj = ii[ok], jj[ok]
    base_rows, base_meta = [], []
    full_rows, full_meta = [], []
    for gid, (a_, b_) in enumerate(zip(ii, jj)):
        p, q = int(ssel[a_]), int(ssel[b_])
        for (x, y) in ((p, q), (q, p)):
            v = P[y] - P[x]
            d = float(np.linalg.norm(v))
            if d <= 0.15 or d > 3.5:
                continue
            e = v / d
            ux, uy = U[x], U[y]
            base = [np.log(d), abs(float(ux @ e)), abs(float(uy @ e)),
                    abs(float(ux @ uy))]
            if use_context:
                base += [_context_val(KIND[x]), _context_val(KIND[y])]
            base_rows.append(base)
            base_meta.append((x, y, gid))
            if use_normals:
                nxs = _normal_list(NS[x], max_sides)
                nys = _normal_list(NS[y], max_sides)
                if nxs and nys:
                    for nx in nxs:
                        for ny in nys:
                            full_rows.append(base + [
                                abs(float(nx @ e)), abs(float(ny @ e)),
                                abs(float(nx @ ny)),
                                abs(float(nx @ uy)), abs(float(ny @ ux))])
                            full_meta.append((x, y, gid))
    return (np.asarray(base_rows, float) if base_rows else np.zeros((0, 4)),
            base_meta,
            np.asarray(full_rows, float) if full_rows else np.zeros((0, 9)),
            full_meta)


def batch_similarity(X: np.ndarray, Y: np.ndarray):
    """Batched Umeyama similarity Y ≈ s R X + t for X,Y (H,3,3).

    C = Xc^T Yc = U diag(D) V^T; R = V diag(1,1,det(V U^T)) U^T.
    """
    cx = X.mean(1); cy = Y.mean(1)
    Xc = X - cx[:, None, :]; Yc = Y - cy[:, None, :]
    C = np.einsum('hni,hnj->hij', Xc, Yc)
    U, D, Vt = np.linalg.svd(C)
    V = Vt.transpose(0, 2, 1)
    R = np.einsum('hij,hkj->hik', V, U)
    det = np.linalg.det(R)
    fix = det < 0
    if fix.any():
        V = V.copy()
        V[fix, :, 2] *= -1.0
        R = np.einsum('hij,hkj->hik', V, U)
    var_x = np.sum(Xc * Xc, axis=(1, 2)) + 1e-12
    tr = D[:, 0] + D[:, 1] + np.where(fix, -D[:, 2], D[:, 2])
    s = tr / var_x
    t = cy - s[:, None] * np.einsum('hij,hj->hi', R, cx)
    return R, t, s


def _kabsch(M):
    U, D, Vt = np.linalg.svd(M)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt2 = Vt.copy(); Vt2[2, :] *= -1
        R = Vt2.T @ U.T
    return R


def refine_similarity_points_dirs(X, Y, U, V, init=None, dir_weight=0.15, iters=3):
    """Similarity fit: true point residuals + independent undirected direction
    ablation term maximizing sum |v^T R u| (sign-aligned Procrustes). Scale
    and translation are ALWAYS estimated from true points only. When
    dir_weight==0 this reduces to standard point-only Umeyama rotation update.
    """
    if len(X) < 3:
        raise ValueError('need >=3 points')
    if init is None:
        R, t, s = umeyama_points(X, Y, estimate_scale=True)
    else:
        R, t, s = init
    n = len(X)
    cx = X.mean(0); cy = Y.mean(0)
    Xc = X - cx; Yc = Y - cy
    var_x = float(np.sum(Xc * Xc)) + 1e-12
    for _ in range(max(1, int(iters))):
        M = Xc.T @ Yc
        if dir_weight > 0:
            RU = U @ R.T
            dots = np.sum(V * RU, axis=1)
            sgn = np.where(dots >= 0, 1.0, -1.0)
            Vp = V * sgn[:, None]
            M = M + (float(dir_weight) * var_x / max(n, 1)) * (U.T @ Vp)
        try:
            R = _kabsch(M)
        except Exception:
            break
        Xr = Xc @ R.T
        den = float(np.sum(Xc * Xc)) + 1e-12
        if den > 1e-12:
            s = float(np.sum(Yc * Xr) / den)
        t = cy - s * (cx @ R.T)
    R = _unit_rows(R)
    Xr = Xc @ R.T
    den = float(np.sum(Xc * Xc)) + 1e-12
    if den > 1e-12:
        s = float(np.sum(Yc * Xr) / den)
    t = cy - s * (cx @ R.T)
    return R, t, s


def _select_subset(n, maxn, rng):
    if n <= maxn:
        return np.arange(n)
    return np.sort(rng.choice(n, maxn, replace=False))


def _subset_cloud(cloud, sel):
    out = {}
    for k, v in cloud.items():
        if k == 'records':
            continue
        if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == len(cloud['P']):
            out[k] = v[sel]
        else:
            out[k] = v
    return out


def match_clouds(src: Dict, tgt: Dict, cfg: Optional[Dict] = None) -> Dict:
    c = dict(MATCH_CFG, **(cfg or {}))
    if bool(c.get('use_ratio_test', False)):
        _rt = float(c.get('ratio_thr', 0.85))
        if not (0.0 < _rt < 1.0):
            raise ValueError(f'ratio_thr must be in (0,1), got {_rt}')
    t_start = time.time()
    rng = np.random.RandomState(int(c['seed']))
    sel_s = _select_subset(len(src['P']), int(c['maxpts_s']), rng)
    sel_t = _select_subset(len(tgt['P']), int(c['maxpts_t']), rng)
    S = _subset_cloud(src, sel_s)
    T = _subset_cloud(tgt, sel_t)
    P1, U1, T1, NS1 = S['P'], S['U'], S['T'], S['NS']
    P2, U2, T2, NS2 = T['P'], T['U'], T['T'], T['NS']
    K1 = S.get('KIND', np.zeros(len(P1), object))
    K2 = T.get('KIND', np.zeros(len(P2), object))
    if len(P1) < 3 or len(P2) < 3:
        return dict(hypotheses=[], time_s=time.time() - t_start,
                    stats=dict(n_src=len(P1), n_tgt=len(P2), n_votes=0,
                               n_corr=0, n_triples=0, n_candidates=0))
    tid1 = np.array([_type_id(x) for x in T1], int)
    tid2 = np.array([_type_id(x) for x in T2], int)
    compat = _compat_matrix(float(c['type_compat_cost']))
    use_normals = bool(c.get('use_normals', True))
    use_context = bool(c.get('use_context', False))
    psel_s = np.sort(rng.choice(len(P1), min(int(c['proposal_s']), len(P1)),
                                replace=False))
    psel_t = np.sort(rng.choice(len(P2), min(int(c['proposal_t']), len(P2)),
                                replace=False))
    t_bank = time.time()
    B_base, P_base, B_full, P_full = _build_target_banks(
        P2, U2, NS2, K2, psel_t, use_normals=use_normals,
        use_context=use_context)
    # W matches feature construction (log d coefficient appears once)
    w_base = [2.25, 1.0, 1.0, 1.0] + ([0.5, 0.5] if use_context else [])
    w_full = w_base + [1.5, 1.5, 1.5, 1.0, 1.0]
    Wb = np.asarray(w_base, float)
    Wf = np.asarray(w_full, float)
    tree_b = cKDTree(B_base * Wb) if len(B_base) else None
    tree_f = (cKDTree(B_full * Wf)
              if (use_normals and len(B_full)) else None)
    t_query = time.time()
    qb, qbm, qf, qfm = _source_queries(
        P1, U1, NS1, K1, psel_s, rng, int(c['nq_pairs']), max_sides=2,
        use_normals=use_normals, use_context=use_context)
    votes = {}
    seen_group = set()
    n_quick_queries = 0
    max_fd = float(c.get('max_feat_dist', 1e9))
    max_fd_b = float(c.get('max_feat_dist_base', 1e9))
    kraw = int(c['topk_raw'])
    kuniq = int(c['topk_unique'])
    kuniq_b = int(c['topk_unique_base'])

    def _collect(tree, pairs, W, qrows, qmeta, max_d, k_unique):
        nonlocal n_quick_queries
        if tree is None or len(qrows) == 0:
            return
        use_ratio = bool(c.get('use_ratio_test', False))
        ratio_thr = float(c.get('ratio_thr', 0.85))
        kq = min(kraw, len(pairs))
        dists, idxs = tree.query(qrows * W, k=kq)
        if idxs.ndim == 1:
            idxs = idxs[:, None]; dists = dists[:, None]
        for qi in range(len(qrows)):
            x, y, gid = qmeta[qi]
            seen_tp = {}
            uniq_rank = 0
            if use_ratio:
                # Ratio test must see the first two distinct physical pairs
                # BEFORE any absolute-distance gate; otherwise a clipped second
                # neighbour silently disables the test.
                def _top2(row_idx, row_dist, row_pair_idx):
                    seen = {}
                    out = []
                    for k in range(len(row_dist)):
                        if not np.isfinite(row_dist[k]):
                            continue
                        a, b = row_pair_idx[k]
                        key = (int(a), int(b))
                        if key in seen:
                            continue
                        seen[key] = True
                        out.append((float(row_dist[k]), int(a), int(b)))
                        if len(out) >= 2:
                            break
                    return out
                cand2 = _top2(qi, dists[qi], pairs[idxs[qi]])
                if len(cand2) < 2 and kq < len(pairs):
                    kq2 = min(len(pairs), max(kq * 4, kq + 16))
                    dd2, ii2 = tree.query(qrows[qi] * W, k=kq2)
                    if ii2.ndim == 0:
                        dd2 = dd2[None]; ii2 = ii2[None]
                    cand2 = _top2(qi, dd2, pairs[ii2])
                if len(cand2) < 2:
                    continue
                cand2.sort(key=lambda z: z[0])
                d1, d2 = cand2[0][0], cand2[1][0]
                # zero-distance ambiguity (identical descriptors) is rejected
                if not (d2 > 1e-12 and d1 <= ratio_thr * d2):
                    continue
                if d1 > max_d:
                    continue
                # ratio test keeps only the best distinct physical pair
                _, a, b = cand2[0]
                uniq_rank = 1
                phys = (x, y, a, b)
                gkey = (gid, phys)
                if gkey in seen_group:
                    continue
                seen_group.add(gkey)
                w = 1.0 / uniq_rank
                ka = (x, a); kb = (y, b)
                votes[ka] = votes.get(ka, 0.0) + w
                votes[kb] = votes.get(kb, 0.0) + w
                n_quick_queries += 1
                continue
            cand = []
            for k in range(idxs.shape[1]):
                if dists[qi, k] > max_d:
                    continue
                a, b = pairs[idxs[qi, k]]
                key = (int(a), int(b))
                if key in seen_tp:
                    continue  # duplicate side-combo row within same query
                seen_tp[key] = True
                cand.append((float(dists[qi, k]), int(a), int(b)))
                if len(cand) >= k_unique:
                    break
            for dist_k, a, b in cand:
                uniq_rank += 1
                phys = (x, y, a, b)
                gkey = (gid, phys)
                if gkey in seen_group:
                    continue
                seen_group.add(gkey)
                w = 1.0 / (uniq_rank)
                ka = (x, a); kb = (y, b)
                votes[ka] = votes.get(ka, 0.0) + w
                votes[kb] = votes.get(kb, 0.0) + w
                n_quick_queries += 1

    _collect(tree_f, P_full, Wf, qf, qfm, max_fd, kuniq)
    _collect(tree_b, P_base, Wb, qb, qbm, max_fd_b,
             kuniq if not use_normals else kuniq_b)
    top = sorted(votes.items(), key=lambda kv: -kv[1])[:int(c['n_corr'])]
    if not top:
        return dict(hypotheses=[], time_s=time.time() - t_start,
                    stats=dict(n_src=len(P1), n_tgt=len(P2), n_votes=0,
                               n_corr=0, n_triples=0, n_candidates=0))
    corr = np.array([[s, t] for (s, t), _ in top], int)
    votes_arr = np.array([v for _, v in top], float)
    n_corr = len(corr)
    t2tree = cKDTree(P2)
    sub = np.arange(0, len(P1), max(1, int(c['quick_stride'])))
    P1_sub, U1_sub = P1[sub], U1[sub]
    tid1_sub = tid1[sub]
    n_quick_scored = 0

    def quick_score(R, t, s):
        nonlocal n_quick_scored
        H = len(R)
        if H == 0:
            return np.zeros(0, int)
        n_quick_scored += H
        Xt = np.einsum('hij,mj->hmi', R, P1_sub) * s[:, None, None] + t[:, None, :]
        dd, ii = t2tree.query(Xt.reshape(-1, 3), k=1)
        dd = dd.reshape(H, -1); ii = ii.reshape(H, -1)
        Ut = np.einsum('hij,mj->hmi', R, U1_sub)
        dots = np.sum(Ut * U2[ii], axis=2)
        ang = np.degrees(np.arccos(np.clip(np.abs(dots), 0, 1)))
        ok = dd <= float(c['thr_quick'])
        if bool(c.get('use_type_compat', True)):
            ok &= compat[tid1_sub[None, :], tid2[ii]]
        ok &= ang <= float(c['thr_quick_deg'])
        hit = np.zeros((H, len(P2)), bool)
        rows_idx = np.arange(H)
        for col in range(ok.shape[1]):
            m = ok[:, col]
            if m.any():
                hit[rows_idx[m], ii[m, col]] = True
        return hit.sum(1)

    proposals = []
    n_triples = 0; n_2pt = 0
    pb = int(c.get('proposal_budget', 8000))
    mode = c['proposals']
    if mode == '3pt':
        bud3, bud2 = pb, 0
    elif mode == '2pt':
        bud3, bud2 = 0, pb
    else:
        bud3, bud2 = pb // 2, pb - pb // 2

    def _append_props(R, t, s):
        if len(R) == 0:
            return
        qsc = quick_score(R, t, s)
        ktop = min(int(c['quick_keep']), len(qsc))
        bi = np.argsort(-qsc)[:ktop]
        for k in bi:
            if qsc[k] >= int(c['min_proposal_support']):
                proposals.append((int(qsc[k]), R[k], float(s[k]), t[k]))

    if bud3 > 0:
        # sample 3-point triples until quick-scored transforms reach bud3
        # (or a hard sampling-cap guard is hit); same quick-score budget for
        # every proposal mode is reported via n_quick_scored.
        probs = votes_arr ** 2
        if probs.sum() <= 0:
            probs = np.ones(n_corr)
        probs = probs / probs.sum()
        tri_cap = max(60000, bud3 * 50)
        chunk = 20000
        tried = 0
        scored_3 = 0
        while scored_3 < bud3 and tried < tri_cap:
            nt = min(chunk, tri_cap - tried)
            tried += nt
            n_uni = int(nt * 0.25)
            tri1 = rng.choice(n_corr, size=(nt - n_uni, 3), p=probs)
            tri2 = rng.choice(n_corr, size=(n_uni, 3))
            tri = np.concatenate([tri1, tri2], axis=0)
            ok = (tri[:, 0] != tri[:, 1]) & (tri[:, 0] != tri[:, 2]) & \
                 (tri[:, 1] != tri[:, 2])
            tri = tri[ok]
            cc_all = corr[tri]
            ok2 = (cc_all[:, 0, 0] != cc_all[:, 1, 0]) & \
                  (cc_all[:, 0, 0] != cc_all[:, 2, 0]) & \
                  (cc_all[:, 1, 0] != cc_all[:, 2, 0]) & \
                  (cc_all[:, 0, 1] != cc_all[:, 1, 1]) & \
                  (cc_all[:, 0, 1] != cc_all[:, 2, 1]) & \
                  (cc_all[:, 1, 1] != cc_all[:, 2, 1])
            cc_all = cc_all[ok2]
            n_triples += len(cc_all)
            if len(cc_all) == 0:
                continue
            bs = int(c['sim_batch'])
            for st0 in range(0, len(cc_all), bs):
                if scored_3 >= bud3:
                    break
                cc = cc_all[st0:st0 + bs]
                X = P1[cc[:, :, 0]]; Y = P2[cc[:, :, 1]]
                ex = X[:, 1] - X[:, 0]; ey = X[:, 2] - X[:, 0]
                area2 = np.linalg.norm(np.cross(ex, ey), axis=1)
                gx = Y[:, 1] - Y[:, 0]; gy = Y[:, 2] - Y[:, 0]
                area2_t = np.linalg.norm(np.cross(gx, gy), axis=1)
                ds_ = np.stack([
                    np.linalg.norm(X[:, 1] - X[:, 0], axis=1),
                    np.linalg.norm(X[:, 2] - X[:, 1], axis=1),
                    np.linalg.norm(X[:, 0] - X[:, 2], axis=1)], 1)
                dt_ = np.stack([
                    np.linalg.norm(Y[:, 1] - Y[:, 0], axis=1),
                    np.linalg.norm(Y[:, 2] - Y[:, 1], axis=1),
                    np.linalg.norm(Y[:, 0] - Y[:, 2], axis=1)], 1)
                na_s = area2 / np.maximum(ds_[:, 0] * ds_[:, 1], 1e-9)
                na_t = area2_t / np.maximum(dt_[:, 0] * dt_[:, 1], 1e-9)
                valid = (na_s > 0.12) & (na_t > 0.12) & \
                        (ds_.min(1) > 0.12) & (dt_.min(1) > 0.12)
                if not valid.any():
                    continue
                cc = cc[valid]; X = X[valid]; Y = Y[valid]
                ds_ = ds_[valid]; dt_ = dt_[valid]
                ratios = dt_ / np.maximum(ds_, 1e-6)
                rmean = ratios.mean(1, keepdims=True)
                rdev = np.max(np.abs(ratios - rmean), axis=1) / \
                    np.maximum(rmean[:, 0], 1e-6)
                valid2 = (rdev <= 0.20) & \
                    (rmean[:, 0] >= float(c['scale_lo'])) & \
                    (rmean[:, 0] <= float(c['scale_hi']))
                if not valid2.any():
                    continue
                X = X[valid2]; Y = Y[valid2]
                try:
                    R, t, s = batch_similarity(X, Y)
                except Exception:
                    continue
                good = np.isfinite(s) & (s >= float(c['scale_lo'])) & \
                    (s <= float(c['scale_hi'])) & np.isfinite(t).all(1)
                if not good.any():
                    continue
                R, t, s = R[good], t[good], s[good]
                rem = bud3 - scored_3
                if len(R) > rem:
                    R, t, s = R[:rem], t[:rem], s[:rem]
                scored_3 += len(R)
                _append_props(R, t, s)
    if bud2 > 0:
        # sample 2-point+tangent correspondences; each gives up to 4 sign
        # transforms; cap quick-scored transforms by bud2.
        pair_cap = max(bud2 // 2, 1000)
        aa = rng.randint(0, n_corr, size=pair_cap)
        bb = rng.randint(0, n_corr, size=pair_cap)
        bR, bS, bT = [], [], []
        scored_base = n_quick_scored
        for a, b in zip(aa, bb):
            if n_quick_scored - scored_base >= bud2:
                break
            if a == b:
                continue
            i, j = int(corr[a, 0]), int(corr[b, 0])
            p, q = int(corr[a, 1]), int(corr[b, 1])
            if i == j or p == q:
                continue
            x1, x2 = P1[i], P1[j]; y1, y2 = P2[p], P2[q]
            ds_ = float(np.linalg.norm(x2 - x1)); dt_ = float(np.linalg.norm(y2 - y1))
            if ds_ < 0.15 or dt_ < 0.15:
                continue
            sr = dt_ / ds_
            if not (float(c['scale_lo']) <= sr <= float(c['scale_hi'])):
                continue
            if not (compat[tid1[i], tid2[p]] and compat[tid1[j], tid2[q]]):
                continue
            u1, u2 = U1[i], U1[j]; v1, v2 = U2[p], U2[q]
            es = (x2 - x1) / ds_; et = (y2 - y1) / dt_
            n_2pt += 1
            for s1 in (1, -1):
                for s2 in (1, -1):
                    if n_quick_scored - scored_base + len(bR) >= bud2:
                        break
                    Xd = np.stack([es * ds_, 0.35 * s1 * u1, 0.35 * s2 * u2])
                    Yd = np.stack([et * ds_, 0.35 * v1, 0.35 * v2])
                    try:
                        R = _kabsch(Xd.T @ Yd)
                    except Exception:
                        continue
                    tt = y1 - sr * (R @ x1)
                    bR.append(R); bS.append(sr); bT.append(tt)
                    if len(bR) >= int(c['sim_batch']):
                        _append_props(np.stack(bR), np.stack(bT), np.array(bS))
                        bR.clear(); bS.clear(); bT.clear()
        if bR:
            rem = bud2 - (n_quick_scored - scored_base)
            if rem > 0:
                _append_props(np.stack(bR[:rem]), np.stack(bT[:rem]),
                              np.array(bS[:rem]))

    proposals.sort(key=lambda z: -z[0])
    t_prop = time.time()

    def match_unique(R, t, s, thr, athr):
        Rt = _unit_rows(R)
        Xt = (P1 * s) @ Rt.T + t
        dd, ii = t2tree.query(Xt, k=1)
        dots = np.sum((U1 @ Rt.T) * U2[ii], axis=1)
        ang = np.degrees(np.arccos(np.clip(np.abs(dots), 0, 1)))
        ok = (dd <= thr) & (ang <= athr)
        if bool(c.get('use_type_compat', True)):
            ok &= compat[tid1, tid2[ii]]
        cand = np.where(ok)[0]
        order = cand[np.argsort(dd[cand])]
        used = set(); keep = []
        for k in order:
            j = int(ii[k])
            if j in used:
                continue
            used.add(j); keep.append(int(k))
        return np.array(keep, int), dd, ii, ang

    def refine(R, s, t):
        for it in range(int(c['refine_iters'])):
            thr = 0.18 if it == 0 else (0.14 if it == 1 else 0.12)
            athr = 25.0 if it == 0 else 20.0
            keep, dd, ii, ang = match_unique(R, t, s, thr, athr)
            if len(keep) < 3:
                break
            Xs = P1[keep]; Ys = P2[ii[keep]]
            Us = U1[keep]; Vs = U2[ii[keep]]
            try:
                Rn, tn, sn = refine_similarity_points_dirs(
                    Xs, Ys, Us, Vs, init=(R, t, s),
                    dir_weight=float(c['refine_dir_weight']), iters=2)
            except Exception:
                break
            if not np.isfinite(sn) or not (float(c['scale_lo']) <= sn <=
                                           float(c['scale_hi'])):
                break
            R, s, t = Rn, sn, tn
        keep, dd, ii, ang = match_unique(R, t, s, float(c['thr']),
                                         float(c['dir_thr']))
        R = _unit_rows(R)
        Tmat = np.eye(4); Tmat[:3, :3] = s * R; Tmat[:3, 3] = t
        matches = []
        for k in keep:
            j = int(ii[k])
            matches.append(dict(
                s_idx=int(k), t_idx=int(j),
                xs=[float(v) for v in P1[k]], xt=[float(v) for v in P2[j]],
                pix_s=[float(v) for v in S['PIX'][k]],
                pix_t=[float(v) for v in T['PIX'][j]],
                dir_s=[float(v) for v in U1[k]],
                dir_t=[float(v) for v in U2[j]],
                type_s=str(T1[k]), type_t=str(T2[j]),
                kind_s=str(K1[k]), kind_t=str(K2[j]),
                edge_s=str(S['E'][k]), edge_t=str(T['E'][j]),
                sam3_prompt_s=str(S.get('SAM3_PROMPT', [''] * len(P1))[k]),
                sam3_instance_s=str(S.get('SAM3_INST', [''] * len(P1))[k]),
                sam3_rel_s=str(S.get('SAM3_REL', [''] * len(P1))[k]),
                src_kind_s=str(S.get('SRC_KIND', [''] * len(P1))[k]),
                dist=float(dd[k]), angle_deg=float(ang[k]),
            ))
        inl = len(matches)
        medd = float(np.median(dd[keep])) if inl else 999.0
        mang = float(np.mean(ang[keep])) if inl else 999.0
        return dict(T=Tmat, R=R, s=float(s), t=t, n_pairs=inl,
                    median_d=medd, mean_dir_deg=mang, matches=matches)

    refined = []
    seen = set()
    for qsc, R, s, t in proposals:
        key = (tuple(np.round(R.ravel(), 1)), tuple(np.round(t, 1)),
               round(float(s), 2))
        if key in seen:
            continue
        seen.add(key)
        h = refine(R, s, t)
        h['quick_score'] = int(qsc)
        refined.append(h)
        if len(seen) >= int(c['refine_n']):
            break
    refined.sort(key=lambda h: (-h['n_pairs'], h['mean_dir_deg'], h['median_d']))
    t_end = time.time()
    stats = dict(
        n_src=len(P1), n_tgt=len(P2),
        n_bank_base=len(B_base), n_bank_full=len(B_full),
        n_queries_base=len(qb), n_queries_full=len(qf),
        n_pair_matches=n_quick_queries,
        n_votes=len(votes), n_corr=n_corr,
        n_triples=n_triples, n_2pt_pairs=n_2pt,
        n_quick_scored=n_quick_scored,
        proposal_budget=pb, proposal_mode=mode,
        n_candidates=len(proposals), n_refined=len(refined),
        time_bank_s=t_query - t_bank,
        time_query_vote_s=t_prop - t_query,
        time_total_s=t_end - t_start,
    )
    return dict(hypotheses=refined, time_s=t_end - t_start, stats=stats)
