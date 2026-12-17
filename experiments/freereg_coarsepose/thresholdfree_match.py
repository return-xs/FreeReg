"""Threshold-free D4 soft matching/GNC and D5 continuous posterior (prototype)."""
from __future__ import annotations
import numpy as np
from scipy.spatial import cKDTree
from experiments.freereg_coarsepose import thresholdfree_features as TF, cloud_utils as CU
from experiments.freereg_biedge.baseline_fixes import umeyama_points


def build_target_cloud_tf(feat, mix, edge, max_points=180, cell=8):
    vc = feat['vc']; X = feat['X']; Nc = feat['N']; sc = edge['edge_score']
    pb = mix.get('post_boundary', np.zeros_like(sc))
    wmap = np.where(vc, pb + 0.25 * sc, 0.0).astype(np.float32)
    H, W = vc.shape; pts_x = feat['xs0']; pts_y = feat['ys0']
    planes = mix.get('planes', []); K = int(mix.get('K', 0))
    resp_map = mix.get('maps_resp', None)
    cells = {}
    for y, x in zip(*np.nonzero(vc)):
        key = (int(y) // cell, int(x) // cell)
        val = float(wmap[y, x])
        if key not in cells or val > cells[key][0]:
            cells[key] = (val, int(y), int(x))
    ranked = sorted(cells.values(), key=lambda z: -z[0])[:int(max_points)]
    recs = []
    off = 5
    for s, y, x in ranked:
        if y < 2 or x < 2 or y >= H - 2 or x >= W - 2 or not vc[y, x]:
            continue
        p = X[y, x].astype(float)
        y0, y1 = max(0, y - off), min(H, y + off + 1)
        x0, x1 = max(0, x - off), min(W, x + off + 1)
        # continuous contour tangent: perpendicular to local gradient of the
        # continuous boundary strength, lifted to 3D through local point map.
        gy = float(wmap[min(y + 1, H - 1), x] - wmap[max(y - 1, 0), x])
        gx = float(wmap[y, min(x + 1, W - 1)] - wmap[y, max(x - 1, 0)])
        t2x, t2y = -gy, gx
        l2 = np.hypot(t2x, t2y)
        if l2 > 1e-9:
            t2x /= l2; t2y /= l2
        else:
            t2x, t2y = 1.0, 0.0
        dXu = X[y, min(x + 1, W - 1)] - X[y, max(x - 1, 0)]
        dXv = X[min(y + 1, H - 1), x] - X[max(y - 1, 0), x]
        tang = dXu * t2x + dXv * t2y
        lt = np.linalg.norm(tang)
        if lt > 1e-9:
            tang = tang / lt
        else:
            tang = np.array([1.0, 0.0, 0.0])
        # D2 fitted plane normals of top-2 soft components
        ns = []
        if resp_map is not None and K > 0 and np.isfinite(resp_map[y, x]).all():
            r = resp_map[y, x]; order = np.argsort(-r)
            for kk in order[:min(2, K)]:
                nk = np.asarray(planes[int(kk)][0], float)
                ns.append(nk / max(np.linalg.norm(nk), 1e-9))
        if not ns:
            n = Nc[y, x].astype(float); ln = np.linalg.norm(n)
            ns = [n / ln if ln > 0.5 else np.array([0.0, 0.0, 1.0])]
        ns_arr = np.stack(ns, 0)
        recs.append(dict(uv=[float(pts_x[x]), float(pts_y[y])], x=p, u=tang,
                         type='P', kind='mid', struct='mid', plane_id=str(int(mix['hard'][y, x])),
                         dihedral=0.0, depth_jump=0.0,
                         side_normals=ns_arr, side_mask=np.ones(len(ns_arr), bool),
                         edge_id=f'tf:{y}:{x}', source_kind='tf_edge_field',
                         edge_score=float(s)))
    cloud = CU.package_cloud(recs, max_side=3)
    cloud['SCORE'] = np.array([r['edge_score'] for r in recs], float)
    return cloud


def _pair_feats(P, U, N):
    n = len(P)
    rows = []; pair = []
    for i in range(n):
        for j in range(i + 1, n):
            v = P[j] - P[i]; d = float(np.linalg.norm(v))
            if d <= 1e-6: continue
            e = v / d
            rows.append([np.log(max(d, 1e-6)), abs(float(U[i] @ e)), abs(float(U[j] @ e)),
                         abs(float(U[i] @ U[j])), abs(float(N[i] @ e)), abs(float(N[j] @ e)),
                         abs(float(N[i] @ N[j]))])
            pair.append((i, j))
    return np.asarray(rows, float), np.asarray(pair, int)


def match_tf(src, tgt, n_queries=700, top_k=20, n_hyp=1500, gnc_iters=8, seed=0):
    rng = np.random.RandomState(seed)
    P1, U1 = src['P'], src['U']; NS1 = src['NS']; N1 = NS1[:, 0].copy()
    P2, U2 = tgt['P'], tgt['U']; NS2 = tgt['NS']; N2 = NS2[:, 0].copy()
    # ensure unit normals
    for N in (N1, N2):
        ln = np.linalg.norm(N, axis=1, keepdims=True); ln[ln < 1e-9] = 1.0; N /= ln
    n1, n2 = len(P1), len(P2)
    if n1 < 5 or n2 < 5:
        return dict(T=np.eye(4), evidence=0.0, posterior=np.array([1.0]), matches=[], n_pairs=0)
    F2, pairs2 = _pair_feats(P2, U2, N2)
    F1, pairs1 = _pair_feats(P1, U1, N1)
    # standardize descriptor features using target-bank robust center/scale (continuous, no threshold)
    mu = np.median(F2, 0); sd = 1.4826 * np.median(np.abs(F2 - mu), 0) + 1e-6
    Z2 = (F2 - mu) / sd; Z1 = (F1 - mu) / sd
    # sample source queries (rank/random budget, no distance/direction thresholds)
    qsel = rng.choice(len(Z1), min(int(n_queries), len(Z1)), replace=True)
    Zq = Z1[qsel]; Qpairs = pairs1[qsel]
    tree = cKDTree(Z2)
    kq = min(int(top_k), len(Z2))
    dists, idxs = tree.query(Zq, k=kq)
    S = np.zeros((n1, n2), float)
    for qi in range(len(Zq)):
        qi_src = Qpairs[qi]
        wq = 1.0 / np.sqrt(np.arange(1, kq + 1))  # rank weights, no cutoff
        for k in range(kq):
            ti = idxs[qi, k]; a, b = pairs2[ti]
            # pair may be oriented either way
            w = wq[k] * np.exp(-0.5 * (dists[qi, k] / max(np.median(dists), 1e-6)) ** 2)
            S[qi_src[0], a] += w; S[qi_src[1], b] += w
            S[qi_src[0], b] += 0.5 * w; S[qi_src[1], a] += 0.5 * w
    # Sinkhorn soft assignment on positive similarity (continuous, no threshold)
    Kmat = S - S.max()
    Kmat = np.exp(Kmat / max(np.std(S) + 1e-6, 1e-6))
    Kmat = np.maximum(Kmat, 1e-300)
    u = np.ones(n1); v = np.ones(n2)
    for _ in range(15):
        u = 1.0 / (Kmat @ v + 1e-300); v = 1.0 / (Kmat.T @ u + 1e-300)
        u /= max(u.mean(), 1e-300); v /= max(v.mean(), 1e-300)
    Psoft = (Kmat * u[:, None] * v[None, :])
    Psoft = Psoft / max(Psoft.sum(), 1e-300)
    # continuous candidate correspondences (rank budget; no hard threshold)
    flat = np.argsort(-Psoft.ravel())[:min(120, n1 * n2)]
    ci = flat // n2; cj = flat % n2
    cw = Psoft[ci, cj]; cw = cw / max(cw.sum(), 1e-12)
    # sample triples weighted by soft weights; 3-pt similarity proposals
    Rlist = []; tlist = []; slist = []
    for _ in range(int(n_hyp)):
        tri = rng.choice(len(ci), 3, replace=len(ci) < 3, p=cw)
        if len(set(tri.tolist())) < 3: continue
        ii = ci[tri]; jj = cj[tri]
        if len(set(ii.tolist())) < 3 or len(set(jj.tolist())) < 3: continue
        X = P1[ii]; Y = P2[jj]
        try:
            R, t, s = umeyama_points(X, Y, estimate_scale=True)
        except Exception:
            continue
        if not np.isfinite(s) or s <= 1e-6: continue
        Rlist.append(R); tlist.append(t); slist.append(s)
    if not Rlist:
        return dict(T=np.eye(4), evidence=-1e9, posterior=np.array([1.0]), matches=[], n_pairs=0)
    Rlist = np.stack(Rlist); tlist = np.stack(tlist); slist = np.array(slist)
    # GNC-style continuous refinement over soft candidate correspondences
    Xs = P1[ci]; Yt = P2[cj]; Us = U1[ci]; Ut = U2[cj]; base_w = cw.copy()
    # direction weight is estimated from data scale, not a hard cutoff
    def eval_candidates(Rs, ts, ss):
        # transformed source candidate points for all hypotheses (H,M,3)
        Xt = np.einsum('hij,mj->hmi', Rs, Xs) * ss[:, None, None] + ts[:, None, :]
        res = np.linalg.norm(Xt - Yt[None], axis=2)
        # continuous Cauchy loss with scale = weighted median residual of each hypothesis (estimated)
        out = np.zeros(len(Rs))
        for h in range(len(Rs)):
            r = res[h]
            if len(r) == 0: out[h] = 1e9; continue
            sc = float(np.median(r)) + 1e-6
            out[h] = float((base_w * np.log1p((r / sc) ** 2)).sum())
        return out, res
    losses, res = eval_candidates(Rlist, tlist, slist)
    order = np.argsort(losses)[:min(10, len(losses))]
    best = None
    refined = []
    for oi in order:
        R, t, s = Rlist[oi], tlist[oi], float(slist[oi])
        for it in range(int(gnc_iters)):
            Xt = (Xs @ R.T) * s + t
            r = np.linalg.norm(Xt - Yt, axis=1)
            sc = float(np.median(r)) + 1e-6
            # Cauchy/GNC continuous weight, no cutoff
            w = base_w / (1.0 + (r / sc) ** 2)
            if w.sum() < 1e-12: break
            try:
                Rn, tn, sn = umeyama_points(Xs, Yt, w)
            except Exception:
                break
            if not np.isfinite(sn) or sn <= 1e-6: break
            R, t, s = Rn, tn, float(sn)
        Xt = (Xs @ R.T) * s + t
        r = np.linalg.norm(Xt - Yt, axis=1)
        sc = float(np.median(r)) + 1e-6
        loss = float((base_w * np.log1p((r / sc) ** 2)).sum())
        refined.append((loss, R, t, s, r, sc))
        if best is None or loss < best[0]:
            best = (loss, R, t, s, r, sc)
    loss, R, t, s, r, sc = best
    # D5 continuous posterior over refined pose modes (softmax of negative loss;
    # scale from loss spread, no hard acceptance threshold)
    rl = np.array([z[0] for z in refined], float)
    if len(rl) > 1:
        lsc = float(np.std(rl)) + 1e-6
        post = np.exp(-(rl - rl.min()) / max(lsc, 1e-6)); post /= max(post.sum(), 1e-12)
        ent = float(-(post * np.log(np.maximum(post, 1e-12))).sum() / np.log(len(post)))
    else:
        post = np.ones(1); ent = 0.0
    T = np.eye(4); T[:3, :3] = s * R; T[:3, 3] = t
    # continuous final inlier weights/posterior (no hard inlier cut)
    wfin = base_w / (1.0 + (r / sc) ** 2)
    wfin = wfin / np.maximum(wfin.sum(), 1e-12)
    # report top correspondences for visualization by weight rank
    morder = np.argsort(-wfin)[:min(40, len(wfin))]
    matches = []
    for k in morder:
        i, j = int(ci[k]), int(cj[k])
        matches.append(dict(s_idx=i, t_idx=j,
                            xs=P1[i].tolist(), xt=P2[j].tolist(),
                            pix_s=src['PIX'][i].tolist(), pix_t=tgt['PIX'][j].tolist(),
                            dir_s=U1[i].tolist(), dir_t=U2[j].tolist(),
                            weight=float(wfin[k]), residual=float(r[k]),
                            s_label=f'S{i}', t_label=f'T{j}'))
    # D5: evidence is continuous likelihood (negative robust residual), posterior over hypotheses
    evid = float(-loss / max(sc, 1e-6))
    return dict(T=T, R=R, s=float(s), t=t, evidence=evid, loss=float(loss),
                matches=matches, n_pairs=int((wfin > 0).sum()),
                residual_median=float(np.median(r)), posterior=post,
                posterior_entropy=ent, soft=Psoft, n_hyp=len(Rlist))
