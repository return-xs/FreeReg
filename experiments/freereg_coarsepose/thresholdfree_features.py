"""Threshold-free continuous geometry features + probabilistic plane mixture.

D1: continuous local feature fields (no hard geometric thresholds).
D2: robust probabilistic plane mixture; K selected by BIC model evidence;
    soft responsibilities are posterior plane memberships.
D3: continuous boundary/edge field from posterior + geometric feature changes
    (rank-normalized continuous features; no hard B/C/P threshold).
Training-free; no GT.
"""
from __future__ import annotations
import numpy as np
from scipy import ndimage as ndi
from experiments.freereg_biedge.edge_depth_v2 import moment_normals_valid


def _norm_smooth(D, valid, sigma=1.5):
    Dv = np.where(valid, D, 0.0).astype(np.float32)
    vf = valid.astype(np.float32)
    num = ndi.gaussian_filter(Dv * vf, sigma)
    den = ndi.gaussian_filter(vf, sigma)
    return np.where(valid & (den > 1e-4), num / np.maximum(den, 1e-6), 0.0).astype(np.float32)


def local_features(D, K, stride=2):
    """D1 continuous feature fields on a coarse grid."""
    D = np.asarray(D, np.float32)
    valid = np.isfinite(D) & (D > 0.0)
    Dsm = _norm_smooth(D, valid, 1.5)
    N, _, _, Xfull = moment_normals_valid(Dsm, valid, K, win=25)
    dot = np.sum(N * Xfull, axis=2); N[(dot > 0) & valid] *= -1
    for k in range(3):
        N[..., k] = ndi.gaussian_filter(N[..., k] * valid.astype(np.float32), 1.5)
    N /= np.maximum(np.linalg.norm(N, axis=2, keepdims=True), 1e-9)
    ys0 = np.arange(0, D.shape[0], stride); xs0 = np.arange(0, D.shape[1], stride)
    yy, xx = np.meshgrid(ys0, xs0, indexing='ij')
    Dc = np.where(valid[yy, xx], D[yy, xx], 0.0).astype(np.float32)
    vc = valid[yy, xx]
    Nc = N[yy, xx].astype(np.float32)
    X = np.stack([(xx - K[0, 2]) / K[0, 0] * Dc,
                  (yy - K[1, 2]) / K[1, 1] * Dc, Dc], -1).astype(np.float32)
    # continuous local residuals to 4-neighbour tangent plane
    H, W = Dc.shape
    res = []
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        y0, y1 = max(0, -dy), min(H, H - dy); x0, x1 = max(0, -dx), min(W, W - dx)
        m = vc[y0:y1, x0:x1] & vc[y0+dy:y1+dy, x0+dx:x1+dx]
        r = np.abs(np.sum((X[y0+dy:y1+dy, x0+dx:x1+dx] - X[y0:y1, x0:x1]) *
                          Nc[y0:y1, x0:x1], -1))
        arr = np.full((H, W), np.nan, np.float32)
        arr[y0:y1, x0:x1] = np.where(m, r, np.nan)
        res.append(arr)
    with np.errstate(all='ignore'):
        tangent_res = np.nanmedian(np.stack(res, 0), axis=0)
    med = float(np.nanmedian(tangent_res[vc])) if vc.any() else 1e-3
    tangent_res = np.where(np.isfinite(tangent_res), tangent_res, med)
    # continuous normal variation (1 - |n_p.n_q|) and depth log / inverse
    ndiff = np.zeros((H, W), np.float32); cnt = np.zeros((H, W), np.float32)
    for dy, dx in ((1, 0), (0, 1)):
        m = vc[:H-dy, :W-dx] & vc[dy:, dx:]
        d = 1.0 - np.abs(np.sum(Nc[:H-dy, :W-dx] * Nc[dy:, dx:], -1))
        ndiff[:H-dy, :W-dx] += np.where(m, d, 0); ndiff[dy:, dx:] += np.where(m, d, 0)
        cnt[:H-dy, :W-dx] += m; cnt[dy:, dx:] += m
    ndiff = ndiff / np.maximum(cnt, 1.0)
    logD = np.where(vc, np.log(np.maximum(Dc, 1e-3)), 0.0).astype(np.float32)
    invD = np.where(vc, 1.0 / np.maximum(Dc, 1e-3), 0.0).astype(np.float32)
    return dict(D=D, valid=valid, Dc=Dc, vc=vc, X=X, N=Nc, K=K, stride=stride,
                ys0=ys0, xs0=xs0, tangent_res=tangent_res, normal_var=ndiff,
                logD=logD, invD=invD)


def _fit_plane_weighted(X, w):
    ws = float(w.sum())
    if ws <= 1e-9:
        return None
    cen = (X * w[:, None]).sum(0) / ws
    Xc = X - cen
    C = (Xc * w[:, None]).T @ Xc
    _, vecs = np.linalg.eigh(C)
    n = vecs[:, 0]
    n = n / max(np.linalg.norm(n), 1e-9)
    resid = Xc @ n
    d = float(n @ cen)
    sig2 = float((w * resid * resid).sum() / ws)
    return n, d, max(np.sqrt(sig2), 1e-6)


def plane_mixture(feat, k_max=6, n_fit_max=3500, iters=18):
    """Robust probabilistic plane mixture with BIC model selection (D2)."""
    vc = feat['vc']; X = feat['X']; N = feat['N']
    pts = X[vc].astype(np.float64); nrm = N[vc].astype(np.float64)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
    n_all = len(pts)
    if n_all < 10:
        H, W = vc.shape
        return dict(K=0, resp=np.zeros((vc.sum(), 0)), maps={},
                    entropy=np.zeros(0), planes=[], pi=np.zeros(0), bic=np.nan, bic_all={},
                    maps_resp=np.zeros((H, W, 0), np.float32),
                    hard=np.full((H, W), -1, np.int32),
                    ent_map=np.zeros((H, W), np.float32),
                    post_boundary=np.zeros((H, W), np.float32))
    rng = np.random.RandomState(0)
    sub = np.sort(rng.choice(n_all, min(n_all, n_fit_max), replace=False))
    P = pts[sub]; Nn = nrm[sub]; n = len(P)
    # feature scale for initialization: position normalized by median depth extent; normals weighted
    span = float(np.median(np.linalg.norm(P - P.mean(0), axis=1))) + 1e-6
    init_feat = np.concatenate([P / span, 0.7 * Nn], axis=1)
    # normal spread scale estimated from data (continuous)
    tau_n = float(np.median(1.0 - np.abs(np.sum(Nn * np.roll(Nn, 1, 0), 1)))) + 1e-3
    nu = 4.0
    best = None
    results = {}
    for K in range(1, int(k_max) + 1):
        # k-means++ style initialization on [position/span, normal]
        centers = [init_feat[rng.randint(n)].copy()]
        for _ in range(1, K):
            d2 = np.min([np.sum((init_feat - c) ** 2, 1) for c in centers], 0)
            probs = d2 / max(d2.sum(), 1e-12)
            centers.append(init_feat[rng.choice(n, p=probs)].copy())
        centers = np.stack(centers)
        # initial responsibilities from distances
        d2 = np.stack([np.sum((init_feat - c) ** 2, 1) for c in centers], 1)
        R = np.exp(-(d2 - d2.min(1, keepdims=True)) / max(np.median(d2), 1e-3))
        R /= np.maximum(R.sum(1, keepdims=True), 1e-9)
        pi = np.full(K, 1.0 / K)
        planes = []
        for k in range(K):
            w = R[:, k] * pi[k]
            fit = _fit_plane_weighted(P, w)
            if fit is None:
                fit = (np.array([0., 0., 1.]), 0.0, 1.0)
            planes.append(fit)
        # EM
        for _ in range(int(iters)):
            logp = []
            for k, (nk, dk, sk) in enumerate(planes):
                r = np.abs(P @ nk - dk)
                # Student-t robust plane likelihood
                lp_pos = -0.5 * (nu + 1.0) * np.log1p((r * r) / (nu * sk * sk)) - np.log(sk)
                # normal agreement (continuous; undirected)
                align = 1.0 - np.abs(Nn @ nk)
                lp_n = -align / max(tau_n, 1e-3)
                logp.append(np.log(max(pi[k], 1e-12)) + lp_pos + lp_n)
            logp = np.stack(logp, 1)
            mx = logp.max(1, keepdims=True)
            lse = mx + np.log(np.exp(logp - mx).sum(1, keepdims=True))
            ll = float(lse.sum())
            R = np.exp(logp - lse)
            # clamp responsibilities only numerically (no hard assignment)
            R = np.maximum(R, 1e-12); R /= R.sum(1, keepdims=True)
            new_planes = []
            for k in range(K):
                w = R[:, k]
                fit = _fit_plane_weighted(P, w)
                if fit is None:
                    new_planes.append(planes[k])
                else:
                    new_planes.append(fit)
            planes = new_planes
            pi = R.mean(0)
            pi = pi / max(pi.sum(), 1e-9)
        # BIC: params per component (normal 2 + d 1 + sigma 1 + pi 1)
        n_params = 5 * K
        bic = float(-2.0 * ll + n_params * np.log(max(n, 2)))
        results[K] = dict(bic=bic, ll=ll, planes=planes, pi=pi)
        if best is None or bic < best[1]:
            best = (K, bic, results[K])
    K = best[0]; model = best[2]
    planes = model['planes']; pi = model['pi']
    # soft responsibilities for ALL valid coarse points
    logp = []
    for k, (nk, dk, sk) in enumerate(planes):
        r = np.abs(pts @ nk - dk)
        lp_pos = -0.5 * (nu + 1.0) * np.log1p((r * r) / (nu * sk * sk)) - np.log(sk)
        align = 1.0 - np.abs(nrm @ nk)
        lp_n = -align / max(tau_n, 1e-3)
        logp.append(np.log(max(pi[k], 1e-12)) + lp_pos + lp_n)
    logp = np.stack(logp, 1)
    mx = logp.max(1, keepdims=True)
    lse = mx + np.log(np.exp(logp - mx).sum(1, keepdims=True))
    resp = np.exp(logp - lse)
    # continuous posterior entropy (normalized)
    ent = -(resp * np.log(np.maximum(resp, 1e-12))).sum(1) / max(np.log(max(K, 2)), 1e-9)
    # maps back to grid
    H, W = vc.shape
    maps_resp = np.full((H, W, K), np.nan, np.float32)
    maps_resp[vc] = resp.astype(np.float32)
    hard = np.full((H, W), -1, np.int32); hard[vc] = resp.argmax(1)
    ent_map = np.full((H, W), np.nan, np.float32); ent_map[vc] = ent.astype(np.float32)
    # boundary posterior cosine distance adjacent pixels
    bd = np.zeros((H, W), np.float32); cnt = np.zeros((H, W), np.float32)
    for dy, dx in ((1, 0), (0, 1)):
        m = vc[:H-dy, :W-dx] & vc[dy:, dx:]
        ra = maps_resp[:H-dy, :W-dx]; rb = maps_resp[dy:, dx:]
        num = np.nansum(ra * rb, -1)
        den = np.sqrt(np.nansum(ra * ra, -1) * np.nansum(rb * rb, -1)) + 1e-9
        dist = np.where(m, 1.0 - num / den, 0.0)
        bd[:H-dy, :W-dx] += dist; bd[dy:, dx:] += dist
        cnt[:H-dy, :W-dx] += m; cnt[dy:, dx:] += m
    bd = bd / np.maximum(cnt, 1.0)
    return dict(K=int(K), resp=resp, entropy=ent, planes=planes, pi=pi,
                bic=model['bic'], bic_all={k: v['bic'] for k, v in results.items()},
                maps_resp=maps_resp, hard=hard, ent_map=ent_map, post_boundary=bd)


def continuous_edge_field(feat, mix):
    """D3 continuous edge strength field (rank-normalized continuous features)."""
    vc = feat['vc']; Nc = feat['N']; Dc = feat['Dc']; H, W = vc.shape
    post = mix.get('maps_resp', None)
    edge_map = np.zeros((H, W), np.float32); cnt = np.zeros((H, W), np.float32)
    for dy, dx in ((1, 0), (0, 1)):
        m = vc[:H-dy, :W-dx] & vc[dy:, dx:]
        if not m.any():
            continue
        f_norm = 1.0 - np.abs(np.sum(Nc[:H-dy, :W-dx] * Nc[dy:, dx:], -1))
        if post is not None and post.shape[-1] > 0:
            ra = post[:H-dy, :W-dx]; rb = post[dy:, dx:]
            num = np.nansum(ra * rb, -1)
            den = np.sqrt(np.nansum(ra * ra, -1) * np.nansum(rb * rb, -1)) + 1e-9
            f_post = 1.0 - num / den
        else:
            f_post = np.zeros_like(f_norm)
        f_depth = np.abs(np.log(np.maximum(Dc[:H-dy, :W-dx], 1e-3)) -
                         np.log(np.maximum(Dc[dy:, dx:], 1e-3)))
        f_loc = np.abs(feat['normal_var'][:H-dy, :W-dx] - feat['normal_var'][dy:, dx:])
        sc = np.zeros_like(f_post)
        for arr in (f_post, f_norm, f_depth, f_loc):
            v = arr[m]
            sv = np.sort(v)
            n = max(len(sv), 1)
            # tie-aware empirical CDF rank: constant field -> 0.5 (not 1.0)
            lo = np.searchsorted(sv, v, side='left')
            hi = np.searchsorted(sv, v, side='right')
            rank = (lo + hi) / (2.0 * n)
            # continuous magnitude evidence relative to field scale (no hard threshold)
            med = float(np.median(sv))
            amp = v / (v + med + 1e-6)
            sc[m] += rank * amp
        sc /= 4.0
        edge_map[:H-dy, :W-dx] += np.where(m, sc, 0.0)
        edge_map[dy:, dx:] += np.where(m, sc, 0.0)
        cnt[:H-dy, :W-dx] += m; cnt[dy:, dx:] += m
    edge_map = edge_map / np.maximum(cnt, 1.0)
    return dict(edge_score=edge_map)
