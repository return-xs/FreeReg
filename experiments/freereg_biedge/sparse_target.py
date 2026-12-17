"""P0 sparse-target optimization: reconstruct target depth from RAW sparse points.

Upstream dense.depth.png was produced by fill_in_fast from raw 10.depth.png and
does not preserve raw observations (2233 raw valid pixels changed >15cm on
pair1).  Here plane labels (upstream dense segmentation) are kept only as a
spatial grouping proposal, while every plane parameter is fitted from RAW
sparse target points only.  Depth inside a label is reconstructed by ray-plane
intersection; labels without enough clean raw points stay unknown.

Training-free; no GT.
"""
import numpy as np
from scipy import linalg as sla


def backproject(D, K):
    H, W = D.shape
    u, v = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    x = (u - K[0, 2]) / K[0, 0] * D
    y = (v - K[1, 2]) / K[1, 1] * D
    return np.stack([x, y, D], -1)


def _robust_plane(pts, tol=0.05, iters=3):
    if len(pts) < 3:
        return None
    Q = pts.copy()
    n = None; d = 0.0
    for _ in range(iters):
        if len(Q) < 3:
            return None
        c = Q.mean(0)
        _, _, vt = np.linalg.svd(Q - c, full_matrices=False)
        n = vt[2] / (np.linalg.norm(vt[2]) + 1e-12)
        d = float(n @ c)
        res = np.abs(pts @ n - d)
        keep = res <= tol
        if keep.sum() < 3:
            break
        if keep.all():
            break
        Q = pts[keep]
    if n is None:
        return None
    if d < 0:
        n, d = -n, -d
    res = np.abs(pts @ n - d)
    inl = res <= max(tol, 0.04)
    if inl.sum() < 3:
        return None
    rms = float(np.sqrt(np.mean(res[inl] ** 2)))
    return n.astype(np.float64), d, int(inl.sum()), rms


def reconstruct_target_from_raw(D_raw, L, K, min_raw_pts=12, max_rms=0.06,
                                max_depth=4.0, plane_tol=0.05):
    """Return D_sparse, L_sparse, normals, info (no GT)."""
    D_raw = np.asarray(D_raw, np.float32)
    L = np.asarray(L)
    H, W = D_raw.shape
    X = backproject(D_raw, K)
    raw_valid = (D_raw > 0) & np.isfinite(D_raw)
    D_out = np.zeros((H, W), np.float32)
    L_out = np.full((H, W), -1, np.int32)
    normals, meta = [], []
    u, v = np.meshgrid(np.arange(W, dtype=np.float32),
                       np.arange(H, dtype=np.float32))
    rx = (u - K[0, 2]) / K[0, 0]
    ry = (v - K[1, 2]) / K[1, 1]
    for j in np.unique(L):
        if j < 0:
            continue
        sel_lab = L == j
        sel_raw = sel_lab & raw_valid
        n_raw = int(sel_raw.sum())
        pts = X[sel_raw]
        fit = _robust_plane(pts, tol=plane_tol) if n_raw >= min_raw_pts else None
        rec = dict(label=int(j), raw_pts=n_raw, area=int(sel_lab.sum()),
                   used=False)
        if fit is None:
            meta.append(rec); continue
        n, d, ninl, rms = fit
        if ninl < min_raw_pts or rms > max_rms:
            meta.append(rec); continue
        # ray-plane intersection z * (n_x*rx + n_y*ry + n_z) = d
        den = n[0] * rx + n[1] * ry + n[2]
        z = np.where(np.abs(den) > 1e-6, d / den, 0).astype(np.float32)
        ok = sel_lab & (z > 0.1) & (z < max_depth) & np.isfinite(z)
        if ok.sum() == 0:
            meta.append(rec); continue
        lid = len(normals)
        D_out[ok] = z[ok]
        L_out[ok] = lid
        normals.append(n.astype(np.float32))
        rec.update(used=True, plane_id=lid, inliers=ninl, rms=float(rms),
                   raw_support_frac=float(ninl / max(n_raw, 1)),
                   coverage=float(ok.sum() / max(sel_lab.sum(), 1)))
        meta.append(rec)
    N = np.stack(normals) if normals else np.zeros((0, 3), np.float32)
    info = dict(n_labels=int(len(np.unique(L[L >= 0]))), n_planes=len(normals),
                used_raw_pts=int(sum(m.get('inliers', 0) for m in meta)),
                total_raw_pts=int(raw_valid.sum()), meta=meta)
    return D_out, L_out, N, info


def raw_target_points(D_raw, K):
    D = np.asarray(D_raw, np.float32)
    H, W = D.shape
    valid = (D > 0) & np.isfinite(D)
    ys, xs = np.nonzero(valid)
    X = backproject(D, K)
    return X[ys, xs].astype(np.float64), ys, xs


def _segment_dist(P, p0, u, L):
    t = (P - p0) @ u
    tc = np.clip(t, 0, L)
    proj = p0[None, :] + tc[:, None] * u[None, :]
    dist = np.linalg.norm(P - proj, axis=1)
    return dist, t


def raw_point_normals(P, k=16, max_rms=0.03):
    """Local plane normals on RAW sparse target points (kNN PCA, no GT)."""
    from scipy.spatial import cKDTree
    if len(P) < max(k, 4):
        return np.zeros((len(P), 3), np.float32), np.zeros(len(P), bool)
    tree = cKDTree(P)
    kk = min(k, len(P))
    dist, idx = tree.query(P, k=kk)
    Q = P[idx]                      # (N,k,3)
    Qc = Q - Q.mean(1, keepdims=True)
    cov = np.einsum('nki,nkj->nij', Qc, Qc) / max(kk, 1)
    vals, vecs = np.linalg.eigh(cov)  # ascending
    n = vecs[:, :, 0]
    rms = np.sqrt(np.maximum(vals[:, 0], 0))
    # ensure deterministic sign (point toward -z/camera)
    n = n * np.where(n[:, 2] > 0, -1.0, 1.0)[:, None]
    ok = (rms <= max_rms) & np.isfinite(rms)
    return n.astype(np.float32), ok


def _support_stats(P, RN, Rflat, ys, xs, p0, u, L, tube, n_bins=8):
    """Finite-segment raw support statistics (normal-consistent points only)."""
    from scipy.spatial import cKDTree
    rec = dict(support_pts=0, finite_pts=0, extension_pts=0,
               coverage=0.0, span=0.0, max_gap=1.0,
               normal_consistency=0.0, rms=0.0, px_ids=(), ext_px_ids=())
    if len(P) == 0:
        return rec
    tree = cKDTree(P)
    mid = 0.5 * (p0 + np.asarray(p0) + L * u)
    idx = tree.query_ball_point(mid, 0.5 * L + tube)
    if not len(idx):
        return rec
    idx = np.asarray(idx)
    Q = P[idx]
    t = (Q - p0) @ u
    tc = np.clip(t, 0, L)
    dvec = Q - (p0[None, :] + tc[:, None] * u[None, :])
    d = np.linalg.norm(dvec, axis=1)
    near = d <= tube
    if not near.any():
        return rec
    idx_n = idx[near]; tn = t[near]; Qn = Q[near]
    finite = (tn >= 0) & (tn <= L)
    ext = ~finite
    rec['extension_pts'] = int(ext.sum())
    if finite.sum() == 0:
        return rec
    idf = idx_n[finite]; tf = tn[finite]; Qf = Qn[finite]
    nf = RN[idf]; ff = Rflat[idf]
    ndot = np.abs(nf @ u)
    nok = ff & (ndot <= 0.5)
    rec['finite_pts'] = int(finite.sum())
    rec['support_pts'] = int(nok.sum())
    rec['normal_consistency'] = float(nok.mean()) if len(nok) else 0.0
    if nok.sum() == 0:
        return rec
    ids = idf[nok]; ts = tf[nok]; Qs = Qf[nok]
    bins = np.clip((ts / max(L, 1e-9) * n_bins).astype(int), 0, n_bins - 1)
    rec['coverage'] = float(len(np.unique(bins)) / n_bins)
    span = float(ts.max() - ts.min())
    rec['span'] = span / max(L, 1e-9)
    st = np.sort(ts)
    if len(st) > 1:
        gaps = np.diff(st)
        # include boundary gaps to endpoints
        gaps = np.r_[st[0], gaps, L - st[-1]]
        rec['max_gap'] = float(gaps.max() / max(L, 1e-9))
    else:
        rec['max_gap'] = 1.0
    rel = Qs - (p0[None, :] + ((Qs - p0) @ u)[:, None] * u[None, :])
    rec['rms'] = float(np.sqrt(np.mean(np.sum(rel * rel, axis=1))))
    rec['_idx'] = ids
    return rec


def _raw_type_supported(e, P, RN, Rflat, ys, xs, D_raw, K, tube=0.06):
    """Check raw structural evidence appropriate to edge type.

    C: near-edge raw points must contain two distinct surface normals
       (angle >= 8 deg), i.e. an actual crease, not a line inside one plane.
    B: raw pixels on the two sides of the projected edge must show a depth
       separation (parallel-plane occlusion boundaries are allowed here).
    P: not yet structurally validated -> conservative False.
    """
    typ = e.get('type', '?')
    p0 = np.asarray(e['p0'], float); p1 = np.asarray(e['p1'], float)
    u = np.asarray(e['u'], float); L = float(e['length'])
    if len(P) < 4 or L <= 1e-6:
        return False, {}
    from scipy.spatial import cKDTree
    tree = cKDTree(P)
    mid = 0.5 * (p0 + p1)
    idx = np.asarray(tree.query_ball_point(mid, 0.5 * L + tube))
    if len(idx) < 4:
        return False, {}
    Q = P[idx]
    t = (Q - p0) @ u
    tc = np.clip(t, 0, L)
    d = np.linalg.norm(Q - (p0[None, :] + tc[:, None] * u[None, :]), axis=1)
    sel = (d <= tube) & (t >= 0) & (t <= L)
    if sel.sum() < 4:
        return False, {}
    ii = idx[sel]
    info = dict(near_pts=int(sel.sum()))
    if typ == 'C':
        n = RN[ii]; f = Rflat[ii]
        keep = f
        n = n[keep]
        info['flat_pts'] = int(len(n))
        if len(n) < 4:
            return False, info
        # max pairwise normal angle (subsample for speed)
        ns = n[:max(4, min(len(n), 24))]
        dots = np.abs(ns @ ns.T)
        ang = np.degrees(np.arccos(np.clip(dots, 0, 1)))
        amax = float(ang.max())
        info['max_normal_angle'] = amax
        if amax < 8.0:
            return False, info
        # two clusters: angle to first normal >8 deg, both >=3 points
        a0 = np.degrees(np.arccos(np.clip(np.abs(n @ n[0]), 0, 1)))
        c1 = a0 >= 8.0; c0 = ~c1
        info['cluster_sizes'] = (int(c0.sum()), int(c1.sum()))
        ok = (c0.sum() >= 3 and c1.sum() >= 3)
        return bool(ok), info
    if typ == 'B':
        # project endpoints to image; find raw pixels near projected segment
        z0, z1 = p0[2], p1[2]
        if z0 <= 0.05 or z1 <= 0.05:
            return False, info
        u0 = np.array([K[0, 0] * p0[0] / z0 + K[0, 2], K[1, 1] * p0[1] / z0 + K[1, 2]])
        u1 = np.array([K[0, 0] * p1[0] / z1 + K[0, 2], K[1, 1] * p1[1] / z1 + K[1, 2]])
        v2 = u1 - u0; L2 = np.linalg.norm(v2)
        if L2 < 1e-3:
            return False, info
        v2 = v2 / L2
        n2 = np.array([-v2[1], v2[0]])
        ry, rx = ys, xs
        # use all raw pixels near the projected segment (radius 8 px)
        # use ALL raw pixels near the projected segment in 2D: background
        # pixels at the other depth are far from the foreground 3D line and
        # would be missed by a 3D-tube prequery.
        uv = np.stack([rx, ry], 1).astype(float)
        mid2 = 0.5 * (u0 + u1)
        tt = (uv - u0) @ v2
        proj = u0[None, :] + np.clip(tt, 0, L2)[:, None] * v2[None, :]
        dist_px = np.linalg.norm(uv - proj, axis=1)
        near_px = (dist_px <= 8.0) & (tt >= 0) & (tt <= L2)
        if near_px.sum() < 6:
            return False, info
        sgn = (uv[near_px] - mid2) @ n2
        zraw = np.asarray(D_raw)[ry[near_px], rx[near_px]]
        pos = sgn > 1.0; neg = sgn < -1.0
        info['side_pts'] = (int(pos.sum()), int(neg.sum()))
        if pos.sum() < 3 or neg.sum() < 3:
            return False, info
        dp = float(np.median(zraw[pos])); dn = float(np.median(zraw[neg]))
        sep = abs(dp - dn)
        info['side_depth_gap'] = sep
        ok = sep > max(0.05, 0.05 * min(dp, dn))
        return bool(ok), info
    # P: no raw structural validation rule yet; do not certify
    return False, info


def refine_edges_with_raw_points(edges, D_raw, K, tube=0.03, min_pts=4,
                                 n_bins=8, dir_tol_deg=15.0,
                                 frame_key=None):
    """Validate/refine edges using RAW sparse target points.

    Coverage uses only finite-segment points (t in [0,L]) that pass local
    normal/planarity consistency; endpoint-exterior points are counted
    separately as extension_pts and never contribute to coverage.  A geometry
    refinement is accepted only if the refined segment itself is re-queried
    and still passes support/span/gap criteria; otherwise the original
    geometry and support stats are kept.
    """
    P, ys, xs = raw_target_points(D_raw, K)
    from scipy.spatial import cKDTree
    tree = cKDTree(P) if len(P) else None
    RN, Rflat = raw_point_normals(P) if len(P) else (np.zeros((0, 3), np.float32), np.zeros(0, bool))
    out = []
    for e in edges:
        rec = dict(e)
        rec.update(raw_support_pts=0, raw_finite_pts=0, raw_extension_pts=0,
                   raw_coverage=0.0, raw_span=0.0, raw_max_gap=1.0,
                   raw_normal_consistency=0.0, raw_surface_pts=0,
                   raw_geometry_refined=False, raw_px_ids=(), raw_ext_px_ids=(),
                   raw_type_ok=False, raw_type_info={}, raw_verified=False,
                   raw_fit_rms=None, raw_ancestry_keys=(),
                   raw_ancestry_ns=('target_raw_depth' if frame_key is None else frame_key))
        if len(P) < 4:
            out.append(rec); continue
        p0 = np.asarray(e['p0'], float); u = np.asarray(e['u'], float); L = float(e['length'])

        def _apply_stats(st, geom_p0, geom_u, geom_L):
            ids = st.get('_idx', np.array([], int))
            rec['raw_support_pts'] = int(st['support_pts'])
            rec['raw_finite_pts'] = int(st['finite_pts'])
            rec['raw_extension_pts'] = int(st['extension_pts'])
            rec['raw_coverage'] = float(st['coverage'])
            rec['raw_span'] = float(st['span'])
            rec['raw_max_gap'] = float(st['max_gap'])
            rec['raw_normal_consistency'] = float(st['normal_consistency'])
            rec['raw_surface_pts'] = int(st['support_pts'])
            rec['raw_px_ids'] = tuple(int(ys[k] * D_raw.shape[1] + xs[k]) for k in ids)
            rec['raw_fit_rms'] = float(st['rms'])
            if frame_key is not None:
                rec['raw_ancestry_keys'] = tuple((str(frame_key), 'target_raw_depth',
                                                   int(ys[k] * D_raw.shape[1] + xs[k]))
                                                  for k in ids)
            else:
                rec['raw_ancestry_keys'] = tuple(('target_raw_depth',
                                                   int(ys[k] * D_raw.shape[1] + xs[k]))
                                                  for k in ids)

        st0 = _support_stats(P, RN, Rflat, ys, xs, p0, u, L, tube, n_bins)
        _apply_stats(st0, p0, u, L)
        # extension px ids (for traceability)
        # (computed cheaply from ball query if needed; leave empty for now)
        # raw structural type validation
        type_ok, tinfo = _raw_type_supported(rec, P, RN, Rflat, ys, xs, D_raw, K,
                                             tube=max(0.06, tube))
        rec['raw_type_ok'] = bool(type_ok); rec['raw_type_info'] = tinfo

        # geometry refinement only from normal-consistent finite support
        ids = st0.get('_idx', np.array([], int))
        if len(ids) >= min_pts:
            Qs = P[ids]
            c = Qs.mean(0)
            _, sv, vt = np.linalg.svd(Qs - c, full_matrices=False)
            ur = vt[0] / (np.linalg.norm(vt[0]) + 1e-12)
            ang = float(np.degrees(np.arccos(np.clip(abs(ur @ u), -1, 1))))
            if ang <= dir_tol_deg:
                if ur @ u < 0:
                    ur = -ur
                tr = (Qs - c) @ ur
                lo, hi = float(tr.min()), float(tr.max())
                orig0 = (p0 - c) @ ur
                a = max(lo, orig0 - 0.08); b = min(hi, orig0 + L + 0.08)
                if b - a >= max(0.08, 0.5 * L):
                    p0r = c + a * ur; Lr = float(b - a)
                    st1 = _support_stats(P, RN, Rflat, ys, xs, p0r, ur, Lr, tube, n_bins)
                    # re-validate refined geometry: enough support, span, low gap
                    if (st1['support_pts'] >= min_pts and
                            st1['span'] >= 0.25 and st1['max_gap'] <= 0.5 and
                            st1['normal_consistency'] >= 0.5):
                        rec['p0'] = p0r; rec['p1'] = p0r + Lr * ur
                        rec['u'] = ur; rec['length'] = Lr
                        rec['raw_geometry_refined'] = True
                        _apply_stats(st1, p0r, ur, Lr)
                        # refresh type info on refined geometry
                        rec['raw_type_ok'], rec['raw_type_info'] = _raw_type_supported(
                            rec, P, RN, Rflat, ys, xs, D_raw, K, tube=max(0.06, tube))
                        old_sigma = float(e.get('sigma', 0.03))
                        rec['sigma'] = float(np.sqrt(old_sigma ** 2 + st1['rms'] ** 2))
        # raw_verified computed in verify function (needs thresholds)
        out.append(rec)
    return out


def verify_edges_with_raw(edges, D_raw, K, tube=0.03, min_pts=4,
                          min_coverage=0.25, min_normal_consistency=0.7,
                          min_span=0.25, max_gap=0.5,
                          frame_key=None, **kw):
    """Attach raw point support/type validation; mark raw_verified edges."""
    out = refine_edges_with_raw_points(edges, D_raw, K, tube=tube,
                                       min_pts=min_pts, frame_key=frame_key, **kw)
    for e in out:
        e['raw_verified'] = bool(
            e.get('raw_type_ok', False) and
            e['raw_support_pts'] >= min_pts and
            e['raw_coverage'] >= min_coverage and
            e['raw_normal_consistency'] >= min_normal_consistency and
            e['raw_span'] >= min_span and
            e['raw_max_gap'] <= max_gap)
    return out


def summarize_raw_verification(edges):
    from collections import Counter
    by_type = {}
    for e in edges:
        t = e.get('type', '?')
        d = by_type.setdefault(t, dict(total=0, verified=0, refined=0))
        d['total'] += 1
        d['verified'] += int(e.get('raw_verified', False))
        d['refined'] += int(e.get('raw_geometry_refined', False))
    return dict(total=len(edges),
                verified=sum(int(e.get('raw_verified', False)) for e in edges),
                refined=sum(int(e.get('raw_geometry_refined', False)) for e in edges),
                raw_pts_ge4=sum(int(e.get('raw_support_pts', 0) >= 4) for e in edges),
                normal_consistent=sum(int(e.get('raw_normal_consistency', 0.0) >= 0.5) for e in edges),
                by_type=by_type)


def verify_corners_with_raw(corners, D_raw, K, radius=0.05, k=6, min_pts=3, frame_key=None):
    """Attach raw sparse target point support to dense-derived target corners."""
    from scipy.spatial import cKDTree
    P, ys, xs = raw_target_points(D_raw, K)
    if len(P) == 0:
        out = []
        for c in corners:
            r = dict(c); r['raw_nn_dists'] = (); r['raw_support_pts'] = 0
            r['raw_verified'] = False; r['raw_ancestry_keys'] = (); out.append(r)
        return out
    tree = cKDTree(P)
    C = np.stack([np.asarray(c['x'], float) for c in corners])
    kk = min(k, len(P))
    dist, idx = tree.query(C, k=kk)
    if kk == 1:
        dist = dist[:, None]; idx = idx[:, None]
    out = []
    for ci, c in enumerate(corners):
        r = dict(c)
        d = np.asarray(dist[ci], float)
        ii = np.asarray(idx[ci]).reshape(-1)
        sel = d <= radius
        r['raw_nn_dists'] = tuple(float(v) for v in d)
        r['raw_support_pts'] = int(sel.sum())
        pids = tuple(int(ys[j] * D_raw.shape[1] + xs[j]) for j in ii[sel])
        r['raw_px_ids'] = pids
        r['raw_ancestry_keys'] = tuple(((str(frame_key), 'target_raw_depth', q) if frame_key is not None
                                        else ('target_raw_depth', q)) for q in pids)
        r['raw_verified'] = bool(sel.sum() >= min_pts)
        out.append(r)
    return out
