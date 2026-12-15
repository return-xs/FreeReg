"""Crease reference by *local* two-plane fitting, then a per-segment global fit.

Coarse detection only needs to put a band near a crease.  On each side of the
band a plane is fitted (plane fitting averages the depth quantisation) and the
two planes are intersected.  Refining a single candidate is still noisy because
the plane normals have ~2 deg error; so candidates are clustered into segments
and the two planes are re-fitted on the *pooled* band points of the whole
segment, which gives one precise intersection line per segment.  A segment is
rejected when either side is not planar (RMS > rms_max) or the dihedral angle
is small: curved surfaces and noise never enter the reference.
"""
import cv2
import numpy as np
from scipy import ndimage as ndi

from .common import backproject


def _normals_moments(X, v, win):
    H, W = v.shape
    cnt = cv2.boxFilter(v, -1, (win, win), normalize=False, borderType=cv2.BORDER_REFLECT)
    mu = np.stack([cv2.boxFilter(X[..., i] * v, -1, (win, win), normalize=False,
                                 borderType=cv2.BORDER_REFLECT) for i in range(3)], -1)
    mu /= np.maximum(cnt, 1)[..., None]
    S = np.empty((H, W, 3, 3), np.float32)
    for i in range(3):
        for j in range(i, 3):
            m = (cv2.boxFilter(X[..., i] * X[..., j] * v, -1, (win, win),
                               normalize=False, borderType=cv2.BORDER_REFLECT) /
                 np.maximum(cnt, 1) - mu[..., i] * mu[..., j])
            S[..., i, j] = m
            S[..., j, i] = m
    ev, evec = np.linalg.eigh(S)
    N = evec[..., 0].astype(np.float32)
    s = np.sign(np.sum(N * X, -1))
    N *= np.where(s > 0, -1.0, 1.0)[..., None]
    return N, ev, cnt


def coarse_candidates(D, K, win=25, step=10, ang_deg=18.0, max_dz=0.08,
                      planarity_max=0.012):
    v = (D > 0).astype(np.float32)
    X = backproject(D, K) * v[..., None]
    N, ev, cnt = _normals_moments(X, v, win)
    flat = np.sqrt(np.maximum(ev[..., 0], 0)) < planarity_max
    H, W = D.shape
    best = np.zeros((H, W), np.float32)
    bdir = np.zeros((H, W), np.int8)
    dirs = ((0, 1), (1, 0), (1, 1), (1, -1))
    for k, (dy, dx) in enumerate(dirs):
        y0, y1 = max(0, -step * dy), min(H, H - step * dy)
        x0, x1 = max(0, -step * dx), min(W, W - step * dx)
        a = N[y0:y1, x0:x1]
        b = N[y0 + step * dy:y1 + step * dy, x0 + step * dx:x1 + step * dx]
        ok = (flat[y0:y1, x0:x1] &
              flat[y0 + step * dy:y1 + step * dy, x0 + step * dx:x1 + step * dx])
        Da = D[y0:y1, x0:x1]
        Db = D[y0 + step * dy:y1 + step * dy, x0 + step * dx:x1 + step * dx]
        ok &= (np.abs(Da - Db) < max_dz) & (Da > 0) & (Db > 0)
        ang = np.degrees(np.arccos(np.clip(np.sum(a * b, -1), -1, 1)))
        sub = np.zeros((H, W), np.float32)
        sub[y0:y1, x0:x1] = np.where(ok, ang, 0)
        upd = sub > best
        best = np.where(upd, sub, best)
        bdir = np.where(upd, k, bdir)
    return best > ang_deg, best, bdir, flat


def _fit_plane(Pts):
    if len(Pts) < 60:
        return None
    c = Pts.mean(0)
    _, s, vt = np.linalg.svd(Pts - c, full_matrices=False)
    n = vt[2]
    rms = float(np.sqrt(np.mean((Pts @ n - n @ c) ** 2)))
    return n / np.linalg.norm(n), float(n @ c), rms


def _band_points(p, d, X, D, half, band):
    H, W = D.shape
    u, v = p
    dn = np.array([-d[1], d[0]], float)
    out = {}
    for side, sgn in ((0, -1), (1, 1)):
        ts = np.arange(band[0], band[1] + 1e-9, 1.0) * sgn
        ss = np.arange(-half, half + 1e-9, 1.0)
        tt, ssg = np.meshgrid(ts, ss, indexing='ij')
        q = np.stack([u + tt * d[0] + ssg * dn[0],
                      v + tt * d[1] + ssg * dn[1]], -1).reshape(-1, 2)
        ui = np.round(q[:, 0]).astype(int)
        vi = np.round(q[:, 1]).astype(int)
        ok = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
        ui, vi = ui[ok], vi[ok]
        ok2 = D[vi, ui] > 0
        ui, vi = ui[ok2], vi[ok2]
        if len(ui) < 40:
            return None
        out[side] = X[vi, ui].astype(np.float64)
    return out


def _intersect_line(n1, d1, n2, d2):
    dirv = np.cross(n1, n2)
    L = np.linalg.norm(dirv)
    if L < 1e-9:
        return None, None
    dirv /= L
    A = np.stack([n1, n2, dirv])
    if abs(np.linalg.det(A)) < 1e-9:
        return None, None
    p0 = np.linalg.solve(A, np.array([d1, d2, 0.0]))
    return p0, dirv


def _ray(u, v, K):
    return np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0])


def _point_on_line_near_ray(p0, dirv, ray):
    a = dirv @ dirv
    b = dirv @ ray
    c = ray @ ray
    dd = dirv @ p0
    e = ray @ p0
    den = a * c - b * b
    if abs(den) < 1e-12:
        return None
    tc = (b * e - c * dd) / den
    sc = (a * e - b * dd) / den
    X = p0 + tc * dirv
    return X, float(np.linalg.norm(X - sc * ray))


def crease_reference(P, min_seg=10, rms_max=0.015, ang_min=18.0, band=(5, 20),
                     half=8, nfloor=None):
    """Returns a list of segments {type, uv, n, ang, ...} in the image plane."""
    D, K = P['depth'], P['K']
    H, W = D.shape
    X = backproject(D, K)
    cand, score, bdir, flat = coarse_candidates(D, K)
    if cand.sum() == 0:
        return []
    dirs = (np.array([0, 1.]), np.array([1, 0.]), np.array([1, 1.]) / np.sqrt(2),
            np.array([1, -1.]) / np.sqrt(2))
    ys, xs = np.nonzero(cand)
    # thin: at most one candidate per 3x3 block, keep the strongest response
    key = (ys // 3) * (W // 3 + 1) + xs // 3
    order = np.argsort(-score[ys, xs])
    _, first = np.unique(key[order], return_index=True)
    ys, xs = ys[order][first], xs[order][first]
    recs = []
    for v, u in zip(ys, xs):
        d = dirs[bdir[v, u]]
        p = np.array([u, v], float)
        # The coarse detector localises a crease only to ~+-10 px (its windows
        # are 25 px wide), so the first band fit can be asymmetric.  Fit,
        # project onto the intersection line, re-centre the bands on that point
        # and fit again: two passes bring the estimate onto the crease.
        rec = None
        for _ in range(2):
            bp = _band_points(p, d, X, D, half, band)
            if bp is None:
                break
            f1, f2 = _fit_plane(bp[0]), _fit_plane(bp[1])
            if f1 is None or f2 is None or f1[2] > rms_max or f2[2] > rms_max:
                break
            ang = np.degrees(np.arccos(np.clip(abs(f1[0] @ f2[0]), -1, 1)))
            if ang < ang_min:
                break
            p0, dirv = _intersect_line(f1[0], f1[1], f2[0], f2[1])
            if p0 is None:
                break
            rr = _point_on_line_near_ray(p0, dirv, _ray(p[0], p[1], K))
            if rr is None or rr[1] > 0.06:
                break
            Xp = rr[0]
            uu = K[0, 0] * Xp[0] / Xp[2] + K[0, 2]
            vv = K[1, 1] * Xp[1] / Xp[2] + K[1, 2]
            if not (0 <= uu < W and 0 <= vv < H):
                break
            rec = dict(u=float(uu), v=float(vv), uc=float(u), vc=float(v),
                       d=d, p0=p0, dirv=dirv, ang=ang, bp=bp,
                       n1=f1[0], n2=f2[0])
            p = np.array([uu, vv])
        if rec is not None:
            recs.append(rec)
    if not recs:
        return []
    # cluster candidates in the image
    m = np.zeros((H, W), np.uint8)
    ui = np.clip(np.round([r['u'] for r in recs]).astype(int), 0, W - 1)
    vi = np.clip(np.round([r['v'] for r in recs]).astype(int), 0, H - 1)
    m[vi, ui] = 1
    m = cv2.dilate(m, np.ones((9, 9), np.uint8))
    cl, nc = ndi.label(m, structure=np.ones((3, 3)))
    lab = cl[vi, ui]
    segs = []
    from scipy.signal import savgol_filter
    for c in range(1, nc + 1):
        sel = lab == c
        if sel.sum() < min_seg:
            continue
        Rs = [r for r, s in zip(recs, sel) if s]
        Q = np.array([[r['u'], r['v']] for r in Rs], float)
        # order along the principal direction, then smooth the polyline: a
        # single point's intersection is good to ~2 px but not exact, while the
        # smooth curve through dozens of them is good to a few tenths of a px.
        C = Q - Q.mean(0)
        _, _, vt = np.linalg.svd(C, full_matrices=False)
        t = C @ vt[0]
        o = np.argsort(t)
        Q = Q[o]
        keep = np.ones(len(Q), bool)
        for _ in range(2):
            if keep.sum() < 6:
                break
            w = min(9, (keep.sum() // 2) * 2 - 1)
            if w >= 5:
                uu = savgol_filter(Q[keep, 0], w, 1)
                vv = savgol_filter(Q[keep, 1], w, 1)
                res = np.hypot(Q[keep, 0] - uu, Q[keep, 1] - vv)
                idx = np.nonzero(keep)[0]
                bad = idx[res > 4.0]
                keep[bad] = False
        Q = Q[keep]
        if len(Q) < min_seg:
            continue
        # arc-length resampling every 4 px
        d = np.linalg.norm(np.diff(Q, axis=0), axis=1)
        if d.sum() < 12:
            continue
        s = np.r_[0, np.cumsum(d)]
        ss = np.arange(s[0], s[-1], 4.0)
        uu = np.interp(ss, s, Q[:, 0])
        vv = np.interp(ss, s, Q[:, 1])
        uv = np.stack([uu, vv], 1).astype(np.float32)
        tg = np.gradient(uv, axis=0)
        L = np.linalg.norm(tg, axis=1) + 1e-9
        tg = tg / L[:, None]
        nrm = np.stack([-tg[:, 1], tg[:, 0]], 1)
        ang = float(np.mean([r['ang'] for r in Rs]))
        typ = 'crease'
        if nfloor is not None and any(
                abs(r['n1'] @ nfloor) > np.cos(np.radians(22)) or
                abs(r['n2'] @ nfloor) > np.cos(np.radians(22)) for r in Rs[:20]):
            typ = 'contact'
        segs.append(dict(type=typ, uv=uv, n=nrm.astype(np.float32),
                         ang=ang, src='localplane', comp=c,
                         npts=int(len(Q))))
    return segs
