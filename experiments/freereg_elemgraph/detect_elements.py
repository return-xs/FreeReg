"""Annotation-free element detection on BOTH sides.

Image : LSD line segments -> convex quads assembled from 4 lines, scored by
        Canny support along the sides.  (Contours fail here: the lid edges are
        broken, the largest closed contour is 484 px^2.)
Cloud : floor plane (largest RANSAC plane) -> height band above the floor ->
        2-D Euclidean clustering in the floor plane -> keep compact, bin-sized
        prisms -> top-face quad (or the footprint at max height when the top
        face is not observable, e.g. the right bin under the black bag).
No pose, no annotation, no GT.
"""
import itertools

import numpy as np
import cv2
from scipy.spatial import cKDTree


# ---------------------------------------------------------------- image side
def lsd_lines(gray, min_len=35):
    L = cv2.createLineSegmentDetector().detect(gray)[0]
    if L is None:
        return []
    L = L.reshape(-1, 4)
    lens = np.linalg.norm(L[:, 2:] - L[:, :2], axis=1)
    L = L[lens >= min_len]
    out = []
    for x1, y1, x2, y2 in L:
        d = np.array([x2 - x1, y2 - y1]); n = np.linalg.norm(d)
        if n < 1e-6: continue
        u = d / n
        out.append(dict(p0=np.array([x1, y1]), u=u, nrm=np.array([-u[1], u[0]]),
                        length=float(n)))
    return out


def _inter(l1, l2):
    den = l1['u'][0] * l2['u'][1] - l1['u'][1] * l2['u'][0]
    if abs(den) < 1e-9: return None
    r = l2['p0'] - l1['p0']
    t = (r[0] * l2['u'][1] - r[1] * l2['u'][0]) / den
    return l1['p0'] + t * l1['u']


def _distmap(edge):
    return cv2.distanceTransform(255 - edge, cv2.DIST_L2, 3)


def _support(Q, D, thr=2.5):
    """fraction of the quad perimeter within thr px of a Canny pixel."""
    H, W = D.shape
    ok, tot = 0, 0
    for k in range(4):
        A, B = Q[k], Q[(k + 1) % 4]
        L = np.linalg.norm(B - A)
        if L < 8: return 0.0
        for t in np.linspace(0, 1, max(3, int(L / 3))):
            p = A + t * (B - A)
            x = int(round(p[0])); y = int(round(p[1]))
            if 0 <= x < W and 0 <= y < H and D[y, x] <= thr:
                ok += 1
            tot += 1
    return ok / max(tot, 1)


def _quad_from_lines(a, b, c, d):
    """4 lines in cyclic order -> 4 corners, or None if degenerate/concave."""
    P = [_inter(a, b), _inter(b, c), _inter(c, d), _inter(d, a)]
    if any(p is None for p in P): return None
    Q = np.array(P)
    if not np.all(np.isfinite(Q)): return None
    # convexity: all cross products of consecutive edges have the same sign
    cr = []
    for k in range(4):
        e1 = Q[(k + 1) % 4] - Q[k]; e2 = Q[(k + 2) % 4] - Q[(k + 1) % 4]
        cr.append(np.cross(e1, e2))
    if not (all(x > 0 for x in cr) or all(x < 0 for x in cr)): return None
    area = 0.5 * abs(np.dot(Q[:, 0], np.roll(Q[:, 1], -1)) - np.dot(Q[:, 1], np.roll(Q[:, 0], -1)))
    return Q, float(area)


def image_quads(img, min_area=900, max_area=60000, min_support=0.75, top=12):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    edge = cv2.Canny(gray, 40, 120)
    D = _distmap(edge)
    lines = lsd_lines(gray)
    # keep the strongest, non-collinear lines
    lines.sort(key=lambda l: -l['length'])
    lines = lines[:28]
    quads = []
    for ids in itertools.combinations(range(len(lines)), 4):
        Ls = [lines[i] for i in ids]
        # need two pairs of roughly-parallel opposite sides
        ang = [np.degrees(np.arctan2(l['u'][1], l['u'][0])) % 180 for l in Ls]
        for perm in ((0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2)):
            A, B, C, Dd = [Ls[perm[i]] for i in range(4)]
            dA = abs(ang[perm[0]] - ang[perm[2]]); dA = min(dA, 180 - dA)
            dB = abs(ang[perm[1]] - ang[perm[3]]); dB = min(dB, 180 - dB)
            if dA > 18 or dB > 18:      # opposite sides must be nearly parallel
                continue
            r = _quad_from_lines(A, B, C, Dd)
            if r is None: continue
            Q, area = r
            if area < min_area or area > max_area: continue
            s = [np.linalg.norm(Q[(k + 1) % 4] - Q[k]) for k in range(4)]
            if min(s) < 12: continue
            sup = _support(Q, D)
            if sup < min_support: continue
            quads.append(dict(Q=Q, area=area, support=sup,
                              sides=np.array(s), aspect=min(s) / max(s),
                              angle=np.mean(ang)))
    # non-maximum suppression on overlapping quads
    quads.sort(key=lambda q: -q['support'] * min(q['area'], 5000))
    keep = []
    for q in quads:
        if all(np.min(np.linalg.norm(q['Q'][:, None] - k['Q'][None], axis=2)) > 6 for k in keep):
            keep.append(q)
        if len(keep) >= top: break
    return keep


# ---------------------------------------------------------------- cloud side
def floor_plane(cloud, iters=1500, thr=0.02):
    rng = np.random.default_rng(0)
    best = None
    for _ in range(iters):
        S = cloud[rng.choice(len(cloud), 3, replace=False)]
        n = np.cross(S[1] - S[0], S[2] - S[0]); L = np.linalg.norm(n)
        if L < 1e-9: continue
        n = n / L; d = float(n @ S[0])
        k = int((np.abs(cloud @ n - d) < thr).sum())
        if best is None or k > best[0]: best = (k, n, d)
    _, n, d = best
    I = cloud[np.abs(cloud @ n - d) < thr]
    c = I.mean(0); _, _, vt = np.linalg.svd(I - c, full_matrices=False)
    n = vt[2] / np.linalg.norm(vt[2]); d = float(n @ c)
    return n, d, len(I)


def _clusters2d(P2, rad=0.08, min_n=60):
    tr = cKDTree(P2)
    pairs = tr.query_pairs(rad)
    par = list(range(len(P2)))
    def f(a):
        while par[a] != a:
            par[a] = par[par[a]]; a = par[a]
        return a
    for a, b in pairs:
        ra, rb = f(a), f(b)
        if ra != rb: par[ra] = rb
    lab = np.array([f(i) for i in range(len(P2))])
    return [np.nonzero(lab == l)[0] for l in np.unique(lab) if (lab == l).sum() >= min_n]


def _remove_planes(P, iters=800, thr=0.02, min_inl=700, max_planes=6, seed=0):
    """drop the inliers of the large planes (floor + walls).  The bins are
    curved, so they survive; without this the walls connect everything into one
    cluster."""
    rng = np.random.default_rng(seed)
    keep = np.ones(len(P), bool)
    for _ in range(max_planes):
        Q = P[keep]
        if len(Q) < min_inl: break
        best = None
        for _ in range(iters):
            S = Q[rng.choice(len(Q), 3, replace=False)]
            nn = np.cross(S[1] - S[0], S[2] - S[0]); L = np.linalg.norm(nn)
            if L < 1e-9: continue
            nn = nn / L; dd = float(nn @ S[0])
            k = int((np.abs(Q @ nn - dd) < thr).sum())
            if best is None or k > best[0]: best = (k, nn, dd)
        k, nn, dd = best
        if k < min_inl: break
        keep &= ~(np.abs(P @ nn - dd) < thr)
    return keep


def _clusters3d(P, rad=0.06, min_n=100):
    tr = cKDTree(P)
    pairs = tr.query_pairs(rad)
    par = list(range(len(P)))
    def f(a):
        while par[a] != a:
            par[a] = par[par[a]]; a = par[a]
        return a
    for a, b in pairs:
        ra, rb = f(a), f(b)
        if ra != rb: par[ra] = rb
    lab = np.array([f(i) for i in range(len(P))])
    out = []
    for l in np.unique(lab):
        idx = np.nonzero(lab == l)[0]
        if len(idx) >= min_n:
            out.append(idx)
    return out


def cloud_elements(cloud, ring_lo=0.03, ring_hi=0.13, rad=0.04, min_n=60,
                   min_ext=0.15, max_ext=0.60, top_k=8):
    """Base rings on the floor -> oriented footprint rectangle -> vertical column
    -> top-face quad.

    A ring is the cleanest seed for a standing object: above 13 cm the walls
    dominate, and the baseboard is a long thin strip that the compactness test
    rejects.  The min-area rectangle of the ring is *oriented*, so the column
    does not sweep up the wall behind the bin (that was the failure of the
    axis-aligned box and of the cylinder).
    """
    n, d, nin = floor_plane(cloud)
    h = cloud @ n - d
    far = h[np.abs(h) > 0.05]
    sgn = -1.0 if (len(far) and np.median(far) < 0) else 1.0
    hh = h * sgn
    ring = np.nonzero((hh > ring_lo) & (hh < ring_hi))[0]
    P = cloud[ring]
    e1 = np.cross(n, [0, 0, 1.0])
    if np.linalg.norm(e1) < 1e-3: e1 = np.cross(n, [0, 1.0, 0])
    e1 = e1 / np.linalg.norm(e1); e2 = np.cross(n, e1)
    A2 = np.stack([P @ e1, P @ e2], 1)
    rings = []
    for idx in _clusters2d(A2, rad, min_n):
        ext = A2[idx].max(0) - A2[idx].min(0)
        if ext.min() < min_ext or ext.max() > max_ext: continue
        rings.append((len(idx), idx))
    rings.sort(key=lambda r: -r[0])
    out = []
    for cnt, idx in rings[:top_k]:
        (cx, cy), (w0, h0), ang = cv2.minAreaRect(A2[idx].astype(np.float32))
        th = np.radians(ang); ca, sa = np.cos(th), np.sin(th)
        rel = np.stack([cloud @ e1 - cx, cloud @ e2 - cy], 1)
        lx = ca * rel[:, 0] + sa * rel[:, 1]
        ly = -sa * rel[:, 0] + ca * rel[:, 1]
        inside = (np.abs(lx) <= w0 / 2 + 0.02) & (np.abs(ly) <= h0 / 2 + 0.02)
        col = np.nonzero(inside & (hh > 0.02) & (hh < 1.2))[0]
        if len(col) < 80: continue
        C = cloud[col]; hc = hh[col]
        m = hc > hc.max() - 0.08
        T = C[m]
        src = 'top'
        if len(T) < 25:
            T = C[hc > np.percentile(hc, 90)]; src = 'top-p90'
        c = T.mean(0); _, _, vt = np.linalg.svd(T - c, full_matrices=False)
        nt = vt[2] / np.linalg.norm(vt[2])
        t1 = np.cross(nt, n)
        if np.linalg.norm(t1) < 1e-3: t1 = e1.copy()
        t1 = t1 / np.linalg.norm(t1); t2 = np.cross(nt, t1)
        A = np.stack([T @ t1, T @ t2], 1)
        # the ELEMENT rectangle is an ORIENTED rectangle, not an axis-aligned
        # bounding box in an arbitrary basis (the bbox was 0.02-0.16 m off and
        # produced a 177 deg flip)
        (r0, r1), (w, hh2), ang = cv2.minAreaRect(np.ascontiguousarray(A, np.float32))
        if min(w, hh2) < 0.12: continue          # thin strips are baseboard/wall, not a lid
        if hc.max() < 0.20: continue             # a lid sits above the floor
        if abs(float(nt @ n)) < 0.72: continue    # a lid is up-facing
        B = np.array([[np.cos(np.radians(ang)), -np.sin(np.radians(ang))],
                      [np.sin(np.radians(ang)), np.cos(np.radians(ang))]])
        quad2 = np.array([[-w / 2, -hh2 / 2], [w / 2, -hh2 / 2],
                          [w / 2, hh2 / 2], [-w / 2, hh2 / 2]])
        pts2 = (B @ quad2.T).T + np.array([r0, r1])
        corners = pts2[:, :1] * t1[None, :] + pts2[:, 1:] * t2[None, :]
        ctr = corners.mean(0)
        ctr = ctr + (float(nt @ c) - nt @ ctr) * nt
        corners = corners + (float(nt @ c) - nt @ corners.mean(0)) * nt[None, :]
        # base-ring rectangle on the floor (cross-height structure)
        (rc0, rc1), (rw, rh), rang = cv2.minAreaRect(A2[idx].astype(np.float32))
        Bq = np.array([[-rw / 2, -rh / 2], [rw / 2, -rh / 2], [rw / 2, rh / 2], [-rw / 2, rh / 2]])
        th_ = np.radians(rang)
        Bm = np.array([[np.cos(th_), -np.sin(th_)], [np.sin(th_), np.cos(th_)]])
        rp = (Bm @ Bq.T).T + np.array([rc0, rc1])
        ring_corners = np.array([p[0] * e1 + p[1] * e2 + (d + 0.0) * n for p in rp])
        # footprint convex hull of the COLUMN (view-independent vertical edges)
        # the BODY, not the whole column: the lid overhangs and would widen the
        # footprint (the left bin's hull was 0.7 m because of the lid)
        body_m = hc < 0.55
        colP = C[body_m] if body_m.sum() >= 50 else C
        Acol = np.stack([colP @ e1, colP @ e2], 1)
        hull = cv2.convexHull(Acol.astype(np.float32))
        peri = cv2.arcLength(hull, True)
        hp = cv2.approxPolyDP(hull, 0.03 * peri, True).reshape(-1, 2)
        hull_corners = np.array([p[0] * e1 + p[1] * e2 + (d + 0.0) * n for p in hp])
        out.append(dict(corners=corners, n=int(len(T)), src=src,
                        hull_corners=hull_corners,
                        size=[float(w), float(hh2)], height=float(hc.max()),
                        ring_n=int(cnt), aspect=float(min(w, hh2) / max(w, hh2)),
                        center=ctr, ring_corners=ring_corners,
                        ring_size=[float(rw), float(rh)], ring_idx=ring[idx]))
    return out, (n, d, nin)


# ------------------------------------------------ image side (depth-driven)
def _backproject(d, K):
    H, W = d.shape
    v, u = np.mgrid[0:H, 0:W]
    x = (u - K[0, 2]) / K[0, 0]; y = (v - K[1, 2]) / K[1, 1]
    return np.stack([x * d, y * d, d], -1)


def _normals(d, K):
    X = _backproject(d, K)
    gx = np.zeros_like(X); gy = np.zeros_like(X)
    gx[:, 1:-1] = X[:, 2:] - X[:, :-2]
    gy[1:-1] = X[2:] - X[:-2]
    n = np.cross(gx, gy)
    nn = np.linalg.norm(n, axis=-1, keepdims=True)
    return n / np.maximum(nn, 1e-12)


def image_elements(depth, K, up_thr=0.82, h_lo=0.03, h_hi=0.45,
                   min_area=800, close=5):
    """Structural elements from monocular depth (no annotation, no GT).

    A standing object shows a small UP-FACING surface (its lid) a little above
    the floor.  Floor plane -> up direction -> up-facing components -> boundary
    -> 4 fitted side lines -> corners.  This replaces the "assemble 4 arbitrary
    LSD lines into a convex quad" detector, which produced quads floating on the
    wall because the four sides need not belong to the same object.
    """
    d = np.asarray(depth, float)
    d = np.where(np.isfinite(d) & (d > 1e-3), d, 0.0)
    X = _backproject(d, K)
    P = X.reshape(-1, 3)[::7]
    rng = np.random.default_rng(0)
    best = None
    for _ in range(1500):
        S = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(S[1] - S[0], S[2] - S[0]); L = np.linalg.norm(n)
        if L < 1e-9: continue
        n = n / L; dd = float(n @ S[0])
        k = int((np.abs(P @ n - dd) < 0.02 * max(np.median(np.linalg.norm(P, axis=1)), 1e-6)).sum())
        if best is None or k > best[0]: best = (k, n, dd)
    _, nf, df = best
    zmed = float(np.median(np.linalg.norm(X[d > 0], axis=1)))
    h = (X @ nf - df) / max(zmed, 1e-9)
    nrm = _normals(d, K)
    mask = ((np.abs(nrm @ nf) > up_thr) & (h > h_lo) & (h < h_hi) & (d > 0)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((close, close), np.uint8))
    nlab, lab, stats, cent = cv2.connectedComponentsWithStats(mask, 8)
    out = []
    for i in range(1, nlab):
        a = int(stats[i, cv2.CC_STAT_AREA])
        if a < min_area: continue
        m = (lab == i).astype(np.uint8)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = max(cnts, key=cv2.contourArea)
        pts = c.reshape(-1, 2).astype(float)
        peri = cv2.arcLength(c, True)
        ap = None
        for e in (0.02, 0.03, 0.04, 0.05, 0.06, 0.08):
            cand = cv2.approxPolyDP(c, e * peri, True)
            if len(cand) == 4:
                ap = cand.reshape(-1, 2).astype(float); break
        if ap is None: continue
        idx = sorted(set(int(np.argmin(np.linalg.norm(pts - q, axis=1))) for q in ap))
        if len(idx) != 4: continue
        lines = []
        ok = True
        for k in range(4):
            a0, b0 = idx[k], idx[(k + 1) % 4]
            S = pts[a0:b0 + 1] if b0 > a0 else np.vstack([pts[a0:], pts[:b0 + 1]])
            if len(S) < 6: ok = False; break
            c0 = S.mean(0); _, _, vt = np.linalg.svd(S - c0, full_matrices=False)
            lines.append((c0, vt[0]))
        if not ok: continue
        Q = []
        for k in range(4):
            (c1, u1), (c2, u2) = lines[k - 1], lines[k]
            den = u1[0] * u2[1] - u1[1] * u2[0]
            if abs(den) < 1e-9: ok = False; break
            t = ((c2 - c1)[0] * u2[1] - (c2 - c1)[1] * u2[0]) / den
            Q.append(c1 + t * u1)
        if not ok: continue
        Q = np.array(Q)
        # ---- soft parallelogram regularisation (NO hard thresholds) ----
        # A lid is a rectangle in 3D; its projection is a quadrilateral whose
        # opposite sides stay parallel up to perspective.  Instead of deciding
        # "ratio > 1.3 -> replace by a rectangle", the fit minimises
        #     contour distance  +  lam * (parallelism violation in pixels)
        # so the data and the structural prior trade off continuously.  lam is
        # a scale-free weight (same px units), not a per-scene constant.
        from scipy.optimize import least_squares as _ls
        def _res(p):
            Qq = p.reshape(4, 2); r = []
            uu = []
            for k in range(4):
                A, B = Qq[k], Qq[(k + 1) % 4]; AB = B - A; L = np.linalg.norm(AB)
                uu.append(AB / max(L, 1e-9))
                if L < 1e-6: r.append(1e3); continue
                t = np.clip(((pts - A) @ AB) / (L * L), 0, 1)
                r.append(np.linalg.norm(pts - (A + t[:, None] * AB), axis=1).mean())
            Lm = float(np.mean([np.linalg.norm(Qq[(k + 1) % 4] - Qq[k]) for k in range(4)]))
            # opposite sides (0,2) and (1,3) should stay parallel
            r.append(0.15 * Lm * np.linalg.norm(uu[0] - uu[2]))
            r.append(0.15 * Lm * np.linalg.norm(uu[1] - uu[3]))
            for q in Qq:
                r.append(0.25 * float(np.min(np.linalg.norm(pts - q, axis=1))))
            return np.array(r)
        try:
            _sol = _ls(_res, Q.ravel(), method='trf', diff_step=1e-3, max_nfev=500)
            Q = _sol.x.reshape(4, 2)
        except Exception:
            pass
        s = [np.linalg.norm(Q[(k + 1) % 4] - Q[k]) for k in range(4)]
        if min(s) < 12: continue
        # fill ratio: how much of the quad is covered by the up-facing mask
        qm = np.zeros_like(mask)
        cv2.fillConvexPoly(qm, np.round(Q).astype(np.int32), 1)
        fill = float(m.sum()) / max(int(qm.sum()), 1)
        if fill < 0.55: continue
        out.append(dict(Q=Q, area=a, support=fill, sides=np.array(s),
                        aspect=min(s) / max(s), h=float(np.median((X[lab == i] @ nf - df) / max(zmed, 1e-9)))))
    out.sort(key=lambda q: -q['area'])
    return out


def image_base_corners(depth, K, lid_quad, up_thr=0.82, h_lo=0.03, h_hi=1.4):
    """Bottom contact corners of the element under a lid quad.

    The object mask is everything above the floor; its lowest silhouette under
    the lid is where the element meets the floor.  The two ends of that bottom
    contour are the visible base corners -- exactly the non-coplanar points the
    lid-only correspondence lacks.
    """
    d = np.asarray(depth, float)
    d = np.where(np.isfinite(d) & (d > 1e-3), d, 0.0)
    X = _backproject(d, K)
    P = X.reshape(-1, 3)[::7]
    rng = np.random.default_rng(0)
    best = None
    for _ in range(1500):
        S = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(S[1] - S[0], S[2] - S[0]); L = np.linalg.norm(n)
        if L < 1e-9: continue
        n = n / L; dd = float(n @ S[0])
        k = int((np.abs(P @ n - dd) < 0.02 * max(np.median(np.linalg.norm(P, axis=1)), 1e-6)).sum())
        if best is None or k > best[0]: best = (k, n, dd)
    _, nf, df = best
    zmed = float(np.median(np.linalg.norm(X[d > 0], axis=1)))
    h = (X @ nf - df) / max(zmed, 1e-9)
    obj = ((h > h_lo) & (h < h_hi) & (d > 0)).astype(np.uint8)
    obj = cv2.morphologyEx(obj, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    nlab, lab = cv2.connectedComponents(obj, 8)
    cx, cy = lid_quad.mean(0)
    cid = lab[int(np.clip(round(cy), 0, lab.shape[0] - 1)), int(np.clip(round(cx), 0, lab.shape[1] - 1))]
    if cid == 0:
        # nearest object pixel to the lid centre
        ys, xs = np.nonzero(lab)
        if len(xs) == 0: return None
        j = int(np.argmin((xs - cx) ** 2 + (ys - cy) ** 2))
        cid = lab[ys[j], xs[j]]
    m = (lab == cid).astype(np.uint8)
    x0 = max(int(np.floor(lid_quad[:, 0].min())) - 6, 0)
    x1 = min(int(np.ceil(lid_quad[:, 0].max())) + 6, m.shape[1] - 1)
    if x1 - x0 < 10: return None
    cols = range(x0, x1 + 1)
    bot = []
    for x in cols:
        ys = np.nonzero(m[:, x])[0]
        if len(ys): bot.append((x, int(ys.max())))
    if len(bot) < 10: return None
    bot = np.array(bot, float)
    # the ends of the bottom contour, trimmed by 5% to avoid single-pixel tails
    k = max(int(0.05 * len(bot)), 1)
    left = bot[k]; right = bot[-1 - k]
    # a middle point of the bottom edge (useful when the base is a chain)
    mid = bot[len(bot) // 2]
    return dict(left=left, right=right, mid=mid, bottom=bot, mask=m)
