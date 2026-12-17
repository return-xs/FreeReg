"""P0-2 repaired depth-first edge extraction.

Fixes vs experiments/freereg_edgecorner/depth_edges.py:
  1) no cross-edge inpaint / global median: only fill tiny holes inside locally
     depth-consistent patches; large holes / occlusion gaps stay UNKNOWN;
  2) validity-aware 25px moment normals (depth map primary, normals assist);
  3) depth jump requires local valid support on both sides -> no stripe/hole
     salt-noise; depth-continuous creases from normal turn + label boundary;
  4) skeleton junctions retained; collinear gap bridging with length limit;
     finite segments + corners from junctions AND intersections;
  5) unified edge schema: type C/B/P, support, sigma, visibility, provenance,
     ancestry pixel count, channel evidence.
No training, no GT.
"""
import cv2
import numpy as np
from itertools import combinations
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from experiments.freereg_multiedge.creases import _normals_moments
from experiments.freereg_multiedge.common import backproject as _bp
from experiments.freereg_multiedge.e64_clean import visible_gate, prune_spurs, nms_ridge


def repair_depth_no_cross_edge(D, valid=None, hole_radius=2, min_neighbors=6,
                               plane_tol=0.05, rel_spread=0.05, max_hole_px=48):
    """Fill only tiny holes that lie on a locally depth-consistent surface.

    Occlusion jumps / large holes remain 0 = unknown.  No global median/inpaint.
    A connected invalid component larger than max_hole_px is never eroded from
    its boundary (e.g. a 20x20 hole stays entirely unknown).
    """
    D = np.asarray(D, np.float32)
    if valid is None:
        valid = np.isfinite(D) & (D > 0)
    else:
        valid = valid & np.isfinite(D) & (D > 0)
    Dc = np.where(valid, D, 0).astype(np.float32)
    unknown = np.zeros(D.shape, bool)
    filled = np.zeros(D.shape, bool)
    invalid = ~valid
    H, W = D.shape
    # only small invalid components may be filled
    inv_lab, inv_n = ndi.label(invalid, structure=np.ones((3, 3)))
    if inv_n:
        inv_sizes = ndi.sum(invalid, inv_lab, range(1, inv_n + 1))
        ok_comp = np.zeros(inv_n + 1, bool)
        ok_comp[1:] = inv_sizes <= max_hole_px
        small_invalid = invalid & ok_comp[inv_lab]
    else:
        small_invalid = invalid
    unknown |= invalid & ~small_invalid
    ys, xs = np.nonzero(small_invalid)
    r = int(hole_radius)
    for y, x in zip(ys, xs):
        y0, y1 = max(0, y - r), min(H, y + r + 1)
        x0, x1 = max(0, x - r), min(W, x + r + 1)
        nb = D[y0:y1, x0:x1][valid[y0:y1, x0:x1]]
        if len(nb) < min_neighbors:
            unknown[y, x] = True
            continue
        md = float(np.median(nb))
        dev = float(np.max(np.abs(nb - md)))
        if dev <= max(plane_tol, rel_spread * md):
            Dc[y, x] = md
            filled[y, x] = True
        else:
            unknown[y, x] = True
    # invalid pixels that were not visited (should not happen) stay unknown
    unknown |= ~(valid | filled)
    valid_new = valid | filled
    return Dc, valid_new, unknown, filled


def moment_normals_valid(D, valid, K, win=25):
    v = valid.astype(np.float32)
    X = _bp(D, K).astype(np.float32)
    N, ev, cnt = _normals_moments(X * v[..., None], v, win)
    plan = np.sqrt(np.maximum(ev[..., 0], 0)).astype(np.float32)
    support = cv2.boxFilter(v, -1, (win, win), normalize=False,
                            borderType=cv2.BORDER_REFLECT)
    # low support normals are unreliable
    bad = support < 25
    plan = plan.copy()
    plan[bad] = 1e3
    return N.astype(np.float32), plan, support.astype(np.float32), X


def depth_jump_map(D, valid, shifts=(1, 2, 4), rel_thr=0.05, abs_thr=0.05,
                   support_win=5, min_support=8):
    H, W = D.shape
    cnt = cv2.boxFilter(valid.astype(np.float32), -1, (support_win, support_win),
                        normalize=False, borderType=cv2.BORDER_REFLECT)
    ok_support = cnt >= min_support
    score = np.zeros((H, W), np.float32)
    mask = np.zeros((H, W), bool)
    for step in shifts:
        for dy, dx in ((0, step), (step, 0)):
            a = D[:H - dy, :W - dx]; b = D[dy:, dx:]
            va = valid[:H - dy, :W - dx]; vb = valid[dy:, dx:]
            sa = ok_support[:H - dy, :W - dx]; sb = ok_support[dy:, dx:]
            sel = va & vb & sa & sb
            j = np.abs(a - b)
            mn = np.minimum(a, b)
            rel = j / np.maximum(mn, 0.3)
            hit = sel & (j > np.maximum(abs_thr, rel_thr * mn))
            # mark the nearer (foreground) pixel; symmetric directions cover
            fore = a <= b
            sub_m = np.zeros((H, W), bool)
            ys_f, xs_f = np.nonzero(hit & fore)
            sub_m[ys_f, xs_f] = True
            ys_b, xs_b = np.nonzero(hit & ~fore)
            sub_m[ys_b + dy, xs_b + dx] = True
            mask |= sub_m
            sub_s = np.zeros((H, W), np.float32)
            sub_s[:H - dy, :W - dx] = np.where(sel, rel, 0)
            score = np.maximum(score, sub_s)
    return mask, score


def normal_crease_map(D, valid, N, plan, step=6, ang_thr=22.0, max_dz=0.04,
                      planarity_max=0.02, support_win=5, min_support=8):
    H, W = D.shape
    cnt = cv2.boxFilter(valid.astype(np.float32), -1, (support_win, support_win),
                        normalize=False, borderType=cv2.BORDER_REFLECT)
    flat = (plan < planarity_max) & (cnt >= min_support) & valid
    score = np.zeros((H, W), np.float32)
    mask = np.zeros((H, W), bool)
    for dy, dx in ((0, step), (step, 0), (step, step), (step, -step)):
        y0, y1 = max(0, -dy), min(H, H - dy)
        x0, x1 = max(0, -dx), min(W, W - dx)
        a = N[y0:y1, x0:x1]; b = N[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
        Da = D[y0:y1, x0:x1]; Db = D[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
        ok = (flat[y0:y1, x0:x1] & flat[y0 + dy:y1 + dy, x0 + dx:x1 + dx] &
              (np.abs(Da - Db) < max_dz) & (Da > 0) & (Db > 0))
        ang = np.degrees(np.arccos(np.clip(np.abs(np.sum(a * b, -1)), -1, 1)))
        sub = np.zeros((H, W), np.float32)
        sub[y0:y1, x0:x1] = np.where(ok, ang, 0)
        msub = np.zeros((H, W), bool)
        msub[y0:y1, x0:x1] = ok & (ang > ang_thr)
        mask |= msub
        score = np.maximum(score, sub)
    return mask, score


def _prune_mask(mask, min_comp=25):
    lab, n = ndi.label(mask, structure=np.ones((3, 3)))
    if n == 0:
        return mask
    sizes = ndi.sum(mask, lab, range(1, n + 1))
    keep = np.nonzero(sizes >= min_comp)[0] + 1
    return np.isin(lab, keep)


def _clean_sk(mask, min_comp=20, max_spur=12):
    lab, n = ndi.label(mask, structure=np.ones((3, 3)))
    if n:
        sizes = ndi.sum(mask, lab, range(1, n + 1))
        mask = mask & np.isin(lab, np.nonzero(sizes >= min_comp)[0] + 1)
    if max_spur and max_spur > 0:
        mask = prune_spurs(mask, max_spur)
    return mask


def label_boundary_fast(L, plane_normals, min_angle=0.0):
    """Vectorised plane-label boundary mask + dihedral score."""
    H, W = L.shape
    mask = np.zeros((H, W), bool)
    score = np.zeros((H, W), np.float32)
    for dy, dx in ((0, 1), (1, 0)):
        a = L[:H - dy, :W - dx]; b = L[dy:, dx:]
        sel = (a >= 0) & (b >= 0) & (a != b)
        ys, xs = np.nonzero(sel)
        if len(ys) == 0:
            continue
        ia = a[ys, xs].astype(int); ib = b[ys, xs].astype(int)
        if plane_normals is not None and len(plane_normals):
            n1 = plane_normals[ia]; n2 = plane_normals[ib]
            ang = np.degrees(np.arccos(np.clip(np.abs(np.sum(n1 * n2, 1)), -1, 1)))
        else:
            ang = np.full(len(ys), 180.0, np.float32)
        keep = ang >= min_angle
        ys, xs, ang = ys[keep], xs[keep], ang[keep]
        for yy, xx, aa in ((ys, xs, ang), (ys + dy, xs + dx, ang)):
            mask[yy, xx] = True
            np.maximum.at(score, (yy, xx), aa)
    return mask, score


def filter_and_classify_boundary(l_mask, D, valid, r=4, rough_thr=0.08,
                                 jump_abs=0.08, jump_rel=0.06):
    """Vectorised two-side depth roughness gate + B/C classification.

    A label-boundary pixel is kept only if both sides (+-r along boundary normal)
    have >=3 valid depth samples and low local depth spread (roughness <=
    max(rough_thr, 0.04*min median)).  This suppresses noisy dense-depth
    zigzags/stripes (unreliable = dropped, not smoothed across edges).
    """
    from scipy.ndimage import map_coordinates
    H, W = D.shape
    gx = ndi.sobel(l_mask.astype(np.float32), axis=1)
    gy = ndi.sobel(l_mask.astype(np.float32), axis=0)
    mag = np.hypot(gx, gy) + 1e-9
    nx, ny = gx / mag, gy / mag
    ys, xs = np.nonzero(l_mask)
    if len(ys) == 0:
        z = np.zeros((H, W), bool); zf = np.zeros((H, W), np.float32)
        return z, z.copy(), zf, zf.copy(), zf.copy(), z.copy()
    keep = np.ones(len(ys), bool)
    occ = np.zeros(len(ys), bool)
    jump = np.zeros(len(ys), np.float32)
    vis = np.zeros(len(ys), np.float32)
    rough = np.zeros(len(ys), np.float32)
    meds = []
    spreads = []
    for sgn in (1.0, -1.0):
        yc = np.clip(np.round(ys + sgn * r * ny[ys, xs]), 0, H - 1).astype(int)
        xc = np.clip(np.round(xs + sgn * r * nx[ys, xs]), 0, W - 1).astype(int)
        vals = np.stack([D[np.clip(yc + dy, 0, H - 1), np.clip(xc + dx, 0, W - 1)]
                         for dy in (-1, 0, 1) for dx in (-1, 0, 1)], axis=1)
        cnt = (vals > 0).sum(axis=1)
        # vectorised order statistics on 9 samples (nanpercentile on rows was
        # the dominant CPU hotspot, ~3s/pair)
        v = np.where(vals > 0, vals, np.nan)
        sv = np.sort(v, axis=1)  # NaNs sorted to the end
        row = np.arange(len(ys))
        c = np.maximum(cnt, 1)

        def _quant(q):
            # linear interpolation quantile, matching nanpercentile semantics
            pos = q * (c - 1)
            lo = np.clip(np.floor(pos).astype(int), 0, 8)
            hi = np.clip(np.ceil(pos).astype(int), 0, 8)
            frac = pos - lo
            return (1 - frac) * sv[row, lo] + frac * sv[row, hi]

        p10 = np.where(cnt > 0, _quant(0.1), np.nan)
        p90 = np.where(cnt > 0, _quant(0.9), np.nan)
        med = _quant(0.5)
        ok = (cnt >= 3) & np.isfinite(med)
        sp = np.where(ok, p90 - p10, 1e3)
        meds.append(med); spreads.append(sp); keep &= ok
    dif = np.abs(meds[0] - meds[1])
    mn = np.minimum(meds[0], meds[1])
    maxspread = np.maximum(spreads[0], spreads[1])
    valid_sp = maxspread[keep & np.isfinite(maxspread)]
    med_sp = float(np.median(valid_sp)) if len(valid_sp) else rough_thr
    # noise-adaptive: if the depth map is smooth (median two-side spread < 5cm,
    # e.g. DA3), do not break boundaries with a roughness filter; if noisy
    # (dense point-cloud splat depth), filter high local roughness only.
    if med_sp < 0.05:
        thr_img = 10.0
    else:
        thr_img = 0.16
    thr = np.maximum(thr_img, 0.04 * np.where(np.isfinite(mn), mn, 1.0))
    keep &= (maxspread <= thr)
    jump = np.where(keep, dif, 0.0).astype(np.float32)
    occ = keep & (dif > np.maximum(jump_abs, jump_rel * np.where(np.isfinite(mn), mn, 1.0)))
    vis = np.where(keep, 1.0, 0.0).astype(np.float32)
    rough = np.where(keep, np.maximum(spreads[0], spreads[1]), 0.0).astype(np.float32)
    # which side of an occlusion boundary is the visible foreground?
    # compare the pixel's own depth to the two side medians; the foreground
    # side is the one whose own median is smaller by a clear depth gap.
    m0, m1 = meds[0], meds[1]
    d_self = D[ys, xs]
    own0 = np.abs(d_self - m0) <= np.abs(d_self - m1)
    own_med = np.where(own0, m0, m1)
    other_med = np.where(own0, m1, m0)
    thr_jump = np.maximum(jump_abs, jump_rel * np.maximum(np.minimum(m0, m1), 1e-6))
    fg = keep & occ & (own_med < other_med - thr_jump)
    mf = np.zeros((H, W), bool); mf[ys[keep], xs[keep]] = True
    of = np.zeros((H, W), bool); of[ys[occ], xs[occ]] = True
    fgf = np.zeros((H, W), bool); fgf[ys[fg], xs[fg]] = True
    jf = np.zeros((H, W), np.float32); jf[ys, xs] = jump
    vf = np.zeros((H, W), np.float32); vf[ys, xs] = vis
    rf = np.zeros((H, W), np.float32); rf[ys, xs] = rough
    return mf, of, jf, vf, rf, fgf


def clean_label_map(L, min_comp=200, fill_radius=4):
    """Remove small label islands and fill small unknown holes by nearest label."""
    L = np.asarray(L).copy()
    clean = np.full_like(L, -1)
    for lab in np.unique(L):
        if lab < 0:
            continue
        m = L == lab
        cl, n = ndi.label(m, structure=np.ones((3, 3)))
        if n == 0:
            continue
        sizes = ndi.sum(m, cl, range(1, n + 1))
        keep = np.isin(cl, np.nonzero(sizes >= min_comp)[0] + 1)
        clean[keep] = lab
    inv = clean < 0
    if inv.any() and fill_radius > 0:
        dist, idx = ndi.distance_transform_edt(inv, return_indices=True)
        fill = inv & (dist <= fill_radius)
        clean[fill] = clean[idx[0][fill], idx[1][fill]]
    return clean


def crossing_number(sk):
    """True topological junction/endpoint detector (avoids 2x2 staircase false junctions)."""
    H, W = sk.shape
    P = np.pad(sk.astype(np.uint8), 1)
    offs = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    vals = [P[1 + dy:1 + dy + H, 1 + dx:1 + dx + W] for dy, dx in offs]
    cn = np.zeros((H, W), np.uint8)
    for i in range(8):
        cn += (vals[i] == 0) & (vals[(i + 1) % 8] == 1)
    return cn


def _endpoint_tangent(sk, y, x, rad=9):
    y0, y1 = max(0, y - rad), min(sk.shape[0], y + rad + 1)
    x0, x1 = max(0, x - rad), min(sk.shape[1], x + rad + 1)
    ys, xs = np.nonzero(sk[y0:y1, x0:x1])
    if len(ys) < 3:
        return None
    P = np.stack([xs + x0, ys + y0], 1).astype(float)
    P = P - P.mean(0)
    _, _, vt = np.linalg.svd(P, full_matrices=False)
    return vt[0]


def bridge_skeleton_gaps(sk, D, valid, max_gap_px=14, ang_tol=35.0,
                         max_bridges=80):
    """Bridge collinear, depth-consistent endpoint gaps (vectorised candidate search)."""
    sk = sk.copy()
    H, W = sk.shape
    bridge_mask = np.zeros_like(sk)
    cn = crossing_number(sk)
    ends = np.argwhere(sk & (cn == 1))
    if len(ends) < 2:
        return sk, bridge_mask
    tree = cKDTree(ends.astype(float))
    pairs = tree.query_pairs(r=max_gap_px, output_type='ndarray')
    if len(pairs) == 0:
        return sk, bridge_mask
    tang = {}
    cand = []
    for i, j in pairs:
        y1, x1 = map(int, ends[i]); y2, x2 = map(int, ends[j])
        v = np.array([x2 - x1, y2 - y1], float)
        dist = float(np.hypot(*v))
        if dist < 2:
            continue
        vn = v / dist
        for key, (yy, xx), sgn in ((((y1, x1)), (y1, x1), 1), (((y2, x2)), (y2, x2), 1)):
            if key not in tang:
                tang[key] = _endpoint_tangent(sk, yy, xx, rad=7)
        t1, t2 = tang.get((y1, x1)), tang.get((y2, x2))
        if t1 is None or t2 is None:
            continue
        a1 = np.degrees(np.arccos(np.clip(abs(t1 @ vn), -1, 1)))
        a2 = np.degrees(np.arccos(np.clip(abs(t2 @ vn), -1, 1)))
        if a1 > ang_tol or a2 > ang_tol:
            continue
        d1 = D[y1, x1] if valid[y1, x1] else 0
        d2 = D[y2, x2] if valid[y2, x2] else 0
        if d1 <= 0 or d2 <= 0:
            continue
        if abs(d1 - d2) > max(0.06, 0.05 * min(d1, d2)):
            continue
        # Build the ACTUAL rasterized line first; check exactly those pixels
        # (linspace+round differed from cv2.line, allowing bridges over unknown).
        tmp = np.zeros((H, W), np.uint8)
        cv2.line(tmp, (x1, y1), (x2, y2), 1, 1)
        ys_l, xs_l = np.nonzero(tmp)
        if len(ys_l) == 0 or not valid[ys_l, xs_l].all():
            continue
        dl = D[ys_l, xs_l]
        # compare against linear depth interpolation along the line parameter
        # (coordinate-based, order-independent)
        tt = np.hypot(xs_l - x1, ys_l - y1) / max(dist, 1e-6)
        lin = d1 + (d2 - d1) * tt
        if np.max(np.abs(dl - lin)) > max(0.10, 0.08 * min(d1, d2)):
            continue
        cand.append((dist, y1, x1, y2, x2))
    cand.sort()
    used = set()
    for dist, y1, x1, y2, x2 in cand:
        if (y1, x1) in used or (y2, x2) in used:
            continue
        if len(used) // 2 >= max_bridges:
            break
        tmp = np.zeros((H, W), np.uint8)
        cv2.line(tmp, (x1, y1), (x2, y2), 1, 1)
        add = tmp.astype(bool) & ~sk
        if add.sum() == 0:
            continue
        sk |= add
        bridge_mask |= add
        used.add((y1, x1)); used.add((y2, x2))
    return sk, bridge_mask


def _ransac_segments(P, min_inl=15, tol=0.05, min_len=0.15, max_seg=2, seed=0):
    """Fast deterministic trimmed PCA line fit (no random sampling loops)."""
    P = np.asarray(P, float)
    alive = np.ones(len(P), bool)
    segs = []
    for _ in range(max_seg):
        ia = np.where(alive)[0]
        if len(ia) < min_inl:
            break
        Q = P[ia]
        inl = np.ones(len(Q), bool)
        for _it in range(2):
            Q1 = Q[inl]
            if len(Q1) < min_inl:
                break
            c = Q1.mean(0)
            _, _, vt = np.linalg.svd(Q1 - c, full_matrices=False)
            u = vt[0] / (np.linalg.norm(vt[0]) + 1e-12)
            t = (Q - c) @ u
            perp = np.linalg.norm((Q - c) - np.outer(t, u), axis=1)
            new_inl = perp < tol
            if new_inl.sum() < min_inl:
                inl = new_inl
                break
            inl = new_inl
        if inl.sum() < min_inl:
            alive[ia[inl]] = False
            break
        Q1 = Q[inl]
        c = Q1.mean(0)
        _, _, vt = np.linalg.svd(Q1 - c, full_matrices=False)
        u = vt[0] / (np.linalg.norm(vt[0]) + 1e-12)
        t = (Q - c) @ u
        t0, t1 = float(t[inl].min()), float(t[inl].max())
        span = t1 - t0
        perp = np.abs((Q - c) @ np.cross(u, np.array([0, 0, 1.0])))
        rms = float(np.median(np.abs(t[inl] * 0)))  # placeholder replaced below
        # recompute true perpendicular residual
        rel = (Q - c) - np.outer(t, u)
        perp_all = np.sqrt(np.sum(rel * rel, axis=1))
        rms = float(np.median(perp_all[inl]))
        if span >= min_len:
            segs.append(dict(p0=c + t0 * u, p1=c + t1 * u, u=u,
                             length=span, support=int(inl.sum()), rms=rms,
                             inl=ia[inl]))
        alive[ia[inl]] = False
    return segs


def _ordered_paths(mask):
    """Ordered 8-neighbour paths/loops of a branch mask (degree<=2)."""
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return []
    pts = {(int(y), int(x)) for y, x in zip(ys, xs)}
    # 4-neighbours first: at a skeleton corner an 8-neighbour diagonal
    # shortcut can skip the corner pixel (e.g. missing rectangle corner).
    offs = [(1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)]

    def nbrs(y, x):
        return [(y+dy, x+dx) for dy, dx in offs if (y+dy, x+dx) in pts]

    deg = {p: len(nbrs(*p)) for p in pts}
    seen = set(); paths = []
    starts = sorted([p for p in pts if deg[p] <= 1])
    # Endpoints first, then any remaining unvisited pixels (a loop attached to
    # an open tail leaves its second arc without endpoints; seeding only
    # endpoints silently dropped that arc, e.g. table/chair boundary).
    start_list = starts + sorted([p for p in pts if deg[p] > 1])
    for s0 in start_list:
        if s0 in seen:
            continue
        path = [s0]; seen.add(s0)
        cur = s0; prev = None
        while True:
            nxt = [q for q in nbrs(*cur) if q != prev]
            unv = [q for q in nxt if q not in seen]
            if unv:
                # never close a loop while an unvisited neighbour remains
                q = unv[0]
                path.append(q); seen.add(q); prev, cur = cur, q
                continue
            if s0 in nxt and len(path) > 3:
                path.append(s0)
            break
        if len(path) >= 2:
            paths.append(np.array(path, int))
    return paths


def _rdp_indices(pts, eps):
    """Indices of Ramer-Douglas-Peucker polyline simplification (max line dev <= eps px)."""
    pts = np.asarray(pts, float)
    n = len(pts)
    if n <= 2:
        return [0, n - 1] if n else []
    keep = [False] * n
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        if b <= a + 1:
            continue
        p0 = pts[a]; p1 = pts[b]
        v = p1 - p0
        nv = float(np.linalg.norm(v))
        if nv < 1e-9:
            d = np.linalg.norm(pts[a + 1:b] - p0, axis=1)
        else:
            w = pts[a + 1:b] - p0
            d = np.abs(w[:, 0] * v[1] - w[:, 1] * v[0]) / nv
        if len(d) == 0:
            continue
        k = int(np.argmax(d))
        if d[k] > eps:
            mid = a + 1 + k
            keep[mid] = True
            stack.append((a, mid)); stack.append((mid, b))
    return [i for i, v in enumerate(keep) if v]


def _split_path_at_turns(path, k=4, turn_thr=45.0, local_thr=50.0, eps_px=1.5):
    """Split an ordered path into locally straight pieces using RDP deviation.

    The previous per-pixel turning-angle heuristic (even with signed
    accumulation) both over-split rasterised straight lines (e.g. slope 0.1
    became dozens of 5-px pieces) and double-counted curvature in overlapping
    windows.  RDP bounds the maximum perpendicular deviation of every piece
    from its 3D/2D straight chord (1.5 px here), so a raster staircase stays a
    single piece while circles/arcs are split into near-straight chords.
    """
    path = np.asarray(path, int)
    n = len(path)
    if n < 3:
        return [path]
    closed = np.linalg.norm(path[0] - path[-1]) <= 1.5
    if closed and n > 4:
        P = path[:-1]
        # split the loop at the point farthest from the start, then RDP both arcs
        d0 = np.linalg.norm(P - P[0], axis=1)
        far = int(np.argmax(d0))
        if far <= 0:
            far = len(P) // 2
        arcs = [np.vstack([P[:far + 1], P[0:1]]), P[far:]]
    else:
        arcs = [path]
    groups = []
    for arc in arcs:
        idx = _rdp_indices(arc, eps_px)
        for a, b in zip(idx[:-1], idx[1:]):
            seg = arc[a:b + 1]
            if len(seg) >= 2:
                groups.append(seg)
    return groups if groups else [path]


def _closest_segments(e1, e2, margin=0.08):
    p1, u1, L1 = e1['p0'], e1['u'], e1['length']
    p2, u2, L2 = e2['p0'], e2['u'], e2['length']
    w0 = p1 - p2
    b = float(u1 @ u2); den = 1.0 - b * b
    if den < 1e-6:
        return None
    d = float(u1 @ w0); e = float(u2 @ w0)
    t1 = (b * e - d) / den
    t2 = e + b * t1
    if not (-margin <= t1 <= L1 + margin and -margin <= t2 <= L2 + margin):
        return None
    q1 = p1 + t1 * u1; q2 = p2 + t2 * u2
    return 0.5 * (q1 + q2), float(np.linalg.norm(q1 - q2))


def corners_from_edges_and_junctions(edges, sk, D, K, tau=0.12, max_corners=120):
    """Corners = skeleton junctions + supported finite edge intersections."""
    raw = []
    if len(edges) >= 2:
        for e1, e2 in combinations(edges, 2):
            ang = float(np.degrees(np.arccos(np.clip(abs(e1['u'] @ e2['u']), -1, 1))))
            if ang < 18.0:
                continue
            cl = _closest_segments(e1, e2)
            if cl is None or cl[1] > tau:
                continue
            # B-B corners are real silhouette corners (e.g. tabletop polygon).
            # Require the 3D intersection depth to be consistent with the local
            # depth range of both edge endpoint spans (rejects unrelated layers).
            if e1['type'] == 'B' and e2['type'] == 'B':
                x = cl[0]
                ok_depth = True
                for e in (e1, e2):
                    z0, z1 = float(e['p0'][2]), float(e['p1'][2])
                    zlo, zhi = min(z0, z1), max(z0, z1)
                    slack = max(0.10, 0.15 * max(zlo, 0.1))
                    if not (zlo - slack <= float(x[2]) <= zhi + slack):
                        ok_depth = False; break
                if not ok_depth:
                    continue
            raw.append(dict(x=cl[0], edges_obj=[e1, e2], source='intersection'))
    # skeleton junctions: true crossing number >= 3 clusters
    cn_map = crossing_number(sk)
    jm = sk & (cn_map >= 3)
    jlab, jn = ndi.label(ndi.binary_dilation(jm, np.ones((3, 3))),
                         structure=np.ones((3, 3)))
    X = _bp(D, K)
    for ci in range(1, jn + 1):
        ys, xs = np.nonzero((jlab == ci) & sk)
        if len(ys) == 0:
            continue
        P3 = X[ys, xs]
        ok = np.isfinite(P3).all(1) & (P3[:, 2] > 0.05)
        if ok.sum() == 0:
            continue
        x = np.median(P3[ok], axis=0)
        # attach incident nearby edges
        near = []
        for e in edges:
            w = x - e['p0']
            t_raw = float(w @ e['u'])
            if t_raw < -0.08 or t_raw > e['length'] + 0.08:
                continue  # must lie on/near the finite segment, no 16cm halo
            d = float(np.linalg.norm(e['p0'] + t_raw * e['u'] - x))
            if d < 0.10:
                near.append(e)
        if len(near) >= 2:
            raw.append(dict(x=x, edges_obj=near, source='junction'))
    if not raw:
        return []
    raw.sort(key=lambda c: (-len(c['edges_obj']),
                            -sum(e['length'] for e in c['edges_obj'])))
    merged = []
    for c in raw:
        hit = None
        for m in merged:
            if np.linalg.norm(c['x'] - m['x']) < 0.10:
                hit = m; break
        if hit is None:
            merged.append(c)
        else:
            ids = {e['id'] for e in hit['edges_obj']}
            for e in c['edges_obj']:
                if e['id'] not in ids:
                    hit['edges_obj'].append(e); ids.add(e['id'])
            hit['x'] = 0.5 * (hit['x'] + c['x'])
    out = []
    for c in merged:
        es = sorted(c['edges_obj'], key=lambda e: -e['length'])
        uniq = []
        for e in es:
            dup = False
            for q in uniq:
                if abs(e['u'] @ q['u']) > np.cos(np.radians(10.0)):
                    w = q['p0'] - e['p0']
                    dd = np.linalg.norm(w - (w @ e['u']) * e['u'])
                    if dd < 0.06:
                        dup = True; break
            if not dup:
                uniq.append(e)
        uniq = uniq[:6]
        types = sorted(e['type'] for e in uniq)
        angs = sorted(float(np.degrees(np.arccos(np.clip(
            abs(a['u'] @ b['u']), -1, 1)))) for a, b in combinations(uniq, 2))
        diheds = sorted(e['dihedral'] for e in uniq if e['type'] == 'C')
        out.append(dict(x=c['x'], types=types, angles=angs, dihedrals=diheds,
                        degree=len(uniq), sup=float(sum(e['length'] for e in uniq)),
                        dirs=[e['u'].tolist() for e in uniq],
                        edge_ids=[e['id'] for e in uniq],
                        source=c['source']))
    out.sort(key=lambda c: (-c['degree'], -c['sup']))
    return out[:max_corners]


def extract_edges_v2(D, K, L=None, plane_normals=None, rgb=None, is_source=False,
                     max_edges=180, raw_valid=None, raw_depth=None,
                     view_ns='unspecified', compute_corners=True):
    """Full repaired depth-first edge extraction.  Returns edges, corners, info.

    Depth map is primary: depth-derived plane labels give continuous structural
    boundaries (cleaned, 1px skeleton).  Normals assist: dihedral/angle scores
    type and validate creases; robust local side-depth difference splits
    occlusion B vs crease C (no cross-edge inpaint; holes=unknown).
    """
    D0 = np.asarray(D, np.float32)
    valid0 = np.isfinite(D0) & (D0 > 0)
    # raw provenance: a pixel needs raw_valid AND its dense value not rewritten
    # by upstream completion beyond 15cm.
    if raw_valid is not None:
        raw_ok = np.asarray(raw_valid, bool) & valid0
        if raw_depth is not None:
            rd = np.asarray(raw_depth, np.float32)
            raw_ok = raw_ok & (np.abs(D0 - rd) <= 0.15)
    else:
        raw_ok = None
    Dc, valid, unknown, filled = repair_depth_no_cross_edge(D0, valid0)
    if raw_ok is None:
        # default (e.g. DA3 source grid): originally valid depth pixels are
        # observed; locally filled holes are NOT raw evidence.
        raw_ok = valid0 & ~filled
    N, plan, support, X = moment_normals_valid(Dc, valid, K, 25)
    # normal-turn score map (assist/conf; not independent dense spatial support)
    n_mask_raw, n_score = normal_crease_map(Dc, valid, N, plan, step=6,
                                            ang_thr=22.0, max_dz=0.04,
                                            planarity_max=0.02)
    # primary spatial support: cleaned depth-plane-label boundaries
    if L is None:
        L = np.full(D0.shape, -1, np.int32)
    Lc = clean_label_map(L, min_comp=200, fill_radius=4)
    l_mask, l_score = label_boundary_fast(Lc, plane_normals, min_angle=0.0)
    l_mask_raw = l_mask & valid
    l_mask, occ_map, jump_map, vis_map, rough_map, fg_map = filter_and_classify_boundary(
        l_mask_raw, Dc, valid, r=4, rough_thr=0.08)
    # Occlusion boundaries mark BOTH sides of a depth jump.  Mixing foreground
    # (2m) and background (4m) points in one 3D line fit destroys valid B edges
    # (Codex minimal counterexample: parallel planes produced 0 edges).  Keep
    # the nearer side of an occlusion boundary, where the visible occluder
    # surface actually is; crease pixels keep both sides.
    near_side = Dc <= (ndi.minimum_filter(Dc, size=3)
                       + np.maximum(0.05, 0.02 * np.maximum(Dc, 1e-3)))
    # Keep both sides for skeleton connectivity; the near-side selection is
    # applied only to B-branch 3D line fitting below (mixing 2m/4m points was
    # the real bug, not keeping the skeleton itself).
    # close 1-2px breaks along the boundary only (do not invent new spatial edges)
    l_mask = cv2.morphologyEx(l_mask.astype(np.uint8), cv2.MORPH_CLOSE,
                              np.ones((3, 3), np.uint8)).astype(bool)
    l_mask &= ndi.binary_dilation(l_mask_raw, iterations=1)
    l_occ = l_mask & occ_map
    l_crease = l_mask & ~occ_map
    # skeletonize cleaned boundary mask (continuous), separate B/C via occ_map
    l_sk = _clean_sk(skeletonize(_prune_mask(l_mask, 25)), 20, 12)
    # skeleton pixels typed by nearest classified boundary pixel majority
    # normal dihedral score at skeleton (plane-normal / side normal confidence)
    n_score_sk = n_score
    d_sk = l_sk & occ_map  # B pixels on skeleton (for display/metrics)
    # optional normal-only ridge far from label skeleton and only if long/strong
    n_ridge = nms_ridge(np.where(n_mask_raw & ~l_mask, n_score, 0.0), thr=32.0)
    n_ridge = visible_gate(n_ridge, Dc, r=3) & valid
    base_neigh = ndi.binary_dilation(l_sk, iterations=6)
    n_sk_all = _clean_sk(skeletonize(_prune_mask(n_ridge, 45)), 45, 15)
    n_sk = n_sk_all & ~base_neigh
    combined = l_sk
    sk = _clean_sk(combined, min_comp=15, max_spur=10)
    sk, bridge_mask = bridge_skeleton_gaps(sk, Dc, valid)
    info = dict(D=D0, Dc=Dc, valid=valid, valid0=valid0, unknown=unknown,
                filled=filled, N=N, plan=plan, support=support,
                d_mask=occ_map, d_score=jump_map, d_sk=d_sk,
                l_mask=l_mask, l_mask_raw=l_mask_raw, l_score=l_score, l_crease=l_crease, l_occ=l_occ,
                rough_map=rough_map, fg_map=fg_map,
                l_sk=l_sk, n_mask=n_mask_raw, n_ridge=n_ridge, n_score=n_score,
                n_sk_all=n_sk_all, n_sk=n_sk, L_clean=Lc,
                combined=combined, skeleton=sk, bridge_mask=bridge_mask,
                vis_map=vis_map)
    # split skeleton at true junctions into branches for finite line fits
    cn_map = crossing_number(sk)
    branch = sk & (cn_map < 3)
    branch = _prune_mask(branch, 12)
    lab, ncomp = ndi.label(branch, structure=np.ones((3, 3)))
    edges = []
    eid = 0
    fg_dil = fg_map
    for ci in range(1, ncomp + 1):
        cy, cx = np.nonzero(lab == ci)
        if len(cy) < 12:
            continue
        comp_mask = lab == ci
        paths = _ordered_paths(comp_mask)
        if sum(len(p) for p in paths) < 0.5 * len(cy):
            groups = [np.stack([cy, cx], 1)]
        else:
            groups = []
            for path in paths:
                for g in _split_path_at_turns(path):
                    if len(g) >= 4:
                        groups.append(g)
            if not groups:
                # never fall back to the whole unordered loop (that re-creates
                # chords through circles); a loop whose arcs are all tiny is
                # simply not emitted as long lines.
                continue
        for g in groups:
            ys, xs = g[:, 0], g[:, 1]
            P3 = X[ys, xs]
            ok = np.isfinite(P3).all(1) & (P3[:, 2] > 0.05)
            ys, xs, P3 = ys[ok], xs[ok], P3[ok]
            if len(P3) < 6:
                continue
            ev_d = float(l_occ[ys, xs].mean())
            ev_l = float(l_crease[ys, xs].mean())
            dihedral_med = float(np.median(l_score[ys, xs]))
            ev_n = float(n_score[ys, xs].mean())
            ev_bridge = float(bridge_mask[ys, xs].mean())
            jump_val = float(np.median(jump_map[ys, xs]))
            vis_val = float(np.mean(vis_map[ys, xs]))
            # For occlusion (B) groups, use only foreground support.  NEVER
            # fall back to background points: that produced far-side edges when
            # the foreground/background order was swapped.
            if ev_d >= 0.5:
                # Skeleton may sit on the background side; snapping only via
                # fg_map at those exact pixels is not enough.  Select the
                # foreground boundary pixels nearest this branch (<=2.5 px)
                # and fit THOSE 3D points, so a swapped foreground/background
                # order can never export a background edge.
                fy, fx = np.nonzero(fg_map)
                if len(fy) < 4:
                    continue
                tree = cKDTree(np.stack([ys, xs], 1))
                dd, _ = tree.query(np.stack([fy, fx], 1), k=1)
                sel = dd <= 2.5
                if sel.sum() < 4:
                    continue
                ys_fit, xs_fit = fy[sel], fx[sel]
            else:
                ys_fit, xs_fit = ys, xs
            P_fit = X[ys_fit, xs_fit]
            okf = np.isfinite(P_fit).all(1) & (P_fit[:, 2] > 0.05)
            if okf.sum() < 6:
                continue
            ys_fit, xs_fit = ys_fit[okf], xs_fit[okf]
            segs_fit = _ransac_segments(P_fit[okf], min_inl=6, tol=0.05,
                                        min_len=0.05, max_seg=4, seed=ci)
            for sg in segs_fit:
                ii = np.asarray(sg['inl'], int)
                iy, ix = ys_fit[ii], xs_fit[ii]
                if ev_d >= 0.5:
                    typ = 'B'
                elif (dihedral_med >= 8.0) or (ev_n >= 10.0):
                    typ = 'C'
                else:
                    typ = 'P'  # planar label boundary without crease evidence
                dihed = dihedral_med if typ == 'C' else 0.0
                raw_frac = float(raw_ok[iy, ix].mean())
                fill_frac = float(filled[iy, ix].mean())
                seg_bridge = float(bridge_mask[iy, ix].mean())
                sigma = float(0.015 + sg['rms'] + (0.03 * seg_bridge))
                if seg_bridge >= 0.5:
                    prov = 'completed_bridge'
                elif raw_frac >= 0.5:
                    prov = 'observed_raw'
                elif fill_frac >= 0.5:
                    prov = 'completed_local_fill'
                else:
                    prov = 'completed_upstream'
                px_ids = (iy.astype(np.int64) * Dc.shape[1] + ix.astype(np.int64))
                raw_mask_sel = raw_ok[iy, ix]
                edges.append(dict(
                    id=eid, type=typ, p0=sg['p0'], p1=sg['p1'], u=sg['u'],
                    length=sg['length'], faces=(-1,), dihedral=dihed,
                    support=sg['support'], subtype={'B': 'occlusion_boundary',
                                                    'C': 'depth_continuous_crease',
                                                    'P': 'planar_boundary'}[typ],
                    ev_depth=ev_d, ev_label=ev_l, ev_normal=ev_n,
                    bridge_frac=seg_bridge, rms=sg['rms'], sigma=sigma,
                    visibility=vis_val, depth_jump=jump_val,
                    provenance=prov,
                    raw_support_frac=raw_frac,
                    local_fill_frac=fill_frac,
                    fit_px_ids=tuple(int(v) for v in px_ids),
                    raw_px_ids=tuple(int(v) for v in px_ids[raw_mask_sel]),
                    ancestry_px=int(len(px_ids)),
                    ancestry_ns=view_ns,
                    channels=typ))
                eid += 1
    edges.sort(key=lambda e: -e['length'])
    kept = []
    for e in edges:
        dup = False
        for q in kept:
            if e['type'] == q['type'] and abs(e['u'] @ q['u']) > np.cos(np.radians(10.0)):
                w = q['p0'] - e['p0']
                dist = np.linalg.norm(w - (w @ e['u']) * e['u'])
                tq = sorted([(q['p0'] - e['p0']) @ e['u'], (q['p1'] - e['p0']) @ e['u']])
                # Only suppress genuinely overlapping duplicates; touching
                # collinear pieces (gap=0, overlap~0) are distinct segments,
                # and genuinely parallel edges a few cm apart are preserved.
                overlap = min(e['length'], tq[1]) - max(0.0, tq[0])
                if dist < 0.05 and overlap > 0.8 * min(e['length'], q['length']):
                    dup = True; break
        if not dup:
            kept.append(e)
        if len(kept) >= max_edges:
            break
    kept.sort(key=lambda e: -e['length'])
    for i, e in enumerate(kept):
        e['id'] = i
    corners = (corners_from_edges_and_junctions(kept, sk, Dc, K)
               if compute_corners else [])
    return kept, corners, info


def diagnostics_v2(D, K, L=None, plane_normals=None):
    """Lightweight edge-map stats for before/after comparison."""
    import time
    t0 = time.time()
    edges, corners, info = extract_edges_v2(D, K, L=L, plane_normals=plane_normals)
    dt = time.time() - t0
    sk = info['skeleton']
    lab, ncomp = ndi.label(sk, structure=np.ones((3, 3)))
    sizes = ndi.sum(sk, lab, range(1, ncomp + 1)) if ncomp else np.array([])
    cn_map = crossing_number(sk)
    return dict(time_s=dt, skeleton_px=int(sk.sum()), n_components=int(ncomp),
                mean_comp_px=float(sizes.mean()) if len(sizes) else 0.0,
                max_comp_px=float(sizes.max()) if len(sizes) else 0.0,
                endpoints=int((sk & (cn_map == 1)).sum()),
                junctions=int((sk & (cn_map >= 3)).sum()),
                n_edges=len(edges), n_corners=len(corners),
                n_B=sum(1 for e in edges if e['type'] == 'B'),
                n_C=sum(1 for e in edges if e['type'] == 'C'),
                mean_edge_len=float(np.mean([e['length'] for e in edges])) if edges else 0.0,
                bridge_px=int(info['bridge_mask'].sum()),
                filled_px=int(info['filled'].sum()),
                unknown_px=int(info['unknown'].sum()))
