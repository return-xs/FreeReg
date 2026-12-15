"""Depth-map-first structural edge extraction (depth + normal maps).

Design (user 2026-12-15): on both sides the depth map is the primary signal.
  - depth image grid (not sparse PCA point-cloud planes) is the backbone;
  - 25px moment plane fiting gives normals (assist only);
  - primary edges:
      B (depth discontinuity / occlusion): depth jump across valid pixels
      C (depth-continuous crease): normal turn + plane-label boundary with
        small depth jump (normals/labels assist where depth alone is continuous)
  - finite 3D segments fitted on 3D lifted edge pixels; small fragments pruned;
  - generic corners = finite supported intersections of these depth-first edges.

All functions are training-free and do not use GT.
"""
import cv2
import numpy as np
from itertools import combinations
from scipy import ndimage as ndi
from scipy.ndimage import median_filter
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from experiments.freereg_multiedge.creases import _normals_moments, coarse_candidates
from experiments.freereg_multiedge.common import backproject as _bp
from experiments.freereg_multiedge.structedge import label_boundary_edges
from experiments.freereg_multiedge.e64_clean import visible_gate, prune_spurs


def clean_depth(D, inpaint_radius=3, med_size=5):
    """Fill small holes and median-smooth while keeping the depth grid primary."""
    D = np.asarray(D, np.float32).copy()
    valid = np.isfinite(D) & (D > 0)
    D[~valid] = 0
    if (~valid).any():
        Df = cv2.inpaint(D, (~valid).astype(np.uint8), inpaint_radius, cv2.INPAINT_NS)
    else:
        Df = D.copy()
    if med_size and med_size >= 3:
        Df = median_filter(Df, size=med_size)
    Df[Df < 0.05] = 0
    return Df.astype(np.float32), valid


def moment_normals(D, K, win=25):
    v = (D > 0).astype(np.float32)
    X = _bp(D, K).astype(np.float32)
    N, ev, cnt = _normals_moments(X * v[..., None], v, win)
    plan = np.sqrt(np.maximum(ev[..., 0], 0))
    return N.astype(np.float32), plan.astype(np.float32), X


def depth_discontinuity(D, rel_thr=0.06, abs_thr=0.06, steps=(1, 2, 4)):
    """Primary channel: depth-jump boundary map + relative jump score."""
    H, W = D.shape
    score = np.zeros((H, W), np.float32)
    mask = np.zeros((H, W), bool)
    for step in steps:
        for dy, dx in ((0, step), (step, 0)):
            a = D[:H - dy, :W - dx]
            b = D[dy:, dx:]
            ok = (a > 0) & (b > 0)
            j = np.abs(a - b)
            rel = j / np.maximum(np.minimum(a, b), 0.3)
            hit = ok & (j > np.maximum(abs_thr, rel_thr * np.minimum(a, b)))
            sc = np.where(ok, rel, 0)
            sub_s = np.zeros_like(score); sub_m = np.zeros_like(mask)
            sub_s[:H - dy, :W - dx] = sc
            sub_m[:H - dy, :W - dx] = hit
            score = np.maximum(score, sub_s)
            mask |= sub_m
    return mask, score


def normal_crease(D, K, win=25, step=8, ang_thr=20.0, max_dz=0.05,
                  planarity_max=0.03):
    """Auxiliary channel: depth-continuous normal-turn edges."""
    N, plan, _ = moment_normals(D, K, win)
    H, W = D.shape
    score = np.zeros((H, W), np.float32)
    mask = np.zeros((H, W), bool)
    flat = plan < planarity_max
    for dy, dx in ((0, step), (step, 0), (step, step), (step, -step)):
        y0, y1 = max(0, -dy), min(H, H - dy)
        x0, x1 = max(0, -dx), min(W, W - dx)
        a = N[y0:y1, x0:x1]; b = N[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
        Da = D[y0:y1, x0:x1]; Db = D[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
        ok = ((Da > 0) & (Db > 0) & (Da < 50) & (Db < 50) &
              (np.abs(Da - Db) < max_dz) &
              flat[y0:y1, x0:x1] & flat[y0 + dy:y1 + dy, x0 + dx:x1 + dx])
        ang = np.degrees(np.arccos(np.clip(np.abs(np.sum(a * b, -1)), -1, 1)))
        sub = np.zeros((H, W), np.float32)
        sub[y0:y1, x0:x1] = np.where(ok, ang, 0)
        mask[y0:y1, x0:x1] |= ok & (ang > ang_thr)
        score = np.maximum(score, sub)
    return mask, score, N, plan


def label_boundary_maps(L, plane_normals, depth_mask, min_angle=20.0):
    """Label-boundary channel from depth-derived plane labels, split by depth jump."""
    H, W = L.shape
    crease = np.zeros((H, W), bool)
    occ = np.zeros((H, W), bool)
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
            keep = ang >= min_angle
        else:
            keep = np.ones(len(ys), bool)
        ys, xs = ys[keep], xs[keep]
        is_occ = depth_mask[ys, xs] | depth_mask[ys + dy, xs + dx]
        crease[ys[~is_occ], xs[~is_occ]] = True
        occ[ys[is_occ], xs[is_occ]] = True
    return crease, occ


def _prune_mask(mask, min_comp=35):
    lab, n = ndi.label(mask, structure=np.ones((3, 3)))
    if n == 0:
        return mask
    sizes = ndi.sum(mask, lab, range(1, n + 1))
    keep = np.nonzero(sizes >= min_comp)[0] + 1
    return np.isin(lab, keep)


def _line_from_points(P):
    c = P.mean(0)
    _, _, vt = np.linalg.svd(P - c, full_matrices=False)
    u = vt[0] / (np.linalg.norm(vt[0]) + 1e-12)
    t = (P - c) @ u
    return c, u, t


def _ransac_segments(P, min_inl=25, tol=0.045, min_len=0.25, max_seg=3, seed=0):
    rng = np.random.RandomState(seed)
    P = np.asarray(P, float)
    alive = np.ones(len(P), bool)
    segs = []
    for _ in range(max_seg):
        ia = np.where(alive)[0]
        if len(ia) < min_inl:
            break
        Q = P[ia]
        best = None
        for _it in range(180):
            a, b = rng.choice(len(Q), 2, replace=False)
            u = Q[b] - Q[a]
            lu = np.linalg.norm(u)
            if lu < 1e-6:
                continue
            u /= lu
            rel = Q - Q[a]
            perp = np.linalg.norm(rel - np.outer(rel @ u, u), axis=1)
            inl = perp < tol
            cnt = int(inl.sum())
            if best is None or cnt > best[0]:
                best = (cnt, inl)
        if best is None or best[0] < min_inl:
            break
        inl = best[1]
        c, u, _ = _line_from_points(Q[inl])
        perp = np.linalg.norm((Q - c) - np.outer((Q - c) @ u, u), axis=1)
        inl = perp < tol
        if inl.sum() < min_inl:
            alive[ia[inl]] = False
            continue
        c, u, _ = _line_from_points(Q[inl])
        t = (Q - c) @ u
        t0, t1 = float(t[inl].min()), float(t[inl].max())
        span = t1 - t0
        if span >= min_len:
            segs.append(dict(p0=c + t0 * u, p1=c + t1 * u, u=u, length=span,
                             support=int(inl.sum()),
                             rms=float(np.median(perp[inl]))))
        alive[ia[inl]] = False
    return segs


def _clean_sk(mask, min_comp=20, max_spur=12):
    lab, n = ndi.label(mask, structure=np.ones((3, 3)))
    if n:
        sizes = ndi.sum(mask, lab, range(1, n + 1))
        mask = mask & np.isin(lab, np.nonzero(sizes >= min_comp)[0] + 1)
    mask = prune_spurs(mask, max_spur)
    return mask


def extract_depth_edges(D, K, rgb=None, L=None, plane_normals=None,
                        is_source=False, max_edges=160):
    """Depth-first structural edges on both sides (depth grid primary).

    Channels:
      1) depth discontinuity (primary)            -> type B
      2) depth-derived plane-label boundary
           split by depth jump: crease vs occ     -> C / B
      3) 25px side-plane normal angle (assist)    -> C (needs depth continuity)
    Combined 1-px skeleton is split into branches and fitted with finite 3D
    segments; every segment keeps its channel evidence.
    """
    Df, valid_orig = clean_depth(D)
    # 1) primary: depth jump
    d_mask, d_score = depth_discontinuity(Df)
    d_sk = _clean_sk(visible_gate(skeletonize(_prune_mask(d_mask, 30)), Df, r=3))
    # 2) label boundary from depth-derived plane labels
    if L is None:
        L = np.full(D.shape, -1, np.int32)
    if plane_normals is not None and len(plane_normals):
        planes = [{'n': plane_normals[i]} for i in range(len(plane_normals))]
        l_mask, l_score = label_boundary_edges(L, planes, min_angle=8.0)
    else:
        l_mask = np.zeros(D.shape, bool)
        l_score = np.zeros(D.shape, np.float32)
    l_mask = visible_gate(l_mask, Df, r=3)
    l_crease = l_mask & ~d_mask
    l_occ = l_mask & d_mask
    l_sk = _clean_sk(skeletonize(_prune_mask(l_mask, 20)))
    # 3) aux: 25px side-plane normal turn (depth-continuous, away from
    #    depth/label edges); mainly fills creases without a label boundary
    cand, n_score, bdir, flat = coarse_candidates(
        Df, K, win=25, step=10, ang_deg=25.0, max_dz=0.06,
        planarity_max=0.012)
    n_mask = visible_gate(cand & ~d_mask, Df, r=3)
    n_sk = _clean_sk(skeletonize(_prune_mask(n_mask, 30)), 30, 12)
    base_neigh = ndi.binary_dilation(d_sk | l_sk, iterations=4)
    n_extra = n_sk & ~base_neigh
    # combined structural edge mask (1-px): depth-primary + label + normal-fill
    combined = (d_sk | l_sk)
    sk = _clean_sk(combined, min_comp=15, max_spur=10)
    n_sk = n_extra
    info = dict(Df=Df, valid=valid_orig, d_mask=d_mask, d_score=d_score,
                d_sk=d_sk, l_mask=l_mask, l_score=l_score, l_crease=l_crease,
                l_occ=l_occ, l_sk=l_sk, n_mask=n_mask, n_score=n_score,
                n_sk=n_sk, combined=combined, skeleton=sk)
    X = _bp(Df, K)
    # split skeleton at junctions into branch curves
    deg = ndi.convolve(sk.astype(np.int32), np.ones((3, 3), np.int32),
                       mode='constant') - sk.astype(np.int32)
    branch = sk & (deg <= 2)
    branch = _prune_mask(branch, min_comp=12)
    lab, ncomp = ndi.label(branch, structure=np.ones((3, 3)))
    edges = []
    eid = 0
    for ci in range(1, ncomp + 1):
        ys, xs = np.nonzero(lab == ci)
        if len(ys) < 12:
            continue
        P3 = X[ys, xs]
        ok = np.isfinite(P3).all(1) & (P3[:, 2] > 0.05)
        ys, xs, P3 = ys[ok], xs[ok], P3[ok]
        if len(P3) < 12:
            continue
        segs = _ransac_segments(P3, min_inl=12, tol=0.055, min_len=0.12,
                                max_seg=3, seed=ci)
        if not segs:
            continue
        ev_d = float(d_sk[ys, xs].mean())
        ev_l = float(l_sk[ys, xs].mean())
        ev_n = float(n_sk[ys, xs].mean())
        ang_val = float(np.median(n_score[ys, xs])) if len(ys) else 0.0
        for sg in segs:
            typ = 'B' if ev_d >= max(ev_l, ev_n) else 'C'
            dihed = ang_val if typ == 'C' else 0.0
            edges.append(dict(id=eid, type=typ, p0=sg['p0'], p1=sg['p1'],
                              u=sg['u'], length=sg['length'], faces=(-1,),
                              dihedral=float(dihed), support=sg['support'],
                              subtype=('depth_discontinuity' if typ == 'B'
                                       else 'depth_continuous_crease'),
                              ev_depth=ev_d, ev_label=ev_l, ev_normal=ev_n,
                              rms=sg['rms']))
            eid += 1
    edges.sort(key=lambda e: -e['length'])
    kept = []
    for e in edges:
        dup = False
        for q in kept:
            if abs(e['u'] @ q['u']) > np.cos(np.radians(10.0)):
                w = q['p0'] - e['p0']
                dist = np.linalg.norm(w - (w @ e['u']) * e['u'])
                tq = sorted([(q['p0'] - e['p0']) @ e['u'],
                             (q['p1'] - e['p0']) @ e['u']])
                gap = max(tq[0] - e['length'], -tq[1], 0.0)
                if dist < 0.10 and gap < 0.25:
                    dup = True; break
        if not dup:
            kept.append(e)
        if len(kept) >= max_edges:
            break
    kept.sort(key=lambda e: -e['length'])
    for i, e in enumerate(kept):
        e['id'] = i
    return kept, info


def _closest_segments(e1, e2, margin=0.05):
    p1, u1, L1 = e1['p0'], e1['u'], e1['length']
    p2, u2, L2 = e2['p0'], e2['u'], e2['length']
    w0 = p1 - p2
    b = float(u1 @ u2)
    den = 1.0 - b * b
    if den < 1e-6:
        return None
    d = float(u1 @ w0); e = float(u2 @ w0)
    t1 = (b * e - d) / den
    t2 = e + b * t1
    if not (-margin <= t1 <= L1 + margin and -margin <= t2 <= L2 + margin):
        return None
    q1 = p1 + t1 * u1; q2 = p2 + t2 * u2
    return 0.5 * (q1 + q2), float(np.linalg.norm(q1 - q2))


def generic_edge_corners(edges, X_support, tau=0.11, support_rad=0.14,
                         max_corners=120):
    """Corners = supported finite intersections of depth-first structural edges."""
    if not edges or len(X_support) == 0:
        return []
    tree = cKDTree(X_support)
    raw = []
    for e1, e2 in combinations(edges, 2):
        ang = float(np.degrees(np.arccos(np.clip(abs(e1['u'] @ e2['u']), -1, 1))))
        if ang < 18.0:
            continue
        cl = _closest_segments(e1, e2)
        if cl is None or cl[1] > tau:
            continue
        x, dist = cl
        if x[2] < 0.15 or np.linalg.norm(x) > 30:
            continue
        if tree.query(x)[0] > support_rad:
            continue
        # reject two depth-discontinuity edges at pure occlusion T (need C)
        if e1['type'] == 'B' and e2['type'] == 'B':
            continue
        raw.append(dict(x=x, edges_obj=[e1, e2], dist=dist))
    raw.sort(key=lambda c: (-len(c['edges_obj']),
                            -sum(e['length'] for e in c['edges_obj'])))
    merged = []
    for c in raw:
        hit = None
        for m in merged:
            if np.linalg.norm(c['x'] - m['x']) < 0.08:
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
                        edge_ids=[e['id'] for e in uniq]))
    out.sort(key=lambda c: (-c['degree'], -c['sup']))
    return out[:max_corners]


def edge_corners_depth(edges, Df, K, margin=0.5, max_gap=0.22,
                       max_corners=120):
    """Corners = finite intersections of depth-first edges in the depth-map grid.

    The depth map is the primary space: project finite 3D edges to (u,v),
    intersect finite 2D segments (small extension allowed for skeleton
    junctions), verify 3D gap and depth validity, lift/keep the 3D point.
    """
    if len(edges) < 2:
        return []
    H, W = Df.shape
    raw = []
    for e1, e2 in combinations(edges, 2):
        if e1['type'] == 'B' and e2['type'] == 'B':
            continue
        u1 = np.array([K[0, 0] * e1['p0'][0] / max(e1['p0'][2], 1e-6) + K[0, 2],
                       K[1, 1] * e1['p0'][1] / max(e1['p0'][2], 1e-6) + K[1, 2]])
        v1 = np.array([K[0, 0] * e1['p1'][0] / max(e1['p1'][2], 1e-6) + K[0, 2],
                       K[1, 1] * e1['p1'][1] / max(e1['p1'][2], 1e-6) + K[1, 2]])
        u2 = np.array([K[0, 0] * e2['p0'][0] / max(e2['p0'][2], 1e-6) + K[0, 2],
                       K[1, 1] * e2['p0'][1] / max(e2['p0'][2], 1e-6) + K[1, 2]])
        v2 = np.array([K[0, 0] * e2['p1'][0] / max(e2['p1'][2], 1e-6) + K[0, 2],
                       K[1, 1] * e2['p1'][1] / max(e2['p1'][2], 1e-6) + K[1, 2]])
        d1 = v1 - u1; d2 = v2 - u2
        den = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(den) < 1e-6:
            continue
        ang2 = float(np.degrees(np.arccos(np.clip(
            abs(d1 @ d2) / (np.linalg.norm(d1) * np.linalg.norm(d2) + 1e-9), -1, 1))))
        if ang2 < 18.0:
            continue
        t = ((u2[0] - u1[0]) * d2[1] - (u2[1] - u1[1]) * d2[0]) / den
        s = ((u2[0] - u1[0]) * d1[1] - (u2[1] - u1[1]) * d1[0]) / den
        if not (-margin <= t <= 1 + margin and -margin <= s <= 1 + margin):
            continue
        uv = u1 + t * d1
        ui, vi = int(round(uv[0])), int(round(uv[1]))
        if not (2 <= ui < W - 2 and 2 <= vi < H - 2):
            continue
        patch = Df[vi - 2:vi + 3, ui - 2:ui + 3]
        pv = patch[patch > 0]
        if len(pv) == 0:
            continue
        z = float(np.median(pv))
        q1 = np.asarray(e1['p0']) + t * (np.asarray(e1['p1']) - np.asarray(e1['p0']))
        q2 = np.asarray(e2['p0']) + s * (np.asarray(e2['p1']) - np.asarray(e2['p0']))
        if np.linalg.norm(q1 - q2) > max_gap:
            continue
        x = 0.5 * (q1 + q2)
        if abs(x[2] - z) > max_gap:
            continue
        raw.append(dict(x=x, edges_obj=[e1, e2]))
    raw.sort(key=lambda c: (-len(c['edges_obj']),
                            -sum(e['length'] for e in c['edges_obj'])))
    merged = []
    for c in raw:
        hit = None
        for m in merged:
            if np.linalg.norm(c['x'] - m['x']) < 0.08:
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
                        edge_ids=[e['id'] for e in uniq]))
    out.sort(key=lambda c: (-c['degree'], -c['sup']))
    return out[:max_corners]
