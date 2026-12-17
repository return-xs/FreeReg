"""E0c: structural edge network -> edge-intersection corners -> 2x2 ablation.

Arms:
  old-1st / old-2nd : E0b primitive (triple corner + crease endpoint)
  new-1st / new-2nd : explicit C/B/I edge network, corners = supported edge intersections

No GT is read here.  Poses/correspondences/times are written to a sealed JSON;
the separate eval script reads GT only for scoring.
"""
import argparse
import json
import pickle
import sys
import time
from itertools import combinations, permutations
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_creasepnp import common as C  # noqa: E402
from experiments.freereg_structcorr.e0_plane_pose import (  # noqa: E402
    fit_planes, merge_planes, match_planes, solve_t, kabsch, estimate_up,
    backproject, run_pair as plane_run, CACHE, DA3, EDGE,
    hypothesis_R, refine)
from experiments.freereg_structcorr.e0b_keypoints import (  # noqa: E402
    extract_keypoints, kp_pairs, ransac_kp)

OUT = ROOT / 'output/freereg_edgecorner'
OUT.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------- helpers
def kabsch_points(A, B):
    """R aligning centered point sets A->B (rows are points)."""
    Ac = A - A.mean(0)
    Bc = B - B.mean(0)
    return kabsch(Ac, Bc)


def fit_planes_labels(L, D, K, min_support=250, max_planes=14, max_rms=0.08):
    """Same as e0_plane_pose.fit_planes but keeps raw label ids per merged plane."""
    X = backproject(D, K)
    valid = (D > 0) & np.isfinite(D) & (L >= 0)
    out = []
    for j in np.unique(L[valid]):
        sel = valid & (L == j)
        pts = X[sel]
        if len(pts) < min_support:
            continue
        c = pts.mean(0)
        Q = pts - c
        _, s, vt = np.linalg.svd(Q, full_matrices=False)
        n = vt[2] / (np.linalg.norm(vt[2]) + 1e-9)
        d = float(n @ c)
        if d > 0:
            n, d = -n, -d
        rms = float(np.sqrt(np.mean((Q @ n) ** 2)))
        if rms > max_rms:
            continue
        step = max(1, len(pts) // 4000)
        mask = (L == j)
        b = mask.copy()
        b[1:, :] &= mask[:-1, :]; b[:-1, :] &= mask[1:, :]
        b[:, 1:] &= mask[:, :-1]; b[:, :-1] &= mask[:, 1:]
        b = mask & ~b
        bpts = X[b]
        bstep = max(1, len(bpts) // 2000)
        out.append(dict(label=int(j), labels={int(j)}, n=n.astype(np.float64), d=d,
                        c=c.astype(np.float64), support=int(len(pts)),
                        rms=rms, pts=pts[::step].astype(np.float64),
                        bpts=bpts[::bstep].astype(np.float64)))
    out.sort(key=lambda p: -p['support'])
    keep = []
    for p in out:
        dup = False
        for q in keep:
            ang = np.degrees(np.arccos(np.clip(p['n'] @ q['n'], -1, 1)))
            if ang < 8.0 and abs(p['d'] - q['d']) < 0.06:
                q['support'] += p['support']
                q['labels'] |= p['labels']
                q['pts'] = np.concatenate([q['pts'], p['pts']], 0)
                if len(q['pts']) > 4000:
                    q['pts'] = q['pts'][::max(1, len(q['pts']) // 4000)]
                q['bpts'] = np.concatenate([q['bpts'], p['bpts']], 0)
                dup = True
                break
        if not dup:
            keep.append(p)
    return keep[:max_planes]


def plane_pose_only(S, T, pair_ang_tol=12.0):
    """Plane-only fallback identical to E0's search, but returns pose only
    (never reads GT)."""
    up_s, up_t = estimate_up(S), estimate_up(T)
    tgt_pairs = []
    for j, k in combinations(range(len(T)), 2):
        ca = abs(T[j]['n'] @ T[k]['n'])
        ang = np.degrees(np.arccos(np.clip(ca, -1, 1)))
        if 20.0 <= ang <= 160.0:
            tgt_pairs.append((j, k, ang))
    best = None
    for i, k in combinations(range(len(S)), 2):
        ca = abs(S[i]['n'] @ S[k]['n'])
        ang_s = np.degrees(np.arccos(np.clip(ca, -1, 1)))
        if not (20.0 <= ang_s <= 160.0):
            continue
        for j, l, ang_t in tgt_pairs:
            if abs(ang_s - ang_t) > pair_ang_tol:
                continue
            for (jj, ll) in ((j, l), (l, j)):
                R = hypothesis_R(S[i]['n'], S[k]['n'],
                                 T[jj]['n'], T[ll]['n'])
                err = np.degrees(np.arccos(np.clip((R @ S[i]['n']) @ T[jj]['n'], -1, 1)))
                err2 = np.degrees(np.arccos(np.clip((R @ S[k]['n']) @ T[ll]['n'], -1, 1)))
                if err > 20 or err2 > 20:
                    continue
                if up_s is not None and up_t is not None:
                    if float((R @ up_s) @ up_t) < np.cos(np.radians(30.0)):
                        continue
                ms0 = match_planes(R, np.zeros(3), S, T, ang_thr=20.0,
                                   off_thr=1e9, use_t=False)
                if len(ms0) < 3:
                    continue
                t = solve_t(ms0, S, T)
                if t is None:
                    continue
                ms = match_planes(R, t, S, T, ang_thr=15.0, off_thr=0.12)
                if len(ms) < 3:
                    continue
                score = len(ms) - 0.1 * sum(m[0] for m in ms)
                if best is None or score > best['score']:
                    best = dict(R=R.copy(), t=t.copy(), score=score)
    if best is None:
        return None
    R, t = refine(best['R'], best['t'], S, T)
    if up_s is not None and up_t is not None:
        if float((R @ up_s) @ up_t) < np.cos(np.radians(30.0)):
            return None
    ms = match_planes(R, t, S, T, ang_thr=12.0, off_thr=0.08)
    if len(ms) < 3:
        return None
    T_st = np.eye(4)
    T_st[:3, :3] = R
    T_st[:3, 3] = t
    return T_st


def line_from_points(P):
    c = P.mean(0)
    _, _, vt = np.linalg.svd(P - c, full_matrices=False)
    u = vt[0] / (np.linalg.norm(vt[0]) + 1e-12)
    t = (P - c) @ u
    return c, u, t


def ransac_line_segments(P, min_inl=15, tol=0.04, min_len=0.15, max_seg=4, seed=0):
    rng = np.random.RandomState(seed)
    P = np.asarray(P, float)
    alive = np.ones(len(P), bool)
    segs = []
    for _ in range(max_seg):
        idx_alive = np.where(alive)[0]
        if len(idx_alive) < min_inl:
            break
        Q = P[idx_alive]
        best = None
        for _it in range(200):
            a, b = rng.choice(len(Q), 2, replace=False)
            u = Q[b] - Q[a]
            lu = np.linalg.norm(u)
            if lu < 1e-6:
                continue
            u = u / lu
            rel = Q - Q[a]
            perp = np.linalg.norm(rel - np.outer(rel @ u, u), axis=1)
            inl = perp < tol
            cnt = int(inl.sum())
            if best is None or cnt > best[0]:
                best = (cnt, inl, u)
        if best is None or best[0] < min_inl:
            break
        inl = best[1]
        c, u, t = line_from_points(Q[inl])
        perp = np.linalg.norm((Q - c) - np.outer((Q - c) @ u, u), axis=1)
        inl = perp < tol
        if inl.sum() < min_inl:
            alive[idx_alive[inl]] = False
            continue
        c, u, _ = line_from_points(Q[inl])
        t_all = (Q - c) @ u
        t0, t1 = float(t_all[inl].min()), float(t_all[inl].max())
        span = float(t1 - t0)
        if span >= min_len:
            p0 = c + t0 * u
            p1 = c + t1 * u
            segs.append(dict(p0=p0, p1=p1, u=u, length=span,
                             support=int(inl.sum()), rms=float(np.median(perp[inl]))))
        alive[idx_alive[inl]] = False
    return segs


# ------------------------------------------------------ structural edges
def extract_edges(planes, L, D, K, rgb=None, is_source=False, max_I=80):
    X = backproject(D, K)
    H, W = D.shape
    edges = []
    eid = 0

    # ---------- C edges: finite plane-plane crease segments ----------
    npl = len(planes)
    for i, j in combinations(range(npl), 2):
        ni, nj = planes[i]['n'], planes[j]['n']
        ang = float(np.degrees(np.arccos(np.clip(abs(ni @ nj), -1, 1))))
        if ang < 20.0 or ang > 160.0:
            continue
        u = np.cross(ni, nj)
        lu = np.linalg.norm(u)
        if lu < 1e-6:
            continue
        u = u / lu
        A = np.stack([ni, nj, u])
        if abs(np.linalg.det(A)) < 1e-6:
            continue
        p0 = np.linalg.solve(A, np.array([planes[i]['d'], planes[j]['d'], 0.0]))
        Pi = planes[i]['pts']
        Pj = planes[j]['pts']
        sel_i = np.abs(Pi @ nj - planes[j]['d']) < 0.05
        sel_j = np.abs(Pj @ ni - planes[i]['d']) < 0.05
        if sel_i.sum() < 20 or sel_j.sum() < 20:
            continue
        ti = (Pi[sel_i] - p0) @ u
        tj = (Pj[sel_j] - p0) @ u
        li0, li1 = np.percentile(ti, [1, 99])
        lj0, lj1 = np.percentile(tj, [1, 99])
        t0 = max(li0, lj0)
        t1 = min(li1, lj1)
        length = float(t1 - t0)
        if length < 0.15:
            continue
        q0 = p0 + t0 * u
        q1 = p0 + t1 * u
        edges.append(dict(id=eid, type='C', p0=q0, p1=q1, u=u, length=length,
                          faces=(i, j), dihedral=ang,
                          support=int(min(sel_i.sum(), sel_j.sum())),
                          subtype='crease'))
        eid += 1

    # ---------- B edges: structural occlusion / silhouette boundaries ----------
    valid = (D > 0.05) & np.isfinite(D)
    PID = -np.ones((H, W), np.int32)
    for pi, pl in enumerate(planes):
        for lab in pl['labels']:
            PID[L == lab] = pi
    border = np.zeros((H, W), bool)
    border[:2, :] = border[-2:, :] = border[:, :2] = border[:, -2:] = True
    nbrs = ((0, 1), (0, -1), (1, 0), (-1, 0))

    # dihedral helper between merged planes
    def pdihed(a, b):
        if a < 0 or b < 0 or a >= npl or b >= npl or a == b:
            return 0.0
        return float(np.degrees(np.arccos(np.clip(abs(planes[a]['n'] @ planes[b]['n']), -1, 1))))

    for pi, pl in enumerate(planes):
        mask = PID == pi
        bmask = np.zeros((H, W), bool)
        for dy, dx in nbrs:
            a_sl = (slice(max(0, dy), H + min(0, dy)), slice(max(0, dx), W + min(0, dx)))
            b_sl = (slice(max(0, -dy), H + min(0, -dy)), slice(max(0, -dx), W + min(0, -dx)))
            a = mask[a_sl]
            b_pid = PID[b_sl]
            b_v = valid[b_sl]
            b_bd = border[b_sl]
            aD = D[a_sl]
            bD = D[b_sl]
            sel = a & b_v & (~b_bd) & (b_pid != pi)
            if not sel.any():
                continue
            ys, xs = np.nonzero(sel)
            yA = ys + max(0, dy); xA = xs + max(0, dx)
            yB = ys + max(0, -dy); xB = xs + max(0, -dx)
            dA = aD[ys, xs]; dB = bD[ys, xs]
            jump = np.abs(dA - dB)
            relj = jump / np.maximum(np.minimum(dA, dB), 0.1)
            is_occ = (jump > 0.06) | (relj > 0.04)
            pidn = b_pid[ys, xs]
            keep = np.ones(len(ys), bool)
            # drop boundaries that lie on the exact plane-plane intersection
            # line (solid crease already represented by C edges)
            for pj_val in np.unique(pidn[pidn >= 0]):
                pj_val = int(pj_val)
                dih = pdihed(pi, pj_val)
                if dih < 20.0:
                    continue
                nj, dj = planes[pj_val]['n'], planes[pj_val]['d']
                ni_, di_ = planes[pi]['n'], planes[pi]['d']
                XA = X[yA, xA]; XB = X[yB, xB]
                solid = ((np.abs(XA @ nj - dj) < 0.08) &
                         (np.abs(XB @ ni_ - di_) < 0.08) &
                         (pidn == pj_val))
                keep &= ~solid
            # flat label cuts (no depth discontinuity) are NOT structural edges
            keep &= ~(~is_occ)
            for y, x, pj in zip(yA[keep], xA[keep], pidn[keep]):
                if X[y, x, 2] <= 0:
                    continue
                bmask[y, x] = True
        if bmask.sum() < 20:
            continue
        ys, xs = np.nonzero(bmask)
        P3 = X[ys, xs]
        fin = np.isfinite(P3).all(1)
        ys, xs, P3 = ys[fin], xs[fin], P3[fin]
        if len(P3) < 20:
            continue
        lab_img = bmask.astype(np.uint8)
        ncomp, comp = cv2.connectedComponents(lab_img, connectivity=8)
        for ci in range(1, ncomp):
            selc = comp[ys, xs] == ci
            if selc.sum() < 25:
                continue
            cy, cx = ys[selc], xs[selc]
            # per-component adjacency / subtype (not propagated over the plane)
            adj_comp = set()
            occ_votes, sil_votes = 0, 0
            stepc = max(1, len(cy) // 80)
            for y, x in zip(cy[::stepc], cx[::stepc]):
                found_occ, found_any = False, False
                for dy, dx in nbrs:
                    yy, xx = y + dy, x + dx
                    if 0 <= yy < H and 0 <= xx < W and valid[yy, xx] and PID[yy, xx] != pi:
                        found_any = True
                        if PID[yy, xx] >= 0:
                            adj_comp.add(int(PID[yy, xx]))
                        if abs(D[y, x] - D[yy, xx]) > 0.06:
                            found_occ = True
                if found_any:
                    if found_occ:
                        occ_votes += 1
                    else:
                        sil_votes += 1
            subtype = 'occ' if occ_votes >= sil_votes else 'sil'
            segs = ransac_line_segments(P3[selc], min_inl=25, tol=0.04,
                                        min_len=0.25, max_seg=2, seed=ci)
            for sg in segs:
                edges.append(dict(id=eid, type='B', p0=sg['p0'], p1=sg['p1'],
                                  u=sg['u'], length=sg['length'], faces=(pi,),
                                  dihedral=0.0, support=sg['support'],
                                  subtype=subtype,
                                  adj_planes=tuple(sorted(adj_comp))))
                eid += 1

    # merge / dedup B edges that describe the same physical boundary
    Cs = [e for e in edges if e['type'] == 'C']
    Bs = [e for e in edges if e['type'] == 'B']
    Bs.sort(key=lambda e: -e['length'])
    keepB = []
    for e in Bs:
        dup = False
        for q in keepB:
            if abs(e['u'] @ q['u']) > np.cos(np.radians(10.0)):
                w = q['p0'] - e['p0']
                dist = np.linalg.norm(w - (w @ e['u']) * e['u'])
                if dist < 0.10:
                    tq = sorted([(q['p0'] - e['p0']) @ e['u'], (q['p1'] - e['p0']) @ e['u']])
                    gap = max(tq[0] - e['length'], -tq[1], 0.0)
                    if gap < 0.25:
                        dup = True
                        break
        if not dup:
            keepB.append(e)
    edges = [e for e in edges if e['type'] not in ('B', 'C')] + Cs + keepB
    eid = 0
    for e in edges:
        e['id'] = eid
        eid += 1

    # ---------- I edges: source image structural lines lifted to 3D ----------
    if is_source and rgb is not None:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        segs2 = []
        try:
            lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
            det = lsd.detect(gray)[0]
            if det is not None:
                segs2 = det.reshape(-1, 2, 2).astype(float)
        except Exception:
            segs2 = []
        if len(segs2) == 0:
            ed = cv2.Canny(gray, 50, 150)
            hl = cv2.HoughLinesP(ed, 1, np.pi/180, threshold=40, minLineLength=25, maxLineGap=5)
            if hl is not None:
                segs2 = hl.reshape(-1, 2, 2).astype(float)
        Nn, _ = C.perspective_normals(D, K)
        cand = []
        for s2 in segs2:
            a, b = s2[0], s2[1]
            lpx = float(np.linalg.norm(b - a))
            if lpx < 25:
                continue
            d2 = (b - a) / lpx
            n2 = np.array([-d2[1], d2[0]])
            nsamp = 14
            ev_ok, ev_tot = 0, 0
            P3 = []
            for t in np.linspace(0.05, 0.95, nsamp):
                p = a + t * (b - a)
                x, y = int(round(p[0])), int(round(p[1]))
                if not (3 <= x < W - 3 and 3 <= y < H - 3):
                    continue
                if D[y, x] <= 0:
                    continue
                P3.append(np.array([(x - K[0, 2]) / K[0, 0] * D[y, x],
                                    (y - K[1, 2]) / K[1, 1] * D[y, x], D[y, x]]))
                q1 = np.round(p + 3 * n2).astype(int)
                q2 = np.round(p - 3 * n2).astype(int)
                if not (0 <= q1[0] < W and 0 <= q1[1] < H and
                        0 <= q2[0] < W and 0 <= q2[1] < H):
                    continue
                d1, d2v = D[q1[1], q1[0]], D[q2[1], q2[0]]
                if d1 <= 0 or d2v <= 0:
                    continue
                ev_tot += 1
                rel = abs(d1 - d2v) / max(min(d1, d2v), 0.1)
                angn = np.degrees(np.arccos(np.clip(
                    abs(Nn[q1[1], q1[0]] @ Nn[q2[1], q2[0]]), -1, 1)))
                if rel > 0.05 or angn > 12.0:
                    ev_ok += 1
            if ev_tot < 4 or ev_ok / max(ev_tot, 1) < 0.5 or len(P3) < 6:
                continue
            P3 = np.asarray(P3)
            c, u, t = line_from_points(P3)
            perp = np.linalg.norm((P3 - c) - np.outer((P3 - c) @ u, u), axis=1)
            inl = perp < 0.06
            if inl.sum() < 5:
                continue
            c, u, _ = line_from_points(P3[inl])
            t_all = (P3 - c) @ u
            t0, t1 = float(t_all[inl].min()), float(t_all[inl].max())
            if t1 - t0 < 0.15:
                continue
            cand.append(dict(id=-1, type='I', p0=c + t0 * u, p1=c + t1 * u,
                             u=u, length=float(t1 - t0), faces=(-1,), dihedral=0.0,
                             support=int(inl.sum()), subtype='image'))
        # merge duplicate I edges, keep longest
        cand.sort(key=lambda e: -e['length'])
        kept = []
        for e in cand:
            dup = False
            for q in kept:
                if abs(e['u'] @ q['u']) > np.cos(np.radians(12)):
                    w = q['p0'] - e['p0']
                    dist = np.linalg.norm(w - (w @ e['u']) * e['u'])
                    # interval overlap along e.u
                    tq = sorted([(q['p0'] - e['p0']) @ e['u'], (q['p1'] - e['p0']) @ e['u']])
                    ov = min(tq[1], e['length']) - max(tq[0], 0.0)
                    if dist < 0.06 and ov > 0.25 * min(e['length'], q['length']):
                        dup = True
                        break
            if not dup:
                kept.append(e)
            if len(kept) >= max_I:
                break
        # drop I edges already explained by a C/B structural edge (same line)
        cb = [e for e in edges if e['type'] in ('C', 'B')]
        kept2 = []
        for e in kept:
            dup = False
            for q in cb:
                if abs(e['u'] @ q['u']) > np.cos(np.radians(12.0)):
                    w = q['p0'] - e['p0']
                    dist = np.linalg.norm(w - (w @ e['u']) * e['u'])
                    tq = sorted([(q['p0'] - e['p0']) @ e['u'], (q['p1'] - e['p0']) @ e['u']])
                    ov = min(tq[1], e['length']) - max(tq[0], 0.0)
                    if dist < 0.08 and ov > 0.25 * min(e['length'], q['length']):
                        dup = True
                        break
            if not dup:
                kept2.append(e)
        for e in kept2:
            e['id'] = eid
            edges.append(e)
            eid += 1

    return edges


def _closest_segments(e1, e2):
    p1, u1, L1 = e1['p0'], e1['u'], e1['length']
    p2, u2, L2 = e2['p0'], e2['u'], e2['length']
    w0 = p1 - p2
    b = float(u1 @ u2)
    den = 1.0 - b * b
    if den < 1e-6:
        return None
    d = float(u1 @ w0)
    e = float(u2 @ w0)
    t1 = (b * e - d) / den
    t2 = e + b * t1
    margin = 0.06
    if not (-margin <= t1 <= L1 + margin and -margin <= t2 <= L2 + margin):
        return None
    q1 = p1 + t1 * u1
    q2 = p2 + t2 * u2
    dist = float(np.linalg.norm(q1 - q2))
    return dict(point=0.5 * (q1 + q2), dist=dist, t1=t1, t2=t2)


def extract_corners(planes, edges, is_source=False, max_corners=120):
    if not edges:
        return []
    trees = [cKDTree(p['pts']) for p in planes]

    def near(pi, x, rad=0.15):
        if pi < 0 or pi >= len(trees):
            return False
        return bool(trees[pi].query(x)[0] <= rad)

    raw = []
    for e1, e2 in combinations(edges, 2):
        if e1['faces'] == e2['faces'] and e1['type'] == e2['type'] == 'C':
            continue
        ang = float(np.degrees(np.arccos(np.clip(abs(e1['u'] @ e2['u']), -1, 1))))
        if ang < 18.0:
            continue
        cl = _closest_segments(e1, e2)
        if cl is None:
            continue
        tau = 0.10 if (e1['type'] != 'I' and e2['type'] != 'I') else 0.12
        if cl['dist'] > tau:
            continue
        x = cl['point']
        if x[2] < 0.15 or np.linalg.norm(x) > 30.0:
            continue
        t1, t2 = e1['type'], e2['type']
        solid = False
        if t1 == 'C' and t2 == 'C':
            faces = set(e1['faces']) | set(e2['faces'])
            if not (3 <= len(faces) <= 4):
                continue
            if not all(near(f, x, 0.15) for f in faces):
                continue
            solid = True
        elif {t1, t2} == {'C', 'B'}:
            ce, be = (e1, e2) if t1 == 'C' else (e2, e1)
            k = be['faces'][0]
            if not near(k, x, 0.15):
                continue
            adj_set = set(be.get('adj_planes', ())) | {k}
            adj_ok = bool(adj_set & set(ce['faces']))
            if not adj_ok:
                continue
            solid = True
        elif t1 == 'B' and t2 == 'B':
            f1, f2 = e1['faces'][0], e2['faces'][0]
            if not (near(f1, x, 0.15) and near(f2, x, 0.15)):
                continue
            if f1 != f2:
                # different planes: require an adjacency clue on at least one
                if not (e1.get('adj_planes') or e2.get('adj_planes')):
                    continue
            solid = True
        elif {t1, t2} == {'I', 'C'}:
            if not is_source:
                continue
            ce = e1 if t1 == 'C' else e2
            if not all(near(f, x, 0.20) for f in ce['faces']):
                continue
            solid = True
        elif t1 == 'I' and t2 == 'I':
            if not is_source:
                continue
            solid = True
        else:
            continue
        if not solid:
            continue
        raw.append(dict(x=x.astype(np.float64),
                        edges=[e1['id'], e2['id']], edges_obj=[e1, e2],
                        angle=ang, dist=cl['dist']))

    if not raw:
        return []

    def signature(c):
        es = c['edges_obj']
        types = sorted([e['type'] for e in es])
        angs = sorted([float(np.degrees(np.arccos(np.clip(
            abs(a['u'] @ b['u']), -1, 1)))) for a, b in combinations(es, 2)])
        diheds = sorted([e['dihedral'] for e in es if e['type'] == 'C'])
        sup = sum(e['length'] for e in es)
        return dict(types=types, angles=angs, dihedrals=diheds,
                    degree=len(es), sup=float(sup),
                    dirs=[e['u'].tolist() for e in es])

    # dedup: merge corners within 0.08 m, keep unique incident edges
    raw.sort(key=lambda c: (-len(c['edges_obj']), -sum(e['length'] for e in c['edges_obj'])))
    merged = []
    for c in raw:
        hit = None
        for m in merged:
            if np.linalg.norm(c['x'] - m['x']) < 0.08:
                hit = m
                break
        if hit is None:
            merged.append(c)
        else:
            ids = {e['id'] for e in hit['edges_obj']}
            for e in c['edges_obj']:
                if e['id'] not in ids:
                    hit['edges_obj'].append(e)
                    ids.add(e['id'])
            hit['x'] = 0.5 * (hit['x'] + c['x'])
    out = []
    for c in merged:
        # dedup same physical edge by geometry (not just id)
        es = sorted(c['edges_obj'], key=lambda e: -e['length'])
        uniq = []
        for e in es:
            dup = False
            for q in uniq:
                if abs(e['u'] @ q['u']) > np.cos(np.radians(10.0)):
                    w = q['p0'] - e['p0']
                    dist = np.linalg.norm(w - (w @ e['u']) * e['u'])
                    if dist < 0.06:
                        dup = True
                        break
            if not dup:
                uniq.append(e)
        c['edges_obj'] = uniq[:6]
        sig = signature(c)
        out.append(dict(x=c['x'], **sig,
                        edge_ids=[e['id'] for e in c['edges_obj']],
                        edges_obj=c['edges_obj']))
    out.sort(key=lambda c: (-c['degree'], -c['sup']))
    out = out[:max_corners]
    # strip edges_obj to keep json-light
    for c in out:
        c.pop('edges_obj', None)
    return out


# ------------------------------------------------------------ matching
TYPE_COST = {('C', 'C'): 0.0, ('B', 'B'): 0.0, ('I', 'I'): 0.0, ('P', 'P'): 0.0,
             ('C', 'I'): 0.22, ('I', 'C'): 0.22,
             ('B', 'I'): 0.22, ('I', 'B'): 0.22,
             ('P', 'I'): 0.22, ('I', 'P'): 0.22,
             ('P', 'C'): 0.35, ('C', 'P'): 0.35,
             ('P', 'B'): 0.45, ('B', 'P'): 0.45,
             ('C', 'B'): 0.55, ('B', 'C'): 0.55}


def unary_cost(cs, ct):
    ts, tt = cs['types'], ct['types']
    m = min(len(ts), len(tt))
    big = 10.0
    best = big
    if len(ts) <= len(tt):
        for perm in permutations(range(len(tt)), len(ts)):
            c = sum(TYPE_COST.get((ts[i], tt[p]), 1.0) for i, p in enumerate(perm))
            best = min(best, c)
    else:
        for perm in permutations(range(len(ts)), len(tt)):
            c = sum(TYPE_COST.get((ts[p], tt[i]), 1.0) for i, p in enumerate(perm))
            best = min(best, c)
    tc = best / max(m, 1) + 0.10 * abs(len(ts) - len(tt))
    as_, at_ = cs['angles'], ct['angles']
    if as_ and at_:
        m2 = min(len(as_), len(at_))
        ac = float(np.mean(np.abs(np.asarray(as_[:m2]) - np.asarray(at_[:m2])))) / 25.0
    else:
        ac = 0.0
    ds_, dt_ = cs['dihedrals'], ct['dihedrals']
    if ds_ and dt_:
        m3 = min(len(ds_), len(dt_))
        dc = float(np.mean(np.abs(np.asarray(ds_[:m3]) - np.asarray(dt_[:m3])))) / 30.0
    else:
        dc = 0.0
    return 0.35 * tc + 0.45 * ac + 0.20 * dc


def old_pairs(KS, KT, ang_tol=12.0, len_lo=0.6, len_hi=1.6, max_per_src=10):
    """Same signature gating as E0b but without the plane-arrangement `hand`
    hard filter (Codex: hand must not be a hard gate)."""
    pairs = []
    for si, s in enumerate(KS):
        cand = []
        for ti, t in enumerate(KT):
            if s['type'] != t['type']:
                continue
            if s['type'] == 'triple':
                d = max(abs(a - b) for a, b in zip(s['angles'], t['angles']))
                if d > ang_tol:
                    continue
                score = d
            else:
                d = abs(s['dihedral'] - t['dihedral'])
                if d > ang_tol:
                    continue
                r = s['length'] / max(t['length'], 1e-6)
                if not (len_lo <= r <= len_hi):
                    continue
                score = d + 10.0 * abs(np.log(r))
            cand.append((score, ti))
        cand.sort()
        for score, ti in cand[:max_per_src]:
            pairs.append((si, ti, float(score)))
    return pairs


def old_dirs(k, planes):
    pl = k.get('planes', ())
    dirs = []
    for a, b in combinations(range(len(pl)), 2):
        u = np.cross(planes[pl[a]]['n'], planes[pl[b]]['n'])
        lu = np.linalg.norm(u)
        if lu > 1e-6:
            dirs.append((u / lu).tolist())
    return dirs


def cand_pairs(CS, CT, topk=10, max_cost=0.85, use_unary=True):
    pairs = []
    for si, cs in enumerate(CS):
        cc = []
        for ti, ct in enumerate(CT):
            cost = unary_cost(cs, ct) if use_unary else 0.0
            if cost <= max_cost:
                cc.append((cost, ti))
        cc.sort()
        for cost, ti in cc[:topk]:
            pairs.append((si, ti, float(cost)))
    return pairs


def frame_angles(a, b):
    v = b['x'] - a['x']
    vn = np.linalg.norm(v)
    if vn < 1e-6:
        return []
    v = v / vn
    out = [np.degrees(np.arccos(np.clip(abs(v @ np.asarray(u)), -1, 1))) for u in a['dirs']]
    out += [np.degrees(np.arccos(np.clip(abs((-v) @ np.asarray(u)), -1, 1))) for u in b['dirs']]
    return sorted(out)


def compat_new(cs, ct, cs2, ct2):
    ds = np.linalg.norm(cs['x'] - cs2['x'])
    dt = np.linalg.norm(ct['x'] - ct2['x'])
    if ds < 0.15 or dt < 0.15:
        return False, 0.0
    if ds / dt < 0.82 or ds / dt > 1.22:
        if abs(ds - dt) > max(0.15, 0.18 * min(ds, dt)):
            return False, 0.0
    fs = frame_angles(cs, cs2)
    ft = frame_angles(ct, ct2)
    if fs and ft:
        m = min(len(fs), len(ft))
        ad = float(np.mean(np.abs(np.asarray(fs[:m]) - np.asarray(ft[:m]))))
        if ad > 25.0:
            return False, 0.0
    else:
        ad = 20.0
    sc = float(np.exp(-(abs(np.log(ds / max(dt, 1e-6))) / 0.18) ** 2) *
               np.exp(-(ad / 20.0) ** 2))
    return True, sc


def compat_old(cs, ct, cs2, ct2):
    ds = np.linalg.norm(cs['x'] - cs2['x'])
    dt = np.linalg.norm(ct['x'] - ct2['x'])
    if ds < 0.15 or dt < 0.15:
        ok = abs(ds - dt) <= 0.12
    else:
        ok = abs(ds / dt - 1.0) <= 0.22 or abs(ds - dt) <= max(0.15, 0.18 * min(ds, dt))
    return ok, (1.0 if ok else 0.0)


def _dir_residual_deg(R, cs, ct):
    """Mean undirected angular residual of incident edge directions."""
    if not cs['dirs'] or not ct['dirs']:
        return 0.0
    rs = np.asarray(cs['dirs']) @ R.T
    tt = np.asarray(ct['dirs'])
    ang = np.degrees(np.arccos(np.clip(np.abs(rs @ tt.T), 0, 1)))
    return float(np.mean(np.min(ang, axis=1)))


def refine_pose_dir(R, t, inl_pairs, CS, CT):
    if len(inl_pairs) < 2:
        return R, t
    pts_s = np.stack([CS[s]['x'] for s, _ in inl_pairs])
    pts_t = np.stack([CT[j]['x'] for _, j in inl_pairs])
    dir_pairs = []
    for s, j in inl_pairs:
        rs = np.asarray(CS[s]['dirs'])
        tt = np.asarray(CT[j]['dirs'])
        if len(rs) == 0 or len(tt) == 0:
            continue
        Rp = rs @ R.T
        A = np.abs(Rp @ tt.T)
        best = np.argmax(A, axis=1)
        for ei, ej in enumerate(best):
            dir_pairs.append((rs[ei], tt[ej]))

    def res(delta):
        dR, _ = cv2.Rodrigues(delta[:3].reshape(3, 1))
        dR = dR
        R2 = dR @ R
        t2 = dR @ t + delta[3:6]
        pred = pts_s @ R2.T + t2
        r = [((pred - pts_t).reshape(-1))]
        for us, ut in dir_pairs:
            v = R2 @ us
            sign = 1.0 if (v @ ut) >= 0 else -1.0
            r.append(0.35 * (v - sign * ut))
        return np.concatenate(r)

    try:
        sol = least_squares(res, np.zeros(6), loss='cauchy', f_scale=0.05,
                            max_nfev=40)
        dR, _ = cv2.Rodrigues(sol.x[:3].reshape(3, 1))
        R2 = dR @ R
        t2 = dR @ t + sol.x[3:6]
        return R2, t2
    except Exception:
        return R, t


def ransac_corners(CS, CT, cands, compat_fn=None, use_dir_check=False,
                   use_dir_refine=False, iters=3000, thr=0.15, seed=0,
                   uok_all=False, uok_type_eq=False,
                   min_tri_edge=0.0, min_tri_area=0.0):
    if len(cands) < 3:
        return None
    rng = np.random.RandomState(seed)
    Ns, Nt = len(CS), len(CT)
    allS = np.stack([c['x'] for c in CS])
    allT = np.stack([c['x'] for c in CT])
    # precompute unary ok matrix
    uok = np.zeros((Ns, Nt), bool)
    if uok_type_eq:
        for s in range(Ns):
            for j in range(Nt):
                uok[s, j] = (CS[s]['type'] == CT[j]['type'])
    elif uok_all:
        uok[:] = True
    else:
        for s in range(Ns):
            for j in range(Nt):
                uok[s, j] = unary_cost(CS[s], CT[j]) <= 0.85
    partners = None
    if compat_fn is not None:
        m = len(cands)
        partners = [[] for _ in range(m)]
        for a in range(m):
            sa, ta, _ = cands[a]
            for b in range(a + 1, m):
                sb, tb, _ = cands[b]
                if sa == sb or ta == tb:
                    continue
                ok, sc = compat_fn(CS[sa], CT[ta], CS[sb], CT[tb])
                if ok:
                    partners[a].append((sc, b))
                    partners[b].append((sc, a))
        # top-k partners per node, highest compatibility first
        K = 12
        partners = [sorted(pl, reverse=True)[:K] for pl in partners]
        partners = [[b for _, b in pl] for pl in partners]

    best = None
    for it in range(iters):
        if partners is None:
            idx = rng.choice(len(cands), 3, replace=False)
            sel = [cands[q] for q in idx]
        else:
            u = rng.randint(len(cands))
            if len(partners[u]) < 2:
                continue
            v = partners[u][rng.randint(len(partners[u]))]
            common = [w for w in partners[u] if w in set(partners[v])]
            if common:
                w = common[rng.randint(len(common))]
            else:
                # random third candidate
                w = rng.randint(len(cands))
                if w in (u, v):
                    continue
                ok1, _ = compat_fn(CS[cands[u][0]], CT[cands[u][1]],
                                   CS[cands[w][0]], CT[cands[w][1]])
                ok2, _ = compat_fn(CS[cands[v][0]], CT[cands[v][1]],
                                   CS[cands[w][0]], CT[cands[w][1]])
                if not (ok1 and ok2):
                    continue
            sel = [cands[u], cands[v], cands[w]]
        if len({s for s, _, _ in sel}) < 3 or len({t for _, t, _ in sel}) < 3:
            continue
        A = np.stack([CS[s]['x'] for s, _, _ in sel])
        B = np.stack([CT[t]['x'] for _, t, _ in sel])
        if np.linalg.matrix_rank(A - A.mean(0), tol=1e-6) < 2:
            continue
        if min_tri_edge > 0.0:
            dd = [np.linalg.norm(A[a] - A[b]) for a, b in ((0,1),(0,2),(1,2))]
            if min(dd) < min_tri_edge:
                continue
            if min_tri_area > 0.0:
                if 0.5 * np.linalg.norm(np.cross(A[1]-A[0], A[2]-A[0])) < min_tri_area:
                    continue
        R = kabsch_points(A, B)
        t = B.mean(0) - R @ A.mean(0)
        pred = allS @ R.T + t
        d = np.linalg.norm(allT[None, :, :] - pred[:, None, :], axis=2)
        d[~uok] = 1e9
        # greedy one-to-one
        order = np.dstack(np.unravel_index(np.argsort(d, axis=None), d.shape))[0]
        used_s, used_t, inl = set(), set(), []
        for s, j in order:
            if d[s, j] >= thr:
                break
            if s in used_s or j in used_t:
                continue
            if use_dir_check and _dir_residual_deg(R, CS[s], CT[j]) > 28.0:
                continue
            used_s.add(int(s)); used_t.add(int(j)); inl.append((int(s), int(j)))
        if best is None or len(inl) > best[0]:
            best = (len(inl), R, t, inl)
    if best is None or best[0] < 3:
        return None
    _, R, t, inl = best
    # iterative refine with rollback if inliers collapse
    for _ in range(4):
        if len(inl) < 3:
            break
        prev_R, prev_t, prev_inl = R, t, inl
        A = np.stack([CS[s]['x'] for s, _ in inl])
        B = np.stack([CT[j]['x'] for _, j in inl])
        R = kabsch_points(A, B)
        t = B.mean(0) - R @ A.mean(0)
        if use_dir_refine:
            R, t = refine_pose_dir(R, t, inl, CS, CT)
        pred = allS @ R.T + t
        d = np.linalg.norm(allT[None, :, :] - pred[:, None, :], axis=2)
        d[~uok] = 1e9
        order = np.dstack(np.unravel_index(np.argsort(d, axis=None), d.shape))[0]
        used_s, used_t, new_inl = set(), set(), []
        for s, j in order:
            if d[s, j] >= thr:
                break
            if s in used_s or j in used_t:
                continue
            if use_dir_check and _dir_residual_deg(R, CS[s], CT[j]) > 28.0:
                continue
            used_s.add(int(s)); used_t.add(int(j)); new_inl.append((int(s), int(j)))
        if len(new_inl) < 3:
            R, t, inl = prev_R, prev_t, prev_inl
            break
        if new_inl == prev_inl:
            inl = new_inl
            break
        inl = new_inl
    return dict(R=R, t=t, inl=inl, n=len(inl))


# ------------------------------------------------------------ pipeline
def load_pair(idx):
    data = pickle.load(open(CACHE, 'rb'))['scannet']
    e = data[idx]
    scene, src, tgt = e['pair']
    Ds = np.load(DA3 / scene / 'zoe' / f'{src}.depth.gen.npy').astype(np.float32)
    Ds[~np.isfinite(Ds) | (Ds <= 0)] = 0
    Dt = np.array(Image.open(ROOT / 'data/scannet' / scene / 'query' /
                             f'{tgt}.dense.depth.png')).astype(np.float32) / 1000.0
    Dt[Dt < 0.05] = 0
    Ls = np.load(EDGE / f'src_edges_{scene}_{src}.npz')['L']
    Lt = np.load(EDGE / f'tgt_labels_{scene}_{tgt}.npz')['L']
    rgb = np.array(Image.open(ROOT / 'data/scannet' / scene / 'query' /
                              f'{src}.color.png').convert('RGB'))
    return e, scene, src, tgt, Ds, Dt, Ls, Lt, rgb


def old_dirs_json(k, planes):
    return old_dirs(k, planes)


def post_pose(R, t, S, T, idx, inl_pairs, CS, CT, route, extra,
              dirsS=None, dirsT=None):
    """Shared plane refine/fallback; seals BOTH raw corner output and final."""
    extra = dict(extra)
    extra['n_inlier'] = len(inl_pairs)
    raw_corr = []
    for s, j in inl_pairs:
        c = [int(s), int(j), CS[s]['x'].tolist(), CT[j]['x'].tolist()]
        if dirsS is not None and dirsT is not None:
            c.append(dirsS[s])
            c.append(dirsT[j])
        raw_corr.append(c)
    T_raw = np.eye(4)
    T_raw[:3, :3] = R
    T_raw[:3, 3] = t
    raw = dict(raw_T=T_raw.tolist(), raw_corr=raw_corr,
               raw_route='corner_raw')
    ms = match_planes(R, t, S, T, ang_thr=15.0, off_thr=0.12)
    if len(ms) == 0:
        Tf = plane_pose_only(S, T)
        if Tf is not None:
            return dict(pair=idx, route='plane_fallback', ok=True,
                        T=Tf.tolist(), correspondences=[],
                        n_plane=0, **raw, **extra)
        return dict(pair=idx, route='fail', ok=False, T=None,
                    correspondences=[], n_plane=0, **raw, **extra)
    if len(ms) >= 3:
        t2 = solve_t(ms, S, T)
        if t2 is not None:
            R2 = kabsch(np.stack([S[i]['n'] for _, i, _, _, _ in ms]),
                        np.stack([T[j]['n'] for _, _, j, _, _ in ms]))
            R, t = R2, t2
            ms = match_planes(R, t, S, T, ang_thr=12.0, off_thr=0.08)
    T_st = np.eye(4)
    T_st[:3, :3] = R
    T_st[:3, 3] = t
    return dict(pair=idx, route=route, ok=True, T=T_st.tolist(),
                correspondences=raw_corr, n_plane=len(ms), **raw, **extra)


def run_one_arm(arm, idx, seed, S, T, KS, KT, CS, CT, t_extract):
    t0 = time.time()
    extra = dict(arm=arm, seed=seed)
    if arm in ('old-1st', 'old-2nd'):
        pairs = old_pairs(KS, KT, max_per_src=10)
        extra.update(n_s=len(KS), n_t=len(KT), n_cand=len(pairs))
        if arm == 'old-1st':
            res = ransac_corners(KS, KT, pairs, compat_fn=None,
                                 use_dir_check=False, use_dir_refine=False,
                                 iters=3000, thr=0.15, seed=seed,
                                 uok_type_eq=True)
        else:
            res = ransac_corners(KS, KT, pairs, compat_fn=compat_old,
                                 use_dir_check=False, use_dir_refine=False,
                                 iters=3000, thr=0.15, seed=seed,
                                 uok_type_eq=True)
        if res is not None:
            R, t, inl = res['R'], res['t'], res['inl']
            extra['n_inlier'] = int(res['n'])
        dirsS = [old_dirs(k, S) for k in KS]
        dirsT = [old_dirs(k, T) for k in KT]
        Ccmp, Tcmp = KS, KT
    else:
        max_cost = 0.85
        pairs = cand_pairs(CS, CT, topk=10, max_cost=max_cost)
        extra.update(n_s=len(CS), n_t=len(CT), n_cand=len(pairs))
        if arm == 'new-1st':
            res = ransac_corners(CS, CT, pairs, compat_fn=None,
                                 use_dir_check=False, use_dir_refine=False,
                                 iters=3000, thr=0.15, seed=seed)
        else:
            # main 2x2: second-order graph matching only (no dir hard gate)
            res = ransac_corners(CS, CT, pairs, compat_fn=compat_new,
                                 use_dir_check=False, use_dir_refine=False,
                                 iters=3000, thr=0.15, seed=seed)
        if res is not None:
            R, t, inl = res['R'], res['t'], res['inl']
            extra['n_inlier'] = int(res['n'])
        dirsS = [c['dirs'] for c in CS]
        dirsT = [c['dirs'] for c in CT]
        Ccmp, Tcmp = CS, CT

    if res is None or extra.get('n_inlier', 0) < 4:
        Tf = plane_pose_only(S, T)
        dt = time.time() - t0
        ex = dict(extra)
        ex['n_inlier'] = int(extra.get('n_inlier', 0))
        if Tf is not None:
            return dict(pair=idx, route='plane_fallback', ok=True,
                        T=Tf.tolist(), correspondences=[],
                        n_plane=0, raw_T=None, raw_corr=[],
                        raw_route='none', **ex,
                        time_match=dt, time_total=dt + t_extract)
        return dict(pair=idx, route='fail', ok=False, T=None,
                    correspondences=[], n_plane=0,
                    raw_T=None, raw_corr=[], raw_route='none', **ex,
                    time_match=dt, time_total=dt + t_extract)
    rec = post_pose(R, t, S, T, idx, inl, Ccmp, Tcmp, 'corner', extra,
                    dirsS=dirsS, dirsT=dirsT)
    dt = time.time() - t0
    rec['time_match'] = dt
    rec['time_total'] = dt + t_extract
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--indices', default='1,2,3,4,5,6,7,8')
    ap.add_argument('--seeds', default='0,1,2')
    ap.add_argument('--out', default='e0c_sealed_runs.json')
    ap.add_argument('--debug', action='store_true')
    args = ap.parse_args()
    inds = [int(x) for x in args.indices.split(',') if x.strip()]
    seeds = [int(x) for x in args.seeds.split(',') if x.strip()]
    records = []
    for idx in inds:
        e, scene, src, tgt, Ds, Dt, Ls, Lt, rgb = load_pair(idx)
        t0 = time.time()
        S = fit_planes_labels(Ls, Ds, C.K_S, max_planes=14)
        T = fit_planes_labels(Lt, Dt, C.K_T, max_planes=14)
        t_fit = time.time() - t0
        KS = extract_keypoints(S)
        KT = extract_keypoints(T)
        t_old = time.time() - t0 - t_fit
        t1 = time.time()
        Es = extract_edges(S, Ls, Ds, C.K_S, rgb=rgb, is_source=True)
        Et = extract_edges(T, Lt, Dt, C.K_T, rgb=None, is_source=False)
        CS = extract_corners(S, Es, is_source=True)
        CT = extract_corners(T, Et, is_source=False)
        t_new = time.time() - t1
        if args.debug:
            print(f"pair {idx} {scene} planes {len(S)}/{len(T)} "
                  f"edgesS {len(Es)} ({sum(1 for x in Es if x['type']=='C')}C/"
                  f"{sum(1 for x in Es if x['type']=='B')}B/"
                  f"{sum(1 for x in Es if x['type']=='I')}I) "
                  f"edgesT {len(Et)} ({sum(1 for x in Et if x['type']=='C')}C/"
                  f"{sum(1 for x in Et if x['type']=='B')}B) "
                  f"corners {len(CS)}/{len(CT)} old {len(KS)}/{len(KT)} "
                  f"fit {t_fit:.2f}s old {t_old:.2f}s new {t_new:.2f}s", flush=True)
        for arm in ('old-1st', 'old-2nd', 'new-1st', 'new-2nd'):
            t_extract = t_fit + (t_old if arm.startswith('old') else t_new)
            for seed in seeds:
                rec = run_one_arm(arm, idx, seed, S, T, KS, KT, CS, CT, t_extract)
                rec['scene'] = scene
                rec['pair_name'] = (src, tgt)
                records.append(rec)
        print(f"pair {idx} done", flush=True)
    json.dump(records, open(OUT / args.out, 'w'), indent=1)
    print('saved', OUT / args.out, 'records', len(records))


if __name__ == '__main__':
    main()
