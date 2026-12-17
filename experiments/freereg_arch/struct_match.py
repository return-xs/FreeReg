"""Typed incident-edge subset descriptor + training-free global pose matching.

P0 matcher fixes (2026-12-16):
  * corners carry an aligned incident-edge list (type, dir, dihedral, edge_id,
    instance/ancestry) instead of independently sorted types/angles/dirs;
  * unary cost enumerates typed subset injections (>=2 incident edges) and
    stores the winning incident-edge assignment M;
  * the SAME M is reused for type cost, within-corner angle residual, frame
    angle residual and (after a rotation R) direction residual;
  * fixed-budget multi-peak scale + RANSAC triples + weighted Umeyama with
    distance AND shared-direction inlier checks.

No GT is read here.  No training.
"""
from __future__ import annotations

import time
from itertools import combinations, permutations
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

TYPE_COST = {
    ('C', 'C'): 0.0, ('B', 'B'): 0.0, ('I', 'I'): 0.0, ('P', 'P'): 0.0,
    ('C', 'I'): 0.22, ('I', 'C'): 0.22,
    ('B', 'I'): 0.22, ('I', 'B'): 0.22,
    ('P', 'I'): 0.22, ('I', 'P'): 0.22,
    ('P', 'C'): 0.35, ('C', 'P'): 0.35,
    ('P', 'B'): 0.45, ('B', 'P'): 0.45,
    ('C', 'B'): 0.55, ('B', 'C'): 0.55,
}

DEFAULT_MATCH_CFG = dict(
    topk=10, max_cost=0.85, lo=0.1, hi=5.0, iters=3000, thr=0.15,
    seed=0, max_hypotheses=6, angle_tol=25.0, frame_tol=25.0,
    dir_thr=45.0, min_dist=0.15, max_inc=4, scale_tol=0.22,
    max_maps=3, map_margin=0.12, thr_div_peak=0,
)


def _as_unit(v):
    v = np.asarray(v, float)
    n = float(np.linalg.norm(v))
    if n < 1e-9:
        return np.zeros(3, float)
    return v / n


def make_corner(x, incident, **meta) -> Dict:
    """Build a corner dict with an aligned incident-edge list."""
    inc = []
    for e in incident:
        d = _as_unit(e.get('dir'))
        if float(np.linalg.norm(d)) < 0.5:
            continue
        e2 = dict(e)
        e2['dir'] = d
        if e2.get('type') is None:
            e2['type'] = 'B'
        inc.append(e2)
    # keep the longest few incident edges (longest are more reliable)
    inc.sort(key=lambda e: -float(e.get('length', 0.0)))
    c = dict(x=np.asarray(x, float), incident=inc, **meta)
    types = [e['type'] for e in inc]
    dirs = [e['dir'] for e in inc]
    angs = []
    for a in range(len(inc)):
        for b in range(a + 1, len(inc)):
            angs.append(float(np.degrees(np.arccos(np.clip(
                abs(float(inc[a]['dir'] @ inc[b]['dir'])), 0, 1)))))
    c['types'] = types
    c['dirs'] = dirs
    c['angles'] = sorted(angs)
    c['dihedrals'] = sorted(float(e['dihedral']) for e in inc
                            if e.get('type') == 'C'
                            and e.get('dihedral') is not None)
    c['degree'] = len(inc)
    c['sup'] = float(sum(float(e.get('length', 0.0)) for e in inc))
    return c


def _prep(c):
    inc = c.get('incident', [])[:4]
    dirs = np.stack([e['dir'] for e in inc]) if inc else np.zeros((0, 3))
    n = len(inc)
    ang = np.zeros((n, n), float)
    if n:
        dots = np.clip(np.abs(dirs @ dirs.T), 0, 1)
        ang = np.degrees(np.arccos(dots))
    types = [e.get('type', 'B') for e in inc]
    dih = [e.get('dihedral') for e in inc]
    lengths = [float(e.get('length', 0.0)) for e in inc]
    keys = [e.get('edge_id', e.get('ancestry', i)) for i, e in enumerate(inc)]
    rawver = [bool(e.get('raw_verified', False)) for e in inc]
    return dirs, ang, types, dih, lengths, keys, rawver


def typed_unary_costs(cs: Dict, ct: Dict, angle_tol: float = 25.0,
                      max_inc: int = 4, max_maps: int = 3,
                      cost_margin: float = 0.12):
    """Top near-optimal typed incident-edge subset assignments.

    Symmetric corners can have multiple equally valid edge permutations; keep
    a small set of near-optimal maps so global geometry (rotation residual)
    can disambiguate instead of locking an arbitrary tie.
    Returns (best_cost, maps) where maps=[dict(cost,assign,m),...].
    """
    ds, angs, ts, dih_s, lens_s, keys_s, _ = _prep(cs)
    dt, angt, tt, dih_t, lens_t, keys_t, _ = _prep(ct)
    ns = min(len(ds), max_inc)
    nt = min(len(dt), max_inc)
    if ns < 2 or nt < 2:
        return 10.0, []
    options = []
    mmin = 2
    mmax = min(ns, nt)
    for m in range(mmin, mmax + 1):
        for cs_idx in combinations(range(ns), m):
            for ct_idx in permutations(range(nt), m):
                tc = 0.0
                for i, j in zip(cs_idx, ct_idx):
                    tc += TYPE_COST.get((ts[i], tt[j]), 1.0)
                tc /= m
                ar = 0.0
                n_ar = 0
                for a in range(m):
                    for b in range(a + 1, m):
                        ar += abs(angs[cs_idx[a], cs_idx[b]] -
                                  angt[ct_idx[a], ct_idx[b]])
                        n_ar += 1
                ang_res = (ar / n_ar) if n_ar else angle_tol
                dr = 0.0
                n_dr = 0
                for i, j in zip(cs_idx, ct_idx):
                    if ts[i] == 'C' and tt[j] == 'C' and \
                            dih_s[i] is not None and dih_t[j] is not None:
                        dr += abs(float(dih_s[i]) - float(dih_t[j]))
                        n_dr += 1
                dih_term = (dr / n_dr) / 30.0 if n_dr else 0.0
                unmatched = (ns + nt - 2 * m)
                cost = (0.35 * tc +
                        0.45 * min(ang_res / max(angle_tol, 1e-6), 2.0) +
                        0.20 * min(dih_term, 2.0) +
                        0.08 * unmatched)
                assign = tuple((int(i), int(j))
                               for i, j in zip(cs_idx, ct_idx))
                options.append((float(cost), m, assign))
    if not options:
        return 10.0, []
    # dedup identical assignments (subset permutations produce distinct maps)
    options.sort(key=lambda z: z[0])
    best_cost = options[0][0]
    maps = []
    seen = set()
    for cost, m, assign in options:
        if cost > best_cost + cost_margin and len(maps) >= 1:
            break
        key = frozenset(assign)
        if key in seen:
            continue
        seen.add(key)
        maps.append(dict(cost=float(cost), assign=assign, m=int(m)))
        if len(maps) >= max_maps:
            break
    return best_cost, maps


def typed_unary_cost(cs: Dict, ct: Dict, angle_tol: float = 25.0,
                     max_inc: int = 4, cache: Optional[Dict] = None):
    """Best typed incident-edge subset assignment cost.

    Returns (cost, assignment) with assignment = tuple of (i_s, j_t).
    The same assignment is later reused for directional residuals.
    """
    best, maps = typed_unary_costs(cs, ct, angle_tol=angle_tol,
                                   max_inc=max_inc, max_maps=1)
    if not maps:
        return best, ()
    return best, maps[0]['assign']


def _old_typed_unary_cost_unused(cs: Dict, ct: Dict, angle_tol: float = 25.0,
                     max_inc: int = 4, cache: Optional[Dict] = None):
    ds, angs, ts, dih_s, lens_s, keys_s, _ = _prep(cs)
    dt, angt, tt, dih_t, lens_t, keys_t, _ = _prep(ct)
    ns = min(len(ds), max_inc)
    nt = min(len(dt), max_inc)
    if ns < 2 or nt < 2:
        return 10.0, ()
    best_cost = 1e9
    best_assign = ()
    mmin = 2
    mmax = min(ns, nt)
    for m in range(mmin, mmax + 1):
        for cs_idx in combinations(range(ns), m):
            for ct_idx in permutations(range(nt), m):
                # type cost
                tc = 0.0
                for i, j in zip(cs_idx, ct_idx):
                    tc += TYPE_COST.get((ts[i], tt[j]), 1.0)
                tc /= m
                # within-corner angle residual on SAME assignment
                ar = 0.0
                n_ar = 0
                for a in range(m):
                    for b in range(a + 1, m):
                        ar += abs(angs[cs_idx[a], cs_idx[b]] -
                                  angt[ct_idx[a], ct_idx[b]])
                        n_ar += 1
                ang_res = (ar / n_ar) if n_ar else angle_tol
                # dihedral residual for matched C-C pairs
                dr = 0.0
                n_dr = 0
                for i, j in zip(cs_idx, ct_idx):
                    if ts[i] == 'C' and tt[j] == 'C' and \
                            dih_s[i] is not None and dih_t[j] is not None:
                        dr += abs(float(dih_s[i]) - float(dih_t[j]))
                        n_dr += 1
                dih_term = (dr / n_dr) / 30.0 if n_dr else 0.0
                unmatched = (ns + nt - 2 * m)
                cost = (0.35 * tc +
                        0.45 * min(ang_res / max(angle_tol, 1e-6), 2.0) +
                        0.20 * min(dih_term, 2.0) +
                        0.05 * unmatched)
                if cost < best_cost:
                    best_cost = float(cost)
                    best_assign = tuple((int(i), int(j))
                                        for i, j in zip(cs_idx, ct_idx))
    return best_cost, best_assign


def _ang_between(u, v):
    return float(np.degrees(np.arccos(np.clip(abs(float(u @ v)), 0, 1))))


def _maps_of(m):
    if m is None:
        return []
    if isinstance(m, dict):
        return [m]
    if isinstance(m, (list, tuple)) and len(m) and isinstance(m[0], dict):
        return list(m)
    return [dict(cost=0.0, assign=tuple(m))]


def _angles_to(dirs: np.ndarray, v: np.ndarray) -> np.ndarray:
    if len(dirs) == 0:
        return np.zeros(0, float)
    return np.degrees(np.arccos(np.clip(np.abs(dirs @ v), 0, 1)))


def pair_compat(cs, ct, cs2, ct2, maps1, maps2, frame_tol=25.0,
                min_dist=0.15):
    """Rotation/scale invariant compatibility sharing the unary assignment.

    Frame angles (vector between corners vs each assigned incident edge) are
    evaluated on ONE mapping M per corner (near-optimal map set), not on
    sorted lists and not independently per residual term.
    """
    vs = cs2['x'] - cs['x']
    vt = ct2['x'] - ct['x']
    ds = float(np.linalg.norm(vs))
    dt = float(np.linalg.norm(vt))
    if ds < min_dist or dt < min_dist:
        return False, 0.0, 180.0, 0.0
    us = vs / ds
    ut = vt / dt
    inc_s = cs['incident'][:4]
    inc_t = ct['incident'][:4]
    inc_s2 = cs2['incident'][:4]
    inc_t2 = ct2['incident'][:4]
    M1s = _maps_of(maps1)
    M2s = _maps_of(maps2)
    if not M1s or not M2s:
        return False, 0.0, 180.0, 0.0
    ds1 = np.stack([e['dir'] for e in inc_s]) if inc_s else np.zeros((0, 3))
    dt1 = np.stack([e['dir'] for e in inc_t]) if inc_t else np.zeros((0, 3))
    ds2 = np.stack([e['dir'] for e in inc_s2]) if inc_s2 else np.zeros((0, 3))
    dt2 = np.stack([e['dir'] for e in inc_t2]) if inc_t2 else np.zeros((0, 3))
    a_s1 = _angles_to(ds1, us); a_t1 = _angles_to(dt1, ut)
    a_s2 = _angles_to(ds2, -us); a_t2 = _angles_to(dt2, -ut)
    M1s = sorted(M1s, key=lambda m: float(m['cost']))
    M2s = sorted(M2s, key=lambda m: float(m['cost']))
    best = None
    for ma in M1s[:2]:
        for mb in M2s[:2]:
            res = []
            asg1 = ma['assign']; asg2 = mb['assign']
            for i, j in asg1:
                if i < len(a_s1) and j < len(a_t1):
                    res.append(abs(a_s1[i] - a_t1[j]))
            for i, j in asg2:
                if i < len(a_s2) and j < len(a_t2):
                    res.append(abs(a_s2[i] - a_t2[j]))
            if not res:
                continue
            frame = float(np.mean(res))
            if frame > frame_tol:
                continue
            joint = float(ma['cost'] + mb['cost']) + 0.45 * frame / 25.0
            if best is None or joint < best[0]:
                best = (joint, frame, ma['cost'], mb['cost'])
            # cheap early exit for clearly compatible well-costed maps
            if frame <= 6.0 and joint <= 1.0:
                break
        if best is not None and best[1] <= 6.0 and best[0] <= 1.0:
            break
    if best is None:
        return False, 0.0, 180.0, ds / dt
    joint, frame, ca, cb = best
    w = float(np.exp(-(frame / 18.0) ** 2) * np.exp(-0.5 * (ca + cb)))
    return True, w, frame, ds / dt


def shared_dir_residual_deg(R, cs, ct, assign) -> float:
    """Mean undirected direction residual on the shared incident assignment."""
    inc_s = cs.get('incident', [])[:4]
    inc_t = ct.get('incident', [])[:4]
    if not assign or not inc_s or not inc_t:
        return 0.0
    ang = []
    for i, j in assign:
        if i < len(inc_s) and j < len(inc_t):
            v = R @ inc_s[i]['dir']
            ang.append(_ang_between(v, inc_t[j]['dir']))
    return float(np.mean(ang)) if ang else 0.0


def scale_peaks_from_samples(ratios, weights, lo=0.1, hi=5.0, bins=110,
                             smooth_sigma=1.6, min_prominence=0.07):
    ratios = np.asarray(ratios, float)
    weights = np.asarray(weights, float)
    out = dict(n_samples=int(len(ratios)), peaks=[])
    if len(ratios) < 5 or weights.sum() <= 0:
        return out
    edges = np.linspace(lo, hi, bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    hist, _ = np.histogram(ratios, bins=edges, weights=weights)
    dens = gaussian_filter1d(hist, sigma=smooth_sigma)
    if dens.max() <= 0:
        return out
    pk, props = find_peaks(dens, prominence=min_prominence * dens.max(),
                           distance=max(2, bins // 30))
    pk = list(int(v) for v in pk)
    proms = [float(v) for v in props.get('prominences', np.ones(len(pk)))]
    for jj, nb in ((0, 1), (bins - 1, bins - 2)):
        if dens[jj] > dens[nb] and dens[jj] >= min_prominence * dens.max():
            if jj not in pk:
                pk.append(jj)
                proms.append(float(dens[jj]))
    if len(pk) == 0:
        pk = [int(np.argmax(dens))]
        proms = [float(dens.max())]
    pk = np.array(pk)
    order = np.argsort(-dens[pk])
    peaks = []
    used = []
    for idx in order:
        j = int(pk[idx])
        c0 = float(centers[j])
        if any(abs(c0 - uc) / max(uc, 1e-9) < 0.08 for uc in used):
            continue
        used.append(c0)
        bw = max(2, int(round(2 * smooth_sigma)))
        lo_v, hi_v = edges[max(0, j - bw)], edges[min(len(edges) - 1, j + bw + 1)]
        sel = (ratios >= lo_v) & (ratios <= hi_v)
        if sel.sum() == 0:
            continue
        ww = weights[sel]
        wm = float(np.sum(ratios[sel] * ww) / max(ww.sum(), 1e-9))
        ws = float(np.sqrt(np.sum(ww * (ratios[sel] - wm) ** 2) /
                           max(ww.sum(), 1e-9)))
        peaks.append(dict(center=wm, sigma=ws, support=float(ww.sum()),
                          rel_height=float(dens[j] / max(dens.max(), 1e-9)),
                          prominence=float(proms[idx])))
        if len(peaks) >= 5:
            break
    peaks.sort(key=lambda p: -p['support'])
    tot = max(sum(q['support'] for q in peaks), 1e-9)
    for p in peaks:
        p['rel_support'] = p['support'] / tot
    out.update(peaks=peaks, ratios=ratios, weights=weights, centers=centers,
               dens=dens)
    return out


def _scale_ok(r_est, peaks, tol_frac=0.18):
    if not peaks:
        return True
    for p in peaks:
        if (abs(r_est - p['center']) <=
                3 * max(p['sigma'], 0.04 * p['center']) or
                abs(r_est - p['center']) <= tol_frac * p['center']):
            return True
    return False


def umeyama_batch(A, B):
    """Batched similarity A->B for A,B of shape (M,3,3). Returns R,t,s."""
    ca = A.mean(1)
    cb = B.mean(1)
    Ac = A - ca[:, None, :]
    Bc = B - cb[:, None, :]
    H = np.einsum('bni,bnj->bij', Ac, Bc)
    U, S, Vt = np.linalg.svd(H)
    R0 = np.einsum('bji,blj->bil', Vt, U)
    d = np.sign(np.linalg.det(R0))
    D = np.ones((len(A), 3), float)
    D[:, 2] = np.where(d < 0, -1.0, 1.0)
    R = np.einsum('bji,bj,blj->bil', Vt, D, U)
    AR = np.einsum('bik,bjk->bij', Ac, R)
    num = np.sum(Bc * AR, axis=(1, 2))
    den = np.sum(Ac * Ac, axis=(1, 2))
    s = np.where(den > 1e-12, num / np.maximum(den, 1e-12), 0.0)
    t = cb - s[:, None] * np.einsum('bij,bj->bi', R, ca)
    return R, t, s


def _pose_from_pairs(pairs, CS, CT, weights=None):
    A = np.stack([CS[s]['x'] for s, _ in pairs])
    B = np.stack([CT[t]['x'] for _, t in pairs])
    from experiments.freereg_biedge.baseline_fixes import umeyama_points
    R, t, s = umeyama_points(A, B, estimate_scale=True, w=weights)
    if s <= 0:
        return None
    T = np.eye(4)
    T[:3, :3] = s * R
    T[:3, 3] = t
    return T


def refine_hypothesis(T, CS, CT, unary_cache, uok, thr=0.15, dir_thr=32.0,
                      max_iter=3, maps_by_pair=None):
    """Iteratively refit Umeyama on greedy one-to-one inliers with both
    distance and shared-direction gates; never export stale inliers."""
    def greedy(Tcur, only_pairs=None):
        s = float(np.cbrt(np.linalg.det(Tcur[:3, :3])))
        M = Tcur[:3, :3] / max(s, 1e-9)
        t = Tcur[:3, 3]
        allS = np.stack([c['x'] for c in CS])
        allT = np.stack([c['x'] for c in CT])
        pred = s * (allS @ M.T) + t
        d = np.linalg.norm(allT[None, :, :] - pred[:, None, :], axis=2)
        d[~uok] = 1e9
        order = np.dstack(np.unravel_index(np.argsort(d, axis=None), d.shape))[0]
        used_s, used_t, inl, inl_d, inl_dir, inl_as = set(), set(), [], [], [], []
        cand = only_pairs if only_pairs is not None else order
        for si, tj in cand:
            si = int(si); tj = int(tj)
            if d[si, tj] >= thr:
                continue
            if si in used_s or tj in used_t:
                continue
            assign = unary_cache.get((si, tj))
            if assign is None:
                continue
            # choose ONE shared map M for this pair under the current R;
            # this frozen M is used for direction residual, CV and export
            cand_maps = (maps_by_pair or {}).get((si, tj))
            if cand_maps:
                best_map = min(
                    cand_maps,
                    key=lambda mm: float(mm['cost']) + 0.45 *
                    min(shared_dir_residual_deg(M, CS[si], CT[tj],
                                                mm['assign']) / 32.0, 2.0))
                assign = best_map['assign']
            dr = shared_dir_residual_deg(M, CS[si], CT[tj], assign)
            if dr > dir_thr:
                continue
            used_s.add(si); used_t.add(tj)
            inl.append((si, tj)); inl_d.append(float(d[si, tj]))
            inl_dir.append(dr); inl_as.append(assign)
        return inl, inl_d, inl_dir, inl_as, M, s

    # initial greedy
    inl, inl_d, inl_dir, inl_as, M, s = greedy(T)
    if len(inl) < 3:
        return None
    Tcur = T
    for _ in range(max_iter):
        T2 = _pose_from_pairs(inl, CS, CT)
        if T2 is None:
            break
        inl2, inl_d2, inl_dir2, inl_as2, M2, s2 = greedy(T2)
        if len(inl2) < 3:
            break
        same = (set(inl2) == set(inl))
        Tcur, inl, inl_d, inl_dir, inl_as, M, s = \
            T2, inl2, inl_d2, inl_dir2, inl_as2, M2, s2
        if same:
            break
    # final recompute from final T (never stale)
    inl_f, inl_df, inl_dirf, inl_asf, Mf, sf = greedy(Tcur)
    if len(inl_f) < 3:
        return None
    return dict(T=Tcur, R=Mf, s=float(sf), inl=inl_f, d=inl_df,
                dir=inl_dirf, n=len(inl_f), assigns=inl_asf)


def match_corners(CS: List[Dict], CT: List[Dict], **kw) -> Dict:
    """Training-free typed-subset corner matcher returning pose hypotheses."""
    cfg = dict(DEFAULT_MATCH_CFG)
    cfg.update(kw)
    t0 = time.time()
    Ns, Nt = len(CS), len(CT)
    out = dict(hypotheses=[], peaks=[], n_candidates=0, n_pairs=0,
               n_samples=0, time_s=0.0, Ns=Ns, Nt=Nt,
               maps_by_pair={}, assigns={},
               n_triples_sampled=0, n_triples_valid=0,
               n_hyps_refined=0, n_hyp_candidates=0,
               U=np.full((Ns, Nt), 10.0, float),
               uok=np.zeros((Ns, Nt), bool))
    if Ns < 3 or Nt < 3:
        out['time_s'] = time.time() - t0
        return out

    # 1) unary cost matrix + assignments
    U = np.full((Ns, Nt), 10.0, float)
    assigns = {}
    maps_by_pair = {}
    for s in range(Ns):
        for t in range(Nt):
            c, maps = typed_unary_costs(CS[s], CT[t], angle_tol=cfg['angle_tol'],
                                        max_inc=cfg['max_inc'],
                                        max_maps=cfg.get('max_maps', 3),
                                        cost_margin=cfg.get('map_margin', 0.12))
            U[s, t] = c
            if c <= cfg['max_cost'] and maps:
                assigns[(s, t)] = maps[0]['assign']
                maps_by_pair[(s, t)] = maps
    uok = U <= cfg['max_cost']

    # 2) candidate pairs: topk per source
    cand = []
    for s in range(Ns):
        order = np.argsort(U[s])[:cfg['topk']]
        for t in order:
            t = int(t)
            if U[s, t] <= cfg['max_cost'] and (s, t) in assigns:
                cand.append(dict(s=s, t=t, cost=float(U[s, t]),
                                 assign=assigns[(s, t)],
                                 maps=maps_by_pair[(s, t)]))
    out['n_candidates'] = len(cand)
    if len(cand) < 3:
        out['time_s'] = time.time() - t0
        return out

    # 3) pairwise compat + scale samples
    m = len(cand)
    partners = [[] for _ in range(m)]
    partner_ratio = {}
    ratios, weights = [], []
    for a in range(m):
        pa = cand[a]
        for b in range(a + 1, m):
            pb = cand[b]
            if pa['s'] == pb['s'] or pa['t'] == pb['t']:
                continue
            ok, sc, frame, ratio = pair_compat(
                CS[pa['s']], CT[pa['t']], CS[pb['s']], CT[pb['t']],
                pa['maps'], pb['maps'], frame_tol=cfg['frame_tol'],
                min_dist=cfg['min_dist'])
            if not ok:
                continue
            w = float(sc * np.exp(-0.5 * (pa['cost'] + pb['cost'])))
            partners[a].append((w, b))
            partners[b].append((w, a))
            partner_ratio[(a, b)] = ratio
            partner_ratio[(b, a)] = ratio
            ratios.append(ratio)
            weights.append(w)
    out['n_pairs'] = len(ratios)
    out['n_samples'] = len(ratios)
    peaks_info = scale_peaks_from_samples(ratios, weights, lo=cfg['lo'],
                                          hi=cfg['hi'])
    peaks = peaks_info.get('peaks', [])
    out['peaks'] = peaks
    if not peaks:
        out['time_s'] = time.time() - t0
        return out
    # threshold in the target-argument metric: reverse calls divide by the
    # primary scale peak center so thresholds stay in target metres
    thr_use = float(cfg['thr'])
    if cfg.get('thr_div_peak', 0):
        p0 = max(float(peaks[0]['center']), 1e-6)
        thr_use = thr_use / p0

    # 4) partners restricted by scale peaks and top-K
    K = 10
    partners_scaled = [[] for _ in range(m)]
    for a in range(m):
        pl = []
        for w, b in sorted(partners[a], reverse=True):
            r = partner_ratio.get((a, b), 0.0)
            if r > 0 and _scale_ok(r, peaks, cfg['scale_tol']):
                pl.append(b)
            if len(pl) >= K:
                break
        partners_scaled[a] = pl

    # 5) sample compatible triples
    rng = np.random.RandomState(cfg['seed'])
    triples = []
    for _ in range(cfg['iters']):
        u = rng.randint(m)
        if len(partners_scaled[u]) < 2:
            continue
        v = partners_scaled[u][rng.randint(len(partners_scaled[u]))]
        if len(partners_scaled[v]) < 2:
            continue
        inter = [w for w in partners_scaled[u] if w in set(partners_scaled[v])]
        if not inter:
            continue
        w = inter[rng.randint(len(inter))]
        sel = [cand[u], cand[v], cand[w]]
        if len({p['s'] for p in sel}) < 3 or len({p['t'] for p in sel}) < 3:
            continue
        triples.append(sel)
    out['n_triples_sampled'] = len(triples)
    if not triples:
        out['time_s'] = time.time() - t0
        return out

    # 6) batch triple poses
    A = np.stack([[[CS[p['s']]['x'] for p in sel] for sel in triples]])[0]
    B = np.stack([[[CT[p['t']]['x'] for p in sel] for sel in triples]])[0]
    # remove degenerate triangles (collinear / too small)
    A_c = A - A.mean(1, keepdims=True)
    B_c = B - B.mean(1, keepdims=True)
    area_a = np.linalg.norm(np.cross(A_c[:, 1] - A_c[:, 0], A_c[:, 2] - A_c[:, 0]), axis=1)
    area_b = np.linalg.norm(np.cross(B_c[:, 1] - B_c[:, 0], B_c[:, 2] - B_c[:, 0]), axis=1)
    good = (area_a > 1e-4) & (area_b > 1e-4)
    R, t, s = umeyama_batch(A, B)
    good &= (s > 1e-6)
    r_est = np.where(s > 1e-6, 1.0 / np.maximum(s, 1e-9), 0.0)
    if peaks:
        pcenters = np.array([p['center'] for p in peaks])
        psig = np.array([p['sigma'] for p in peaks])
        okp = np.zeros(len(s), bool)
        for pi in range(len(peaks)):
            okp |= ((np.abs(r_est - pcenters[pi]) <=
                     3 * np.maximum(psig[pi], 0.04 * pcenters[pi])) |
                    (np.abs(r_est - pcenters[pi]) <=
                     cfg['scale_tol'] * pcenters[pi]))
        good &= okp
    if not good.any():
        out['time_s'] = time.time() - t0
        return out
    idx = np.nonzero(good)[0]
    out['n_triples_valid'] = int(len(idx))
    R, t, s = R[idx], t[idx], s[idx]
    triples_g = [triples[i] for i in idx]
    allS = np.stack([c['x'] for c in CS])
    allT = np.stack([c['x'] for c in CT])
    # pre-score poses: nearest-target distance count (vectorized)
    pred = s[:, None, None] * np.einsum('bij,nj->bni', R, allS) + t[:, None, :]
    # (B,Ns,Nt,3) may be large; chunk it
    scores = np.zeros(len(idx), int)
    chunk = 64
    for st in range(0, len(idx), chunk):
        ed = min(len(idx), st + chunk)
        dmat = np.linalg.norm(allT[None, None, :, :] -
                              pred[st:ed, :, None, :], axis=3)
        dmat[:, ~uok] = 1e9
        scores[st:ed] = (dmat.min(2) < thr_use).sum(1)
    order = np.argsort(-scores)
    keep_top = min(len(order), 160)
    cand_hyps = []
    seen_pose = []
    for oi in order[:keep_top]:
        Tm = np.eye(4)
        Tm[:3, :3] = R[oi] * s[oi]
        Tm[:3, 3] = t[oi]
        # skip near-duplicate triple poses before expensive refinement
        dup = False
        for q in seen_pose[-40:]:
            if (abs(s[oi] - q[0]) / max(q[0], 1e-9) < 0.03 and
                    np.linalg.norm(R[oi] - q[1]) < 0.05 and
                    np.linalg.norm(t[oi] - q[2]) < 0.05):
                dup = True
                break
        if dup:
            continue
        seen_pose.append((float(s[oi]), R[oi], t[oi]))
        h = refine_hypothesis(Tm, CS, CT, assigns, uok, thr=thr_use,
                              dir_thr=cfg['dir_thr'], maps_by_pair=maps_by_pair)
        out['n_hyps_refined'] += 1
        if h is None:
            continue
        # score: inlier count with tiebreakers; h['assigns'] is the frozen
        # per-pair mapping chosen under this hypothesis' R
        h['score'] = float(h['n']) - 0.5 * float(np.median(h['d'])) \
            - 0.002 * float(np.mean(h['dir']))
        h['median_d'] = float(np.median(h['d']))
        h['mean_dir_deg'] = float(np.mean(h['dir']))
        cand_hyps.append(h)
        out['n_hyp_candidates'] = len(cand_hyps)
        if len(cand_hyps) >= 48:
            break

    # NMS by (s,R,t) keeping distinct modes
    cand_hyps.sort(key=lambda h: -h['score'])
    kept = []
    for h in cand_hyps:
        dup = False
        for q in kept:
            if (abs(h['s'] - q['s']) / max(q['s'], 1e-9) < 0.08 and
                    np.linalg.norm(h['R'] - q['R']) < 0.15 and
                    np.linalg.norm(h['T'][:3, 3] - q['T'][:3, 3]) < 0.15):
                dup = True
                break
        if not dup:
            kept.append(h)
        if len(kept) >= cfg['max_hypotheses']:
            break
    out['hypotheses'] = kept
    out['maps_by_pair'] = maps_by_pair
    out['assigns'] = assigns
    out['U'] = U
    out['uok'] = uok
    out['time_s'] = time.time() - t0
    return out


def invert_similarity(T: np.ndarray) -> np.ndarray:
    from experiments.freereg_biedge.self_pose import decompose_similarity
    s, R, t = decompose_similarity(T)
    out = np.eye(4)
    out[:3, :3] = (1.0 / max(s, 1e-12)) * R.T
    out[:3, 3] = -(1.0 / max(s, 1e-12)) * (R.T @ t)
    return out


def reverse_hypotheses(hyps: List[Dict], CS, CT, cfg: Dict = None) -> List[Dict]:
    """Convert depth-major hypotheses (matched CT->CS) into source->target."""
    out = []
    for h in hyps:
        pairs = [(int(s), int(t)) for (t, s) in h['inl']]
        T = invert_similarity(h['T'])
        h2 = dict(h)
        h2['T'] = T
        h2['inl'] = pairs
        h2['s'] = 1.0 / max(float(h['s']), 1e-12)
        h2['pairs_direction'] = 'depth_to_rgb'
        # recompute residuals under inverted pose for consistency
        s_inv = h2['s']
        Rm = T[:3, :3] / max(s_inv, 1e-12)
        tt = T[:3, 3]
        dlist, drlist = [], []
        for si, tj in pairs:
            xs = CS[si]['x']; xt = CT[tj]['x']
            pred = s_inv * (Rm @ xs) + tt
            dlist.append(float(np.linalg.norm(pred - xt)))
            # find assignment in original direction (CT->CS) and invert
            # h['inl'] stored (t_orig, s_orig) where orig source=CT, target=CS
        h2['d'] = dlist
        h2['median_d'] = float(np.median(dlist)) if dlist else 999.0
        # keep original dir residual (symmetric)
        h2['mean_dir_deg'] = float(h.get('mean_dir_deg', 0.0))
        h2['n'] = len(pairs)
        h2['score'] = float(h.get('score', len(pairs)))
        out.append(h2)
    return out


def pose_similarity(T):
    from experiments.freereg_biedge.self_pose import decompose_similarity
    return decompose_similarity(T)
