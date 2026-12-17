"""P0-3: scale multi-peak estimation + training-free global pose hypotheses.

No GT is used in the method.  Scale is estimated BEFORE any cross-view warp
from unguided compatible structural correspondences (pairwise distance ratios).
Multi-peak distribution is retained (no forced single mode).  Pose hypotheses
are generated from raw structure compatibility graph + Umeyama/RANSAC (fixed
budget), with scale constrained to a peak interval; A-arm is only a parallel
proposer in later pipelines.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from experiments.freereg_edgecorner import e0c_edge_corner_2x2 as EM


def compat_scale(cs, ct, cs2, ct2, ang_tol=25.0):
    """Scale- and rotation-invariant pair compatibility (NO ds/dt~1 assumption).

    Uses angles between the connecting vector and incident edge directions.
    """
    ds = float(np.linalg.norm(cs['x'] - cs2['x']))
    dt = float(np.linalg.norm(ct['x'] - ct2['x']))
    if ds < 0.15 or dt < 0.15:
        return False, 0.0
    fs = EM.frame_angles(cs, cs2)
    ft = EM.frame_angles(ct, ct2)
    if fs and ft:
        m = min(len(fs), len(ft))
        ad = float(np.mean(np.abs(np.asarray(fs[:m]) - np.asarray(ft[:m]))))
        if ad > ang_tol:
            return False, 0.0
    else:
        ad = 15.0
    sc = float(np.exp(-(ad / 20.0) ** 2))
    return True, sc


def _compat_new(cs, ct, cs2, ct2, angle_tol=25.0):
    return compat_scale(cs, ct, cs2, ct2, ang_tol=angle_tol)


def pairwise_scale_samples(CS, CT, topk=10, max_cost=0.85,
                           angle_tol=25.0, min_dist=0.2):
    """Distance-ratio samples from unguided compatible structural correspondences."""
    pairs = EM.cand_pairs(CS, CT, topk=topk, max_cost=max_cost)
    ratios, weights = [], []
    for a in range(len(pairs)):
        sa, ta, ca = pairs[a]
        for b in range(a + 1, len(pairs)):
            sb, tb, cb = pairs[b]
            if sa == sb or ta == tb:
                continue
            ok, sc = _compat_new(CS[sa], CT[ta], CS[sb], CT[tb], angle_tol)
            if not ok:
                continue
            ds = float(np.linalg.norm(CS[sa]['x'] - CS[sb]['x']))
            dt = float(np.linalg.norm(CT[ta]['x'] - CT[tb]['x']))
            if ds < min_dist or dt < min_dist:
                continue
            ratios.append(ds / dt)
            weights.append(float(sc * np.exp(-0.5 * (ca + cb))))
    return np.asarray(ratios), np.asarray(weights), pairs


def scale_peaks(CS, CT, topk=10, max_cost=0.85, lo=0.3, hi=2.5,
                bins=110, smooth_sigma=1.6, min_prominence=0.07,
                angle_tol=25.0):
    """Weighted multi-peak scale distribution (ratios D_s-distance / D_t-distance)."""
    ratios, wts, pairs = pairwise_scale_samples(CS, CT, topk, max_cost,
                                                angle_tol=angle_tol)
    out = dict(n_samples=int(len(ratios)), n_candidates=len(pairs), peaks=[])
    if len(ratios) < 5 or wts.sum() <= 0:
        return out
    edges = np.linspace(lo, hi, bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    hist, _ = np.histogram(ratios, bins=edges, weights=wts)
    dens = gaussian_filter1d(hist, sigma=smooth_sigma)
    if dens.max() <= 0:
        return out
    pk, props = find_peaks(dens, prominence=min_prominence * dens.max(),
                           distance=max(2, bins // 30))
    pk = list(int(v) for v in pk)
    proms = [float(v) for v in props.get('prominences', np.ones(len(pk)))]
    # find_peaks does not detect endpoint maxima.  Add a genuine one-sided
    # endpoint peak when dens is larger at the range boundary than at its
    # neighbour and exceeds the prominence floor (strong boundary mode must
    # not be hidden by a weaker interior peak).
    for jj, nb in ((0, 1), (bins - 1, bins - 2)):
        if dens[jj] > dens[nb] and dens[jj] >= min_prominence * dens.max():
            if jj not in pk:
                pk.append(jj); proms.append(float(dens[jj]))
    if len(pk) == 0:
        pk = [int(np.argmax(dens))]; proms = [float(dens.max())]
    pk = np.array(pk)
    order = np.argsort(-dens[pk])
    peaks = []
    used_centers = []
    for idx in order:
        j = int(pk[idx])
        c0 = float(centers[j])
        if any(abs(c0 - uc) / max(uc, 1e-9) < 0.08 for uc in used_centers):
            continue
        used_centers.append(c0)
        bw = max(2, int(round(2 * smooth_sigma)))
        j0, j1 = max(0, j - bw), min(len(ratios), 0)  # placeholder
        # weighted mean/std of samples near this bin (+-bw bins)
        lo_v, hi_v = edges[max(0, j - bw)], edges[min(len(edges) - 1, j + bw + 1)]
        sel = (ratios >= lo_v) & (ratios <= hi_v)
        if sel.sum() == 0:
            continue
        ww = wts[sel]
        wm = float(np.sum(ratios[sel] * ww) / max(ww.sum(), 1e-9))
        ws = float(np.sqrt(np.sum(ww * (ratios[sel] - wm) ** 2) / max(ww.sum(), 1e-9)))
        peaks.append(dict(center=wm, sigma=ws,
                          support=float(ww.sum()),
                          rel_height=float(dens[j] / max(dens.max(), 1e-9)),
                          prominence=float(proms[idx])))
        if len(peaks) >= 5:
            break
    peaks.sort(key=lambda p: -p['support'])
    for p in peaks:
        p['rel_support'] = p['support'] / max(sum(q['support'] for q in peaks), 1e-9)
    out.update(peaks=peaks, ratios=ratios, weights=wts, centers=centers, dens=dens)
    return out


def _sample_triple_pairs(CS, CT, pairs, compat_fn, rng, iters=3000,
                         scale_peaks_list=None, scale_tol=0.22):
    """Collect compatible candidate triples using sparse compat graph."""
    m = len(pairs)
    partners = [[] for _ in range(m)]
    for a in range(m):
        sa, ta, _ = pairs[a]
        for b in range(a + 1, m):
            sb, tb, _ = pairs[b]
            if sa == sb or ta == tb:
                continue
            ok, sc = compat_fn(CS[sa], CT[ta], CS[sb], CT[tb])
            if not ok:
                continue
            # optional scale-peak compatibility of the pair distance ratio
            if scale_peaks_list:
                ds = float(np.linalg.norm(CS[sa]['x'] - CS[sb]['x']))
                dt = float(np.linalg.norm(CT[ta]['x'] - CT[tb]['x']))
                if dt > 0.2:
                    r = ds / dt
                    if not any(abs(r - p['center']) <= scale_tol * p['center'] +
                               p['sigma'] for p in scale_peaks_list):
                        continue
            partners[a].append((sc, b)); partners[b].append((sc, a))
    K = 12
    partners = [[b for _, b in sorted(pl, reverse=True)[:K]] for pl in partners]
    triples = []
    for _ in range(iters):
        u = rng.randint(m)
        if len(partners[u]) < 2:
            continue
        v = partners[u][rng.randint(len(partners[u]))]
        inter = [w for w in partners[u] if w in set(partners[v])]
        if not inter:
            continue
        w = inter[rng.randint(len(inter))]
        sel = [pairs[u], pairs[v], pairs[w]]
        if len({s for s, _, _ in sel}) < 3 or len({t for _, t, _ in sel}) < 3:
            continue
        triples.append(sel)
    return triples


def global_hypotheses(CS, CT, peak_info=None, topk=10, max_cost=0.85,
                      iters=3000, thr=0.15, seed=0, max_hypotheses=6):
    """Generate top-K pose+scale hypotheses from raw structural compatibility.

    Method uses no GT; scale comes from unguided ratio peaks and is refined by
    Umeyama on compatible triples constrained to a peak interval.
    """
    if peak_info is None or not peak_info.get('peaks'):
        peak_info = scale_peaks(CS, CT, topk=topk, max_cost=max_cost)
    peaks = peak_info.get('peaks', [])
    pairs = peak_info.get('pairs')
    if pairs is None:
        pairs = EM.cand_pairs(CS, CT, topk=topk, max_cost=max_cost)
    if len(pairs) < 3:
        return []
    rng = np.random.RandomState(seed)
    triples = _sample_triple_pairs(CS, CT, pairs, _compat_new, rng,
                                   iters=iters, scale_peaks_list=peaks if peaks else None)
    if not triples:
        triples = [[pairs[i] for i in rng.choice(len(pairs), 3, replace=False)]
                   for _ in range(min(300, max(1, len(pairs))))]
    allS = np.stack([c['x'] for c in CS])
    allT = np.stack([c['x'] for c in CT])
    # unary gate matrix same as EM
    uok = np.zeros((len(CS), len(CT)), bool)
    for s in range(len(CS)):
        for j in range(len(CT)):
            uok[s, j] = EM.unary_cost(CS[s], CT[j]) <= max_cost
    hyps = []
    for sel in triples:
        A = np.stack([CS[s]['x'] for s, _, _ in sel])
        B = np.stack([CT[t]['x'] for _, t, _ in sel])
        if np.linalg.matrix_rank(A - A.mean(0), tol=1e-6) < 2:
            continue
        R, t, s = EM.kabsch_points, None, None  # placeholder
        from experiments.freereg_biedge.baseline_fixes import umeyama_points
        R, t, s = umeyama_points(A, B, estimate_scale=True)
        if s <= 0:
            continue
        # peaks store ratio r = ds/dt (source size / target size);
        # Umeyama s = dt/ds, so compare 1/s with peak centers
        if peaks and s > 0:
            r_est = 1.0 / s
            ok_s = any((abs(r_est - p['center']) <= 3 * max(p['sigma'], 0.04 * p['center'])
                        or abs(r_est - p['center']) <= 0.18 * p['center']) for p in peaks)
            if not ok_s:
                continue
        # inlier scoring in target metric metres: target = s R x + t.
        # Do NOT divide by s: the physical gate must be identical across scale
        # hypotheses.
        pred = s * (allS @ R.T) + t
        d = np.linalg.norm(allT[None, :, :] - pred[:, None, :], axis=2)
        d[~uok] = 1e9
        order = np.dstack(np.unravel_index(np.argsort(d, axis=None), d.shape))[0]
        used_s, used_t = set(), set()
        inl = []
        for si, tj in order:
            if d[si, tj] >= thr:
                break
            if si in used_s or tj in used_t:
                continue
            used_s.add(int(si)); used_t.add(int(tj)); inl.append((int(si), int(tj)))
        if len(inl) < 3:
            continue
        # refine similarity on inliers (up to 3 iters).  A failed refinement
        # must never export the new pose with stale inliers/score.
        scale_ok = True
        for _ in range(3):
            A1 = np.stack([CS[a]['x'] for a, _ in inl])
            B1 = np.stack([CT[b]['x'] for _, b in inl])
            R, t, s = umeyama_points(A1, B1, estimate_scale=True)
            if s <= 0:
                scale_ok = False; break
            if peaks:
                r_est2 = 1.0 / s
                ok_s2 = any((abs(r_est2 - p['center']) <= 3 * max(p['sigma'], 0.04 * p['center'])
                             or abs(r_est2 - p['center']) <= 0.18 * p['center']) for p in peaks)
                if not ok_s2:
                    scale_ok = False; break
            pred = s * (allS @ R.T) + t
            d = np.linalg.norm(allT[None, :, :] - pred[:, None, :], axis=2)
            d[~uok] = 1e9
            order = np.dstack(np.unravel_index(np.argsort(d, axis=None), d.shape))[0]
            used_s, used_t, new_inl = set(), set(), []
            for si, tj in order:
                if d[si, tj] >= thr:
                    break
                if si in used_s or tj in used_t:
                    continue
                used_s.add(int(si)); used_t.add(int(tj)); new_inl.append((int(si), int(tj)))
            if len(new_inl) < 3:
                # reject this hypothesis; do not export a pose whose current
                # inlier set is below the minimum
                scale_ok = False
                break
            inl = new_inl
        if not scale_ok:
            continue
        # recompute inliers/score from the FINAL pose (never trust stale lists)
        pred = s * (allS @ R.T) + t
        d = np.linalg.norm(allT[None, :, :] - pred[:, None, :], axis=2)
        d[~uok] = 1e9
        order = np.dstack(np.unravel_index(np.argsort(d, axis=None), d.shape))[0]
        used_s, used_t, inl_final = set(), set(), []
        for si, tj in order:
            if d[si, tj] >= thr:
                break
            if si in used_s or tj in used_t:
                continue
            used_s.add(int(si)); used_t.add(int(tj)); inl_final.append((int(si), int(tj)))
        if len(inl_final) < 3:
            continue
        if peaks:
            r_est2 = 1.0 / s
            ok_s2 = any((abs(r_est2 - p['center']) <= 3 * max(p['sigma'], 0.04 * p['center'])
                         or abs(r_est2 - p['center']) <= 0.18 * p['center']) for p in peaks)
            if not ok_s2:
                continue
        inl = inl_final
        Tmat = np.eye(4)
        Tmat[:3, :3] = R * s
        Tmat[:3, 3] = t
        hyps.append(dict(R=R, t=t, s=float(s), n=len(inl), inl=inl,
                         T=Tmat, score=float(len(inl))))
    if not hyps:
        return []
    # dedup/non-max suppression by similarity of (R,t,s); keep top distinct modes
    hyps.sort(key=lambda h: -h['score'])
    kept = []
    for h in hyps:
        dup = False
        for q in kept:
            if (h['n'] <= q['n'] + 1 and
                abs(h['s'] - q['s']) / max(q['s'], 1e-9) < 0.08 and
                np.linalg.norm(h['R'] - q['R']) < 0.15 and
                np.linalg.norm(h['t'] - q['t']) < 0.15):
                dup = True; break
        if not dup:
            kept.append(h)
        if len(kept) >= max_hypotheses:
            break
    return kept


def synthetic_scale_pose_test(seed=0, s_true=0.72, n_corners=18):
    """Synthetic structural-corner test: known R,t,s; GT only for evaluation."""
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    t_true = np.array([0.4, -0.2, 1.1])
    # corner positions on a box / structure ~2-3m
    A = rng.uniform([-1.2, -1.0, 1.2], [1.2, 1.0, 3.0], size=(n_corners, 3))
    B = s_true * (A @ Q.T) + t_true + rng.normal(scale=0.01, size=A.shape)
    CS, CT = [], []
    # each corner: type C-C, 90deg incidence, 2 orthogonal dirs (rotated consistently)
    base_dirs = [np.array([1, 0, 0.]), np.array([0, 1, 0.]),
                 np.array([0, 0, 1.])]
    for i in range(n_corners):
        k = i % 3
        d1 = base_dirs[k]; d2 = base_dirs[(k + 1) % 3]
        # unique structural signature per corner (unary discrimination)
        ang_deg = 35.0 + 2.5 * i
        dih_deg = 40.0 + 2.0 * i
        ds = [d1.tolist(), d2.tolist()]
        dt = [(Q @ d1).tolist(), (Q @ d2).tolist()]
        CS.append(dict(x=A[i], types=['C', 'C'], angles=[ang_deg], dihedrals=[dih_deg],
                       degree=2, sup=1.0, dirs=ds, edge_ids=[i, i + 100]))
        CT.append(dict(x=B[i], types=['C', 'C'], angles=[ang_deg], dihedrals=[dih_deg],
                       degree=2, sup=1.0, dirs=dt, edge_ids=[i, i + 100]))
    pk = scale_peaks(CS, CT, topk=10, max_cost=1.0)
    hyps = global_hypotheses(CS, CT, pk, topk=10, max_cost=1.0, iters=1500, seed=seed)
    out = dict(true_scale_target_over_source=s_true, true_ratio_ds_over_dt=1.0/s_true,
               n_peaks=len(pk.get('peaks', [])),
               peaks=[round(p['center'], 3) for p in pk.get('peaks', [])],
               n_hypotheses=len(hyps))
    if hyps:
        h = hyps[0]
        Rg = np.eye(4); Rg[:3, :3] = Q; Rg[:3, 3] = t_true
        # Evaluate the ACTUAL exported T (similarity matrix with sR block),
        # not a manually stripped pure R (that masked the eval bug).
        Ts = h['T']
        from experiments.freereg_biedge.eval_protocol import pose_metrics
        m = pose_metrics(Rg, Ts)
        out.update(best_scale=h['s'], scale_err=abs(h['s'] - s_true),
                   rre_deg=m['rre'], rte_m=m['rte'], n_inlier=h['n'],
                   exported_T_is_similarity=True)
    return out


def synthetic_bimodal_scale_test(seed=1, scales=(0.70, 1.45), n_each=10):
    """Two disjoint structure groups with different scale ratios; tests that the
    estimator retains multiple peaks instead of collapsing to one mode."""
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    t = np.array([0.3, -0.1, 1.0])
    CS, CT = [], []
    base_dirs = [np.array([1, 0, 0.]), np.array([0, 1, 0.]), np.array([0, 0, 1.])]
    for gi, s in enumerate(scales):
        A = rng.uniform([-1.2, -1.0, 1.2], [1.2, 1.0, 3.0], size=(n_each, 3))
        B = s * (A @ Q.T) + t + rng.normal(scale=0.01, size=A.shape)
        for i in range(n_each):
            k = i % 3
            d1, d2 = base_dirs[k], base_dirs[(k + 1) % 3]
            ang = 20.0 + 2.0 * i + 30.0 * gi   # group/corner-unique unary signature
            dih = 25.0 + 2.0 * i + 30.0 * gi
            CS.append(dict(x=A[i], types=['C', 'C'], angles=[ang], dihedrals=[dih],
                           degree=2, sup=1.0, dirs=[d1.tolist(), d2.tolist()],
                           edge_ids=[gi * 100 + i, gi * 100 + i + 50]))
            CT.append(dict(x=B[i], types=['C', 'C'], angles=[ang], dihedrals=[dih],
                           degree=2, sup=1.0,
                           dirs=[(Q @ d1).tolist(), (Q @ d2).tolist()],
                           edge_ids=[gi * 100 + i, gi * 100 + i + 50]))
    pk = scale_peaks(CS, CT, topk=10, max_cost=1.0)
    return dict(true_ratios=[1.0 / s for s in scales],
                peaks=[round(p['center'], 3) for p in pk.get('peaks', [])],
                n_peaks=len(pk.get('peaks', [])))
