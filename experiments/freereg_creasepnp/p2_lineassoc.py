"""P2b: target-crease -> source-line association by projection + RANSAC.

The point-match is only used to get the coarse pose B.  For each finite target
crease, project its 3D segment into the source image, then find the source
plane-boundary line that agrees in direction and is closest to the projection.
This replaces "nearest source edge to the matched pixel", which the first P2
run showed is almost always the wrong edge (n_orient=1-2 out of 60-70).

Arms: A / B / C0 (fixed line identity) / C_res (re-associate) / C_sup
(bilateral patch support).  D (fixed pixels, point-line residual) is in
p2_arms.py; this script focuses on the line-to-line identity question.
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, '.')
from experiments.freereg_creasepnp import common as C  # noqa: E402

ROOT = Path('.').resolve()
OUT = ROOT / 'output/freereg_creasepnp'
CACHE = ROOT / 'output/matchanything/strict_holdout_cache_roma.pkl'
CFG = json.loads((ROOT / 'experiments/freereg_roma_fuse/tuned_config.json').read_text())


def project(T_ts, X, K=C.K_S):
    rv, tv = C.rv_t_from_T(T_ts)
    pred, _ = cv2.projectPoints(np.asarray(X, float), rv, tv, K, None)
    return pred.reshape(-1, 2)


def line_dist(l, uv):
    return l[0] * uv[:, 0] + l[1] * uv[:, 1] + l[2]


def fit_2d_line(P):
    c = P.mean(0)
    _, _, vt = np.linalg.svd(P - c, full_matrices=False)
    d = vt[0]
    n = np.array([-d[1], d[0]])
    return np.array([n[0], n[1], -n @ c]), d


def ransac_source_line(cand_uv, d_proj, thr=2.0, iters=300, rng=None):
    """Find a line in cand_uv whose direction agrees with d_proj (mod pi)."""
    if len(cand_uv) < 20:
        return None, 0, 0.0
    rng = rng or np.random.default_rng(0)
    best = (-1, None)
    for _ in range(iters):
        i, j = rng.choice(len(cand_uv), 2, replace=False)
        p, q = cand_uv[i], cand_uv[j]
        d = q - p
        n = np.linalg.norm(d)
        if n < 5:
            continue
        d /= n
        if abs(d @ d_proj) < np.cos(np.radians(20)):
            continue
        l = np.array([-d[1], d[0], d[1] * p[0] - d[0] * p[1]])
        inl = np.abs(line_dist(l, cand_uv)) < thr
        if inl.sum() > best[0]:
            best = (int(inl.sum()), l, inl)
    if best[0] < 30 or best[1] is None:
        return None, 0, 0.0, None
    l, inl = best[1], best[2]
    l2, d2 = fit_2d_line(cand_uv[inl])
    # orient l2 so its direction agrees with d_proj
    if abs(d2 @ d_proj) < np.cos(np.radians(20)):
        return None, 0, 0.0, None
    inl2 = np.abs(line_dist(l2, cand_uv)) < thr
    rms = float(np.sqrt(np.mean(line_dist(l2, cand_uv[inl2]) ** 2)))
    return l2, int(inl2.sum()), rms, inl2


def source_line_for_crease(T_ts, c, mask, K=C.K_S, r_search=45.0,
                           n_samples=24, min_support=30, margin_frac=0.15,
                           min_proj_span=20.0):
    ts = np.linspace(c['t_min'], c['t_max'], n_samples)
    Y = c['Y0'][None, :] + ts[:, None] * c['d'][None, :]
    uv = project(T_ts, Y, K)
    H, W = mask.shape
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    if inside.sum() < 8:
        return None
    uv = uv[inside]
    l_proj, d_proj = fit_2d_line(uv)
    t_proj = uv @ d_proj
    t_lo, t_hi = float(t_proj.min()), float(t_proj.max())
    if t_hi - t_lo < min_proj_span:
        return None
    marg = margin_frac * (t_hi - t_lo)
    ys, xs = np.nonzero(mask)
    P = np.stack([xs, ys], 1).astype(float)
    dist = np.abs(line_dist(l_proj, P))
    near = dist < r_search
    t_c = P @ d_proj
    # FINITE interval: only edge pixels within the projected segment (+margin)
    cand = P[near & (t_c >= t_lo - marg) & (t_c <= t_hi + marg)]
    if len(cand) < min_support:
        return None
    l_src, ninl, rms, inl = ransac_source_line(cand, d_proj)
    if l_src is None:
        return None
    d_line = np.array([-l_src[1], l_src[0]])
    t_in = cand[inl] @ d_line
    span = float(t_in.max() - t_in.min()) if inl.sum() >= 2 else 0.0
    # the fitted line must span a meaningful part of the projected segment
    if span < 0.5 * (t_hi - t_lo):
        return None
    return dict(line=l_src, support=ninl, rms=rms, d_proj=d_proj, l_proj=l_proj,
                span=span, inl=inl, cand=cand, uv_in=cand[inl])


def optimize_creases(T0_ts, terms, loss='huber', f_scale=2.0, max_nfev=150, K=C.K_S):
    """terms: list of (Y1, Y2, l_src)."""
    if len(terms) < 4:
        return T0_ts
    X = np.vstack([np.vstack([Y1, Y2]) for (Y1, Y2, _) in terms])
    L = np.vstack([np.vstack([l, l]) for (_, _, l) in terms])
    rv0, tv0 = C.rv_t_from_T(T0_ts)
    p0 = np.r_[rv0, tv0]

    def fun(p):
        T = C.T_from_rv_t(p[:3], p[3:])
        uv = project(T, X, K)
        return L[:, 0] * uv[:, 0] + L[:, 1] * uv[:, 1] + L[:, 2]

    r = least_squares(fun, p0, loss=loss, f_scale=f_scale, max_nfev=max_nfev)
    return C.T_from_rv_t(r.x[:3], r.x[3:])


def source_line_side_labels(l_src, uv_in, Ls, off=2.0, n_pos=5, half_len=8.0):
    """Labels on the two sides of the actually selected source line."""
    n = np.array([l_src[0], l_src[1]])
    d = np.array([-l_src[1], l_src[0]])
    c = uv_in.mean(0)
    labelsA, labelsB = [], []
    for t in np.linspace(-half_len, half_len, n_pos):
        p = c + t * d
        for s, bucket in ((off, labelsA), (-off, labelsB)):
            q = np.round(p + s * n).astype(int)
            if 0 <= q[1] < Ls.shape[0] and 0 <= q[0] < Ls.shape[1]:
                l = int(Ls[q[1], q[0]])
                if l >= 0:
                    bucket.append(l)
    def mode(x):
        return max(set(x), key=x.count) if x else -1
    return mode(labelsA), mode(labelsB)


def bilateral_ok(T_ts, c, Ls, Ns, K=C.K_S, min_frac=0.5, ang_thr=30.0,
                 side_labels=None):
    """Bind the target side patches to the source line's actual side labels."""
    R = T_ts[:3, :3]
    H, W = Ls.shape
    out = {}
    for tag, hold, n_t in (('a', c['hold_a'], c['n_a']),
                           ('b', c['hold_b'], c['n_b'])):
        if len(hold) == 0:
            out[tag] = (0.0, 0.0); continue
        uv = project(T_ts, hold, K)
        ins = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
        uv = uv[ins]
        if len(uv) == 0:
            out[tag] = (0.0, 0.0); continue
        lab = Ls[uv[:, 1].astype(int), uv[:, 0].astype(int)]
        good = lab >= 0
        if good.sum() == 0:
            out[tag] = (0.0, 0.0); continue
        n_src = Ns[lab[good]] @ (R @ n_t)
        frac = float(np.mean(n_src >= np.cos(np.radians(ang_thr))))
        on_side = 0.0
        if side_labels is not None:
            ok = np.isin(lab[good], [l for l in side_labels if l >= 0])
            on_side = float(np.mean(ok))
        out[tag] = (frac, on_side)
    if side_labels is not None:
        # both sides must be on the selected line's two side patches
        ok = (out['a'][0] >= min_frac and out['b'][0] >= min_frac and
              out['a'][1] >= min_frac and out['b'][1] >= min_frac)
    else:
        ok = min(out['a'][0], out['b'][0]) >= min_frac
    return ok, out


def run_one(e, use_bilateral=True, src_scale=1):
    scene, src, tgt = e['pair']
    A = C.load_assets(scene, src, tgt)
    # A arm
    p = dict(CFG['roma'])
    from experiments.freereg_fuse2match.fuse import fuse_solve
    T_st, _ = fuse_solve(e['su'], e['tu'], e['tx'], e['u0'], e['u1'], e['Xma'],
                         e['conf'], e['K'], thresh=20.0, iters=p['iters'],
                         seed=p['seed'], weighted=True, stages=(10.0, 5.0),
                         bonus=p['bonus'], penalty=p['penalty'], budget=p['budget'],
                         r_src=p['r_src'], r_tgt=p['r_tgt'],
                         support_gamma=p['support_gamma'], weighted_refine=p['weighted_refine'])
    T_A = None if T_st is None else np.linalg.inv(T_st)
    # B arm
    conf = np.asarray(e['conf'], float); m = conf >= 0.1
    uv = np.vstack([np.asarray(e['su'], float), np.asarray(e['u0'], float)[m]])
    X = np.vstack([np.asarray(e['tx'], float), np.asarray(e['Xma'], float)[m]])
    T_B = C.pnp_unified(uv, X, C.K_S, thresh=10.0, iters=5000, seed=0)
    # source structure + target creases
    K = C.K_S.copy()
    if src_scale > 1:
        K[:2, :] /= float(src_scale); K[2, 2] = 1.0
    zoe = A['zoe'][::src_scale, ::src_scale]
    mask, Ls, Ns, _ = C.source_edge_mask(zoe, K, min_angle=20.0)
    try:
        creases, _ = C.target_creases_full(A['Dt'], C.K_T)
    except Exception:
        creases = []
    # A-based arms: the real deployment starts from the fusion pose A, not the
    # weak control B.  This isolates "structure on top of the actual baseline".
    T_A0 = T_Asup = None
    n_supA = 0
    if T_A is not None:
        termsA = []
        for c in creases:
            r = source_line_for_crease(T_A, c, mask, K=K, r_search=45.0/max(src_scale,1))
            if r is not None:
                termsA.append((c['Y0'] + c['t_min'] * c['d'],
                               c['Y0'] + c['t_max'] * c['d'], r['line']))
        T_A0 = optimize_creases(T_A, termsA, K=K) if len(termsA) >= 4 else None
        termsAs = []
        for c in creases:
            r = source_line_for_crease(T_A, c, mask, K=K, r_search=45.0/max(src_scale,1))
            if r is None:
                continue
            sa, sb = source_line_side_labels(r['line'], r['uv_in'], Ls)
            okk, _ = bilateral_ok(T_A, c, Ls, Ns, K=K, side_labels=(sa, sb))
            if not okk:
                continue
            n_supA += 1
            termsAs.append((c['Y0'] + c['t_min'] * c['d'],
                            c['Y0'] + c['t_max'] * c['d'], r['line']))
        T_Asup = optimize_creases(T_A, termsAs, K=K) if len(termsAs) >= 4 else T_A
    # C0: fixed target crease -> source line associations under B
    terms0, assoc0 = [], []
    if T_B is not None:
        for c in creases:
            r = source_line_for_crease(T_B, c, mask, K=K, r_search=45.0/max(src_scale,1))
            if r is None:
                continue
            terms0.append((c['Y0'] + c['t_min'] * c['d'],
                           c['Y0'] + c['t_max'] * c['d'], r['line']))
            assoc0.append(dict(support=r['support'], rms=r['rms'], span=r['span']))
    T_C0 = optimize_creases(T_B, terms0, K=K) if len(terms0) >= 4 else None
    # C_res: re-associate under the current pose
    T_Cres = T_C0
    if T_C0 is not None:
        for _ in range(2):
            terms = []
            for c in creases:
                r = source_line_for_crease(T_Cres, c, mask, K=K, r_search=45.0/max(src_scale,1))
                if r is not None:
                    terms.append((c['Y0'] + c['t_min'] * c['d'],
                                  c['Y0'] + c['t_max'] * c['d'], r['line']))
            if len(terms) < 4:
                break
            T_Cres = optimize_creases(T_Cres, terms, K=K)
    # C_sup: bilateral patch support at B, then solve
    T_Csup = None
    n_sup = 0
    if T_B is not None and use_bilateral:
        terms = []
        for c in creases:
            r = source_line_for_crease(T_B, c, mask, K=K, r_search=45.0/max(src_scale,1))
            if r is None:
                continue
            sa, sb = source_line_side_labels(r['line'], r['uv_in'], Ls)
            okk, fracs = bilateral_ok(T_B, c, Ls, Ns, K=K, side_labels=(sa, sb))
            if not okk:
                continue
            n_sup += 1
            terms.append((c['Y0'] + c['t_min'] * c['d'],
                          c['Y0'] + c['t_max'] * c['d'], r['line']))
        T_Csup = optimize_creases(T_B, terms, K=K) if len(terms) >= 4 else T_B
    res = dict(pair=[scene, src, tgt], n_creases=len(creases),
               n_assoc=len(terms0), n_sup=int(n_sup), n_supA=int(n_supA),
               assoc=[dict(support=a['support'], rms=round(a['rms'], 2),
                           span=round(a['span'], 1)) for a in assoc0[:10]])
    for name, T_ts in (('A', T_A), ('B', T_B), ('A0', T_A0), ('A_sup', T_Asup),
                       ('C0', T_C0), ('C_res', T_Cres), ('C_sup', T_Csup)):
        if T_ts is None:
            res[name] = None; continue
        rre, rte = C.pose_err(e['gt'], np.linalg.inv(T_ts))
        res[name] = dict(rre=float(rre), rte=float(rte),
                         rr=bool(rre < e['rr'][0] and rte < e['rr'][1]))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', default='p2_lineassoc.json')
    ap.add_argument('--src-scale', type=int, default=1)
    ap.add_argument('--scenes', default='')
    args = ap.parse_args()
    data = pickle.load(open(CACHE, 'rb'))['scannet']
    if args.scenes:
        keep = set(args.scenes.split(','))
        data = [e for e in data if e['pair'][0] in keep]
    if args.limit:
        data = data[:args.limit]
    rows = []
    for e in data:
        try:
            r = run_one(e, src_scale=args.src_scale)
        except Exception as ex:  # noqa: BLE001
            print('ERR', e['pair'], repr(ex), flush=True)
            r = dict(pair=e['pair'], error=repr(ex))
        rows.append(r)
        print(json.dumps({k: r.get(k) for k in ('pair', 'n_creases', 'n_assoc', 'n_sup', 'n_supA',
                                                'A', 'B', 'A0', 'A_sup', 'C0', 'C_res', 'C_sup')}), flush=True)
    json.dump(rows, open(OUT / args.out, 'w'), indent=1)
    print('saved', OUT / args.out)


if __name__ == '__main__':
    main()
