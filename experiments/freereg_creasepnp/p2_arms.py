"""P2: A/B/C0/C_res/C_sup/D causal pilot on the frozen holdout cache.

A       frozen fusion (the P1 solver, exact tuned config)
B       same proposal table (FR + RoMa union) -> one EPnP-RANSAC + LM, no structure
D       B + fixed source pixels, point-line residual (source line fixed)
C0      B + point-line PnL, fixed crease identity, no re-association
C_res   C0 + re-association, accept by line residual
C_sup   C0 + re-association, accept by bilateral patch support

All arms share the same proposal table, source pixels, target points, K and
optimizer budget.  GT is used only in pose_err at the end.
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
from experiments.freereg_fuse2match.fuse import fuse_solve  # noqa: E402

ROOT = Path('.').resolve()
OUT = ROOT / 'output/freereg_creasepnp'
OUT.mkdir(parents=True, exist_ok=True)
CACHE = ROOT / 'output/matchanything/strict_holdout_cache_roma.pkl'
CFG = json.loads((ROOT / 'experiments/freereg_roma_fuse/tuned_config.json').read_text())


def T_ts_of_arm_A(e):
    p = dict(CFG['roma'])
    T_st, _ = fuse_solve(
        e['su'], e['tu'], e['tx'], e['u0'], e['u1'], e['Xma'], e['conf'], e['K'],
        thresh=20.0, iters=p['iters'], seed=p['seed'], weighted=True,
        stages=(10.0, 5.0), bonus=p['bonus'], penalty=p['penalty'],
        budget=p['budget'], r_src=p['r_src'], r_tgt=p['r_tgt'],
        support_gamma=p['support_gamma'], weighted_refine=p['weighted_refine'])
    return None if T_st is None else np.linalg.inv(T_st)


def project_with(T_ts, X, K=C.K_S):
    rv, tv = C.rv_t_from_T(T_ts)
    pred, _ = cv2.projectPoints(np.asarray(X, float), rv, tv, K, None)
    return pred.reshape(-1, 2)


def line_residual(T_ts, X, lines, K=C.K_S):
    uv = project_with(T_ts, X, K)
    return lines[:, 0] * uv[:, 0] + lines[:, 1] * uv[:, 1] + lines[:, 2]


def optimize_lines(T0_ts, X, lines, loss='huber', f_scale=2.0, max_nfev=120):
    rv0, tv0 = C.rv_t_from_T(T0_ts)
    p0 = np.r_[rv0, tv0]

    def fun(p):
        T = C.T_from_rv_t(p[:3], p[3:])
        return line_residual(T, X, lines)

    try:
        r = least_squares(fun, p0, loss=loss, f_scale=f_scale, max_nfev=max_nfev)
    except Exception:
        return T0_ts
    return C.T_from_rv_t(r.x[:3], r.x[3:])


def source_lines_for(uv, mask, r=12):
    lines, ok, ang, rms = C.local_lines(uv, mask, r=r)
    return lines, ok, ang, rms


def target_creases_for(Dt):
    try:
        cr, _ = C.target_creases_full(Dt, C.K_T)
    except Exception:
        cr = []
    return cr


def bilateral_support(T_ts, crease, Ls, Ns, K=C.K_S, min_frac=0.5, ang_thr=30.0):
    """Project the two side holdout sets; require normal agreement with the
    source plane label under the current pose.  Both sides must pass."""
    R = T_ts[:3, :3]
    H, W = Ls.shape
    out = {}
    for side, hold, n_t in (('a', crease['hold_a'], crease['n_a']),
                            ('b', crease['hold_b'], crease['n_b'])):
        if len(hold) == 0:
            out[side] = 0.0
            continue
        uv = project_with(T_ts, hold, K)
        inside = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
        uv = uv[inside]
        if len(uv) == 0:
            out[side] = 0.0
            continue
        lab = Ls[uv[:, 1].astype(int), uv[:, 0].astype(int)]
        good = lab >= 0
        if good.sum() == 0:
            out[side] = 0.0
            continue
        n_src = Ns[lab[good]] @ (R @ n_t)
        frac = float(np.mean(n_src >= np.cos(np.radians(ang_thr))))
        out[side] = frac
    return (out['a'] >= min_frac) and (out['b'] >= min_frac), out


def build_line_terms(uv, X, lines, ok, creases, crease_idx, K=C.K_S):
    """Deduplicate by crease; return (X1, X2, line) per crease."""
    X1, X2, L = [], [], []
    seen = set()
    for i in np.nonzero(ok)[0]:
        k = int(crease_idx[i])
        if k < 0 or k in seen:
            continue
        seen.add(k)
        c = creases[k]
        X1.append(c['Y0'] + c['t_min'] * c['d'])
        X2.append(c['Y0'] + c['t_max'] * c['d'])
        L.append(lines[i])
    if not X1:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3))
    return np.asarray(X1), np.asarray(X2), np.asarray(L)


def run_one(e, use_bilateral=True):
    scene, src, tgt = e['pair']
    A = C.load_assets(scene, src, tgt)
    # ---- proposal table: FR + RoMa union, conf >= 0.1 (same as A's MA threshold)
    conf = np.asarray(e['conf'], float)
    m = conf >= 0.1
    uv = np.vstack([np.asarray(e['su'], float), np.asarray(e['u0'], float)[m]])
    X = np.vstack([np.asarray(e['tx'], float), np.asarray(e['Xma'], float)[m]])
    # ---- A
    T_A = T_ts_of_arm_A(e)
    # ---- B
    T_B = C.pnp_unified(uv, X, C.K_S, thresh=10.0, iters=5000, seed=0)
    # ---- source lines
    mask, Ls, Ns, _ = C.source_edge_mask(A['zoe'], C.K_S, min_angle=20.0)
    lines, lok, lang, lrms = source_lines_for(uv, mask, r=12)
    lok = lok & (lrms < 2.0)
    # ---- target creases
    creases = target_creases_for(A['Dt'])
    cidx, cdist = C.assoc_creates(X, creases, r_line=0.08)
    # ---- D: fixed pixels, point-line residual
    T_D = None
    if T_B is not None and lok.sum() >= 6:
        T_D = optimize_lines(T_B, X[lok], lines[lok])
    # ---- C0/C_res/C_sup
    # Local line terms: one match per crease, endpoints bracketing the match,
    # and a direction gate (projected target line vs source line, mod pi).
    def line_terms(T_ts, cidx_use, support=False, T_sup=None, ang_thr=20.0):
        best = {}
        for i in np.nonzero(lok & (cidx_use >= 0))[0]:
            k = int(cidx_use[i])
            d = float(cdist[i])
            if k not in best or d < best[k][0]:
                best[k] = (d, i)
        X1, X2, L, ks = [], [], [], []
        for k, (_, i) in best.items():
            c = creases[k]
            t_m = float((X[i] - c['Y0']) @ c['d'])
            t1 = max(c['t_min'], t_m - 0.20)
            t2 = min(c['t_max'], t_m + 0.20)
            if t2 - t1 < 0.05:
                continue
            Y1 = c['Y0'] + t1 * c['d']
            Y2 = c['Y0'] + t2 * c['d']
            p1 = project_with(T_ts, Y1[None])[0]
            p2 = project_with(T_ts, Y2[None])[0]
            dp = p2 - p1
            n = np.linalg.norm(dp)
            if n < 1e-6:
                continue
            dp /= n
            ds = np.array([-lines[i, 1], lines[i, 0]])
            if abs(float(ds @ dp)) < np.cos(np.radians(ang_thr)):
                continue
            if support:
                okk, _ = bilateral_support(T_sup, c, Ls, Ns)
                if not okk:
                    continue
            X1.append(Y1); X2.append(Y2); L.append(lines[i]); ks.append(k)
        if not X1:
            return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3)), []
        return np.asarray(X1), np.asarray(X2), np.asarray(L), ks

    T_C0 = T_Cres = T_Csup = None
    diag = dict(n_assoc=int((cidx >= 0).sum()), n_orient=0, n_sup=0)
    if T_B is not None and len(creases):
        X1, X2, L, ks = line_terms(T_B, cidx)
        diag['n_orient'] = len(ks)
        if len(X1) >= 4:
            T_C0 = optimize_lines(T_B, np.vstack([X1, X2]), np.vstack([L, L]))
            T_Cres = T_C0
            cidx_cur = cidx.copy()
            for _ in range(2):
                cidx_cur, cdist = C.assoc_creates(X, creases, r_line=0.08)
                X1, X2, L, ks = line_terms(T_Cres, cidx_cur)
                if len(X1) < 4:
                    break
                T_Cres = optimize_lines(T_Cres, np.vstack([X1, X2]), np.vstack([L, L]))
            if use_bilateral:
                X1, X2, L, ks = line_terms(T_B, cidx, support=True, T_sup=T_B)
                diag['n_sup'] = len(ks)
                T_Csup = optimize_lines(T_B, np.vstack([X1, X2]), np.vstack([L, L])) \
                    if len(X1) >= 4 else T_B
            else:
                T_Csup = T_Cres
    res = dict(pair=[scene, src, tgt], n_uv=len(uv), n_lines=int(lok.sum()),
               n_creases=len(creases), **diag)
    for name, T_ts in (('A', T_A), ('B', T_B), ('D', T_D),
                       ('C0', T_C0), ('C_res', T_Cres), ('C_sup', T_Csup)):
        if T_ts is None:
            res[name] = None
            continue
        T_st = np.linalg.inv(T_ts)
        rre, rte = C.pose_err(e['gt'], T_st)
        res[name] = dict(rre=float(rre), rte=float(rte),
                         rr=bool(rre < e['rr'][0] and rte < e['rr'][1]))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', default='p2_arms.json')
    args = ap.parse_args()
    data = pickle.load(open(CACHE, 'rb'))['scannet']
    if args.limit:
        data = data[:args.limit]
    rows = []
    for e in data:
        try:
            r = run_one(e)
        except Exception as ex:  # noqa: BLE001
            print('ERR', e['pair'], repr(ex), flush=True)
            r = dict(pair=e['pair'], error=repr(ex))
        rows.append(r)
        print(json.dumps({k: r.get(k) for k in ('pair', 'n_lines', 'n_creases', 'n_assoc', 'n_orient', 'n_sup',
                                                'A', 'B', 'D', 'C0', 'C_res', 'C_sup')}), flush=True)
    json.dump(rows, open(OUT / args.out, 'w'), indent=1)
    print('saved', OUT / args.out)


if __name__ == '__main__':
    main()
