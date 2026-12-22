"""Structural-prior multi-start proposal for SwapView-TF (D4/D5-independent).

Motivation: blind uniform multi-start DE over SO(3)xR^3 did not visit any RR=1
point in 645k evaluated poses (dev56) because the correct basin is very small.
Here input structural fields generate rotation hypotheses (soft normal
distribution alignment via continuous SO(3) gradient ascent from fixed random
starts) and translation hypotheses (normal-conditioned 3D structural density
cross-correlation via zero-extended FFT; fixed continuous-diversity peak
selection).  Candidates are scored/refined only with the already-corrected
fixed source-view proxy.  No training, no GT at inference, no hard data-threshold
classification, no RoMa / FreeReg branch caches.
"""
from __future__ import annotations
import time
import numpy as np
from scipy import ndimage as ndi
from scipy.signal import fftconvolve
from scipy.spatial.transform import Rotation as Rot

from experiments.freereg_swapview.fixed_field_proposal import FixedSourceViewObjective

# frozen proposal constants (unit/physical fixed; no per-dataset tuning)
N_ROT_STARTS = 64
NORMAL_SAMPLES = 200
NORMAL_KAPPA = 10.0
NORMAL_MAXITER = 60
NORMAL_SEED = 0
CORR_VOXEL = 0.10          # m
CORR_SMOOTH = 0.8          # voxels
CORR_NORMAL_W = 2.0
CORR_PEAKS = 8
CORR_DIVERSITY_SCALE = 0.10  # m, continuous soft diversity length scale
CORR_FFT_PAD_MIN = 4       # voxels, >= 3*CORR_SMOOTH; explicit zero extension
CORR_TRANS_BOUND = 2.0     # m, initial FFT search and local refine box
INIT_TOP_PROXY = 16
INIT_TOP_CORR = 8
REFINE_ROT_STEPS = (0.15, 0.075, 0.0375, 0.01875, 0.009)
REFINE_TRANS_STEPS = (0.20, 0.10, 0.05, 0.025, 0.0125)
REFINE_ITERS = 2
SCORE_CHUNK = 12
POOL_N = 13
POOL_REFINED = 5
POOL_INIT_PROXY = 4
POOL_INIT_CORR = 4
META_VERSION = 'structural_prior_v2_fixed'


def splat3(P, w, mn, h, shape):
    """Trilinear splat of weighted points into a 3D histogram."""
    if len(P) == 0:
        return np.zeros(shape, np.float64)
    gx = (P - mn) / h
    x0 = np.floor(gx).astype(np.int64); fx = gx - x0
    out = np.zeros(shape, np.float64)
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                xi = x0[:, 0] + dx; yi = x0[:, 1] + dy; zi = x0[:, 2] + dz
                wx = fx[:, 0] if dx else 1.0 - fx[:, 0]
                wy = fx[:, 1] if dy else 1.0 - fx[:, 1]
                wz = fx[:, 2] if dz else 1.0 - fx[:, 2]
                m = ((xi >= 0) & (xi < shape[0]) & (yi >= 0) & (yi < shape[1]) &
                     (zi >= 0) & (zi < shape[2]))
                if m.any():
                    idx = xi[m] * shape[1] * shape[2] + yi[m] * shape[2] + zi[m]
                    out += np.bincount(idx, weights=(w * wx * wy * wz)[m],
                                       minlength=int(np.prod(shape))).reshape(shape)
    return out


def _sample_normal_units(N, M, rng):
    """Uniform sample of unit normals over finite non-zero coarse normals."""
    N = np.asarray(N, float)
    n = np.linalg.norm(N, axis=1)
    ok = np.isfinite(n) & (n > 0) & np.isfinite(N).all(axis=1)
    if not ok.any():
        return np.zeros((0, 3)), np.zeros(0)
    Q = N[ok] / n[ok, None]
    k = min(int(M), len(Q))
    ii = rng.choice(len(Q), k, replace=False)  # uniform, no norm weighting
    return Q[ii], n[ok][ii]


def normal_prior_rotations(Ns, Nt, n_starts=N_ROT_STARTS, M=NORMAL_SAMPLES,
                           kappa=NORMAL_KAPPA, maxiter=NORMAL_MAXITER,
                           seed=NORMAL_SEED, optimize=True, rng_mode='legacy'):
    """Soft normal-distribution rotation hypotheses via gradient ascent on SO(3).
    Kernel K(R)=sum exp(kappa*((R n_s).n_t)^2 - 1) (undirected/plane-compatible).
    Fixed uniform SO(3) random starts; no data threshold, no GT.
    optimize=False returns the same random starts without ascent (ablation).

    rng_mode:
      'legacy'      : one RandomState(seed) consumed sequentially by source
                      sample, target sample, then rotation starts (historical
                      exact path; changing point counts changes later draws).
      'independent' : three separate RandomState(seed) streams for source
                      sample, target sample and rotation starts; rotation starts
                      are identical across input representations.
    """
    if rng_mode == 'legacy':
        rng = np.random.RandomState(int(seed))
        rng_s = rng_t = rng_r = rng
    elif rng_mode == 'independent':
        rng_s = np.random.RandomState(int(seed))
        rng_t = np.random.RandomState(int(seed))
        rng_r = np.random.RandomState(int(seed))
    else:
        raise ValueError('unknown rng_mode: %r' % (rng_mode,))
    As, _ = _sample_normal_units(np.asarray(Ns, float), M, rng_s)
    At, _ = _sample_normal_units(np.asarray(Nt, float), M, rng_t)
    if len(As) == 0 or len(At) == 0:
        return []
    outs = []
    for si in range(int(n_starts)):
        R0 = Rot.random(random_state=rng_r).as_matrix()
        R = R0
        def _Jg(Rm):
            a = As @ Rm.T
            dot = a @ At.T
            K = np.exp(kappa * (dot * dot - 1.0))
            J = float(K.sum())
            g = (np.cross(a, (K * dot) @ At) * (2.0 * kappa)).sum(0)
            return J, g
        J, g = _Jg(R)
        if optimize:
            step = 0.10
            for _ in range(int(maxiter)):
                gn = np.linalg.norm(g)
                if gn < 1e-8:
                    break
                R2 = Rot.from_rotvec(g / gn * step).as_matrix() @ R
                J2, g2 = _Jg(R2)
                if J2 > J:
                    R, J, g = R2, J2, g2
                    step = min(step * 1.15, 0.5)
                else:
                    step *= 0.5
                    if step < 1e-4:
                        break
            J, _ = _Jg(R)
        outs.append(dict(seed=int(si), R=R, R_init=R0, J=float(J)))
    return outs


def select_diverse_peaks(ts, vals, n_peaks, scale=CORR_DIVERSITY_SCALE):
    """Continuous soft-diversity greedy selection (no hard distance rejection).
    adj_i = raw_i / (1 + sum_j exp(-||t_i - t_j||^2 / (2 scale^2)))
    for already selected peaks j.  Fixed n_peaks budget; returns indices."""
    ts = np.asarray(ts, float)
    vals = np.asarray(vals, float)
    if len(vals) == 0:
        return np.zeros(0, dtype=np.int64)
    m = min(int(n_peaks), len(vals))
    pen = np.ones(len(vals), float)
    used = np.zeros(len(vals), bool)
    chosen = []
    for _ in range(m):
        adj = np.where(vals >= 0, vals / pen, vals * pen)
        adj = np.where(used, -np.inf, adj)
        j = int(np.argmax(adj))
        if not np.isfinite(adj[j]):
            break
        chosen.append(j)
        used[j] = True
        d2 = ((ts - ts[j]) ** 2).sum(axis=1)
        pen += np.exp(-d2 / (2.0 * float(scale) ** 2))
    return np.asarray(chosen, dtype=np.int64)


def correlation_peaks(R, Xs, wsn, Ns, Xt, wtn, Nt,
                      h=CORR_VOXEL, sigma=CORR_SMOOTH, normal_w=CORR_NORMAL_W,
                      n_peaks=CORR_PEAKS, diversity_scale=CORR_DIVERSITY_SCALE,
                      trans_bound=CORR_TRANS_BOUND):
    """Normal-conditioned 3D density cross-correlation top translation peaks.
    C(t)=corr(rho_s,rho_t)+normal_w*sum_k corr(rho_s*n_s,k, rho_t*n_t,k).
    Signals are trilinear-splatted inside an explicitly padded union bounding
    box and Gaussian-smoothed with zero boundary (zero-extension convention).
    The FFT lag search is restricted to t in [-trans_bound, trans_bound]^3
    before peak selection; top peaks are chosen with continuous soft diversity.
    Returns (peak_scores, translations)."""
    Y = np.asarray(Xs, float) @ np.asarray(R, float).T
    NY = np.asarray(Ns, float) @ np.asarray(R, float).T
    Xt = np.asarray(Xt, float)
    if len(Y) == 0 or len(Xt) == 0:
        return np.zeros(0), np.zeros((0, 3))
    pad_vox = max(CORR_FFT_PAD_MIN, int(np.ceil(3.0 * float(sigma))))
    mn = np.minimum(Y.min(0), Xt.min(0)) - pad_vox * h
    mx = np.maximum(Y.max(0), Xt.max(0)) + pad_vox * h
    shape = np.maximum(np.ceil((mx - mn) / h).astype(int), 4)
    def smooth(a):
        return ndi.gaussian_filter(a, sigma, mode='constant', cval=0.0)
    Fs = smooth(splat3(Y, wsn, mn, h, shape))
    Ft = smooth(splat3(Xt, wtn, mn, h, shape))
    conv = fftconvolve(Fs, Ft[::-1, ::-1, ::-1], mode='full')
    if normal_w:
        for k in range(3):
            As = smooth(splat3(Y, wsn * NY[:, k], mn, h, shape))
            At = smooth(splat3(Xt, wtn * Nt[:, k], mn, h, shape))
            conv = conv + normal_w * fftconvolve(As, At[::-1, ::-1, ::-1], mode='full')
    # conv index k <-> translation t = ((shape-1) - k) * h (source->target)
    flat_conv = conv.ravel()
    kk = np.indices(conv.shape).reshape(3, -1)  # [3, N]
    t_all = ((np.asarray(shape, float)[:, None] - 1.0) - kk) * h
    if trans_bound is not None:
        tb = float(trans_bound)
        valid = np.all((t_all >= -tb - 1e-9) & (t_all <= tb + 1e-9), axis=0)
        vidx = np.flatnonzero(valid)
    else:
        vidx = np.arange(flat_conv.size)
    if len(vidx) == 0:
        return np.zeros(0), np.zeros((0, 3))
    take = min(int(6000), len(vidx))
    vv = flat_conv[vidx]
    if take < len(vidx):
        part = np.argpartition(vv, -take)[-take:]
        order = part[np.argsort(vv[part])[::-1]]
    else:
        order = np.argsort(vv)[::-1]
    top_idx = vidx[order]
    cand_t = t_all[:, top_idx].T
    cand_v = flat_conv[top_idx]
    sel = select_diverse_peaks(cand_t, cand_v, n_peaks, scale=diversity_scale)
    return cand_v[sel], cand_t[sel]


def score_chunked(obj, X, chunk=SCORE_CHUNK):
    X = np.asarray(X, float)
    if len(X) == 0:
        return np.zeros(0)
    out = []
    for st in range(0, len(X), int(chunk)):
        out.append(obj.score_x_batch(X[st:st + int(chunk)]))
    return np.concatenate(out)


def _clip_trans(x, trans_bound):
    if trans_bound is None:
        return x
    x = np.asarray(x, float).copy()
    x[3:6] = np.clip(x[3:6], -float(trans_bound), float(trans_bound))
    return x


def pattern_refine(obj, x0, rot_steps=REFINE_ROT_STEPS,
                   trans_steps=REFINE_TRANS_STEPS, iters=REFINE_ITERS,
                   record=False, trans_bound=CORR_TRANS_BOUND):
    x = np.asarray(x0, float).copy()
    x = _clip_trans(x, trans_bound)
    best = float(score_chunked(obj, x[None])[0])
    n_eval = 1
    traj = [dict(x=x.copy(), score=best)] if record else None
    for sr, st in zip(rot_steps, trans_steps):
        for _ in range(int(iters)):
            Xs = []
            for ax in range(3):
                for s in (1.0, -1.0):
                    xx = x.copy(); xx[ax] += s * sr; Xs.append(xx)
            for ax in range(3, 6):
                for s in (1.0, -1.0):
                    xx = x.copy(); xx[ax] += s * st; Xs.append(xx)
            Xs = np.array([_clip_trans(xx, trans_bound) for xx in Xs])
            ss = score_chunked(obj, Xs)
            n_eval += len(Xs)
            bi = int(np.argmax(ss))
            if ss[bi] > best + 1e-12:
                best = float(ss[bi]); x = Xs[bi]
                if record:
                    for k in range(len(Xs)):
                        traj.append(dict(x=Xs[k].copy(), score=float(ss[k])))
            else:
                if record:
                    for k in range(len(Xs)):
                        traj.append(dict(x=Xs[k].copy(), score=float(ss[k])))
                break
    return x, best, traj, int(n_eval)


POSE_KEY_DECIMALS = 12


def pose_key(x):
    """Canonical exact-pose key: sign-canonical unit quaternion + translation,
    represented at fixed 12-decimal precision (numeric representation only)."""
    x = np.asarray(x, float)
    q = Rot.from_rotvec(x[:3]).as_quat().copy()  # x,y,z,w
    if len(q) == 4:
        if abs(q[3]) > 1e-9:
            if q[3] < 0:
                q = -q
        else:
            for c in q[:3]:
                if abs(c) > 1e-12:
                    if c < 0:
                        q = -q
                    break
    q = np.round(q, POSE_KEY_DECIMALS)
    t = np.round(x[3:6], POSE_KEY_DECIMALS)
    return (np.asarray(q, float).tobytes(), np.asarray(t, float).tobytes())


def _proposal_source_points(data):
    fs = data['feat_s']; vc = fs['vc']
    Xs = fs['X'][vc].astype(float)
    Ns = fs['N'][vc].astype(float)
    ws = data['E_s'][vc].astype(float)
    return Xs, Ns, ws


def propose_structural_prior(obj, data, record_trajectory=False, *,
                             rotation_opt=True, translation_prior='corr',
                             rng_mode='legacy'):
    """Full structural-prior proposal generator for one pair.
    Returns initial/refined candidates, selected pool (quota 5/4/4) and
    provenance/timing.  Defaults are the frozen main method; keyword switches
    exist only for pre-registered mechanism ablations."""
    timing = dict(normal_prior_s=0.0, fft_corr_s=0.0,
                  init_proxy_s=0.0, refine_s=0.0)
    Xs, Ns_raw, ws = _proposal_source_points(data)
    nrm_s = np.linalg.norm(Ns_raw, axis=1, keepdims=True)
    Ns = Ns_raw / np.maximum(nrm_s, 1e-9)
    Xt = data['X_t'].astype(float); Nt_raw = data['N_t'].astype(float)
    nrm_t = np.linalg.norm(Nt_raw, axis=1, keepdims=True)
    Nt = Nt_raw / np.maximum(nrm_t, 1e-9)
    wt = data['w_t'].astype(float)
    # rotation hypotheses: uniform normal prior
    t0 = time.perf_counter()
    rots = normal_prior_rotations(Ns, Nt, optimize=bool(rotation_opt),
                                  rng_mode=str(rng_mode))
    timing['normal_prior_s'] = float(time.perf_counter() - t0)
    # translation hypotheses: correlation peaks per rotation
    wsn = ws / max(float(ws.sum()), 1e-12) if ws.sum() > 1e-12 else np.ones(len(ws)) / max(len(ws), 1)
    wtn = wt / max(float(wt.sum()), 1e-12) if wt.sum() > 1e-12 else np.ones(len(wt)) / max(len(wt), 1)
    init_x = []; init_corr = []; init_rot = []; init_peak = []
    t0 = time.perf_counter()
    if translation_prior == 'corr':
        for r in rots:
            tp = time.perf_counter()
            vals, peaks = correlation_peaks(r['R'], Xs, wsn, Ns, Xt, wtn, Nt)
            timing['fft_corr_s'] += float(time.perf_counter() - tp)
            rv = Rot.from_matrix(r['R']).as_rotvec()
            for j, t in enumerate(peaks):
                init_x.append(np.r_[rv, t]); init_corr.append(float(vals[j]))
                init_rot.append(int(r['seed'])); init_peak.append(int(j))
    elif translation_prior == 'random':
        # Ablation: same 8 translations per rotation drawn fixed-random in box.
        rng = np.random.RandomState(int(NORMAL_SEED) + 101)
        for r in rots:
            rv = Rot.from_matrix(r['R']).as_rotvec()
            for j in range(int(CORR_PEAKS)):
                t = rng.uniform(-CORR_TRANS_BOUND, CORR_TRANS_BOUND, size=3)
                init_x.append(np.r_[rv, t]); init_corr.append(0.0)
                init_rot.append(int(r['seed'])); init_peak.append(int(j))
    else:
        raise ValueError('unknown translation_prior: %r' % (translation_prior,))
    timing['fft_corr_s'] += 0.0
    init_x = np.asarray(init_x, float) if init_x else np.zeros((0, 6))
    init_corr = np.asarray(init_corr, float)
    t0 = time.perf_counter()
    if len(init_x):
        init_proxy = score_chunked(obj, init_x)
    else:
        init_proxy = np.zeros(0)
    timing['init_proxy_s'] = float(time.perf_counter() - t0)
    # refinement starts: fixed union of top proxy and top correlation (canonical-pose unique)
    order_proxy = np.argsort(-init_proxy)[:int(INIT_TOP_PROXY)] if len(init_x) else np.zeros(0, int)
    order_corr = np.argsort(-init_corr)[:int(INIT_TOP_CORR)] if len(init_x) else np.zeros(0, int)
    starts = []; seen_starts = set()
    for i in list(order_proxy) + list(order_corr):
        i = int(i)
        key = pose_key(init_x[i])
        if key not in seen_starts:
            seen_starts.add(key); starts.append(i)
    refined = []; refine_traj = []; refine_start_indices = []
    refine_eval_total = 0
    t0 = time.perf_counter()
    for i in starts:
        xr, sr, tr, ne = pattern_refine(obj, init_x[i], record=record_trajectory,
                                        trans_bound=CORR_TRANS_BOUND)
        refine_eval_total += int(ne)
        refine_start_indices.append(int(i))
        refined.append(dict(x=xr, score=float(sr), start_index=int(i),
                            start_proxy=float(init_proxy[i]),
                            start_corr=float(init_corr[i]),
                            start_rot=int(init_rot[i]), start_peak=int(init_peak[i])))
        if record_trajectory:
            refine_traj.append(tr)
    timing['refine_s'] = float(time.perf_counter() - t0)
    # candidate pool: fixed quotas (refined 5, initial proxy 4, initial corr 4)
    # Fill each quota by scanning the complete ranking and adding only
    # canonical-pose-unique pose not already in the pool.
    pool = []; pool_keys = set()
    pool_counts = dict(refined=0, init_proxy=0, init_corr=0)
    def add_cand(x, score, kind, extra, group):
        pk = pose_key(x)
        if pk in pool_keys:
            return False
        pool_keys.add(pk)
        pool.append(dict(x=np.asarray(x, float), score=float(score),
                         kind=kind, group=group, **extra))
        pool_counts[group] += 1
        return True
    ref_sorted = sorted(refined, key=lambda z: -z['score'])
    for c in ref_sorted:
        if pool_counts['refined'] >= int(POOL_REFINED):
            break
        add_cand(c['x'], c['score'], 'refined', dict(start_index=int(c['start_index']),
                 start_rot=int(c['start_rot']), start_peak=int(c['start_peak']),
                 init_proxy=float(c['start_proxy']), init_corr=float(c['start_corr'])),
                 'refined')
    for ii in np.argsort(-init_proxy) if len(init_x) else []:
        if pool_counts['init_proxy'] >= int(POOL_INIT_PROXY) or len(pool) >= int(POOL_N):
            break
        i = int(ii)
        add_cand(init_x[i], init_proxy[i], 'init_proxy',
                 dict(index=i, rot_seed=int(init_rot[i]), peak=int(init_peak[i]),
                      init_corr=float(init_corr[i])), 'init_proxy')
    for ii in np.argsort(-init_corr) if len(init_x) else []:
        if pool_counts['init_corr'] >= int(POOL_INIT_CORR) or len(pool) >= int(POOL_N):
            break
        i = int(ii)
        add_cand(init_x[i], init_proxy[i], 'init_corr',
                 dict(index=i, rot_seed=int(init_rot[i]), peak=int(init_peak[i]),
                      init_corr=float(init_corr[i])), 'init_corr')
    def to_T(x):
        return obj.x_to_T(np.asarray(x, float)[None])[0].tolist()
    for rank, c in enumerate(pool):
        c['rank'] = rank; c['T'] = to_T(c['x'])
        del c['x']
    refined_all = [dict(T=to_T(c['x']), score=float(c['score']),
                        start_index=int(c['start_index']), start_rot=int(c['start_rot']),
                        start_peak=int(c['start_peak']), start_proxy=float(c['start_proxy']),
                        start_corr=float(c['start_corr'])) for c in refined]
    out = dict(candidates=pool, refined_candidates=refined_all,
               n_init=int(len(init_x)), n_starts=int(len(starts)),
               n_eval=dict(initial=int(len(init_x)), refine=int(refine_eval_total),
                           total=int(len(init_x) + refine_eval_total)),
               timing=timing,
               pool_counts=pool_counts,
               init_x=init_x.tolist() if record_trajectory else None,
               init_proxy=init_proxy.tolist() if record_trajectory else None,
               init_corr=init_corr.tolist() if record_trajectory else None,
               init_rot=init_rot if record_trajectory else None,
               init_peak=init_peak if record_trajectory else None,
               refine_start_indices=refine_start_indices if record_trajectory else None,
               refine_traj=refine_traj if record_trajectory else None,
               meta=dict(version=META_VERSION, n_rot_starts=N_ROT_STARTS,
                         normal_samples=NORMAL_SAMPLES, normal_kappa=NORMAL_KAPPA,
                         normal_maxiter=NORMAL_MAXITER, normal_seed=NORMAL_SEED,
                         normal_uniform_sample=True, rotation_opt=bool(rotation_opt),
                         translation_prior=translation_prior,
                         rng_mode=str(rng_mode),
                         normal_rng_streams=('legacy_single_sequential'
                                             if rng_mode == 'legacy' else
                                             'independent_source_target_rotation'),
                         normal_stream_seeds=dict(source=int(NORMAL_SEED),
                                                  target=int(NORMAL_SEED),
                                                  rotation=int(NORMAL_SEED)),
                         corr_voxel=CORR_VOXEL, corr_smooth=CORR_SMOOTH,
                         corr_normal_w=CORR_NORMAL_W, corr_peaks=CORR_PEAKS,
                         corr_diversity_scale=CORR_DIVERSITY_SCALE,
                         corr_fft_zero_pad_vox=max(CORR_FFT_PAD_MIN, int(np.ceil(3.0 * CORR_SMOOTH))),
                         corr_trans_bound=CORR_TRANS_BOUND,
                         pose_key_decimals=POSE_KEY_DECIMALS,
                         init_top_proxy=INIT_TOP_PROXY, init_top_corr=INIT_TOP_CORR,
                         refine_rot_steps=list(REFINE_ROT_STEPS),
                         refine_trans_steps=list(REFINE_TRANS_STEPS),
                         refine_iters=REFINE_ITERS, pool_n=POOL_N,
                         pool_quota=dict(refined=POOL_REFINED,
                                         init_proxy=POOL_INIT_PROXY,
                                         init_corr=POOL_INIT_CORR)))
    return out


if __name__ == '__main__':
    print('structural_prior_proposal')
