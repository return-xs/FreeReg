"""Fixed source-view structural-field projection objective + D4-independent global
proposal search for SwapView-TF.

Corrected per 2026-12-19 review:
- target structural 3D coordinates use the original target-cloud point Q[pid_t]
  (the raster backprojection is kept separately as provenance/diagnostic);
- raw z-buffer winner selection is deterministic (pixel, z, id order);
- no hard in-grid indicator: zero-extended bilinear splat defines continuous
  deposited support; source fields use masked normalized bilinear interpolation;
- each channel uses its own continuous support fraction; normal channel has no
  0.5 baseline (directed mean dot); explicit continuous camera-side/facing
  visibility factors; fixed log-depth variance damping tau=0.1;
- trajectory recording + quota-per-run candidate retention.

No training, no GT at inference, no RoMa/FreeReg branch/cache, no hard
threshold classification in the proposal objective.  The scene/camera frame
contract remains the existing K=585 convention; RGB/depth camera-chain P0 is
not claimed closed here.
"""
from __future__ import annotations
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial.transform import Rotation as Rot

from experiments.freereg_swapview.swapview_common import (
    edge_field, render_raw_depth_ids, _blur, centered_dice_from_maps,
)

STRIDE = 4
RADIUS = 2
SIGMA = 2.0
CONF_RATIO = 3.5
TRANS_BOUND = 2.0
FRONT_EPS = 0.05     # m, smooth camera half-space gate
TAU_LOG_DEPTH = 0.10  # log-depth variance damping scale (fixed regularizer)
NORMAL_EPS = 0.01     # smooth normal normalization / cancellation regularizer


def _gate(rho, use_support=True):
    if not use_support:
        return np.ones_like(rho)
    return np.clip(rho, 0.0, 1.0)


class FixedSourceViewObjective:
    """Continuous fixed source-view projection score for T_s2t (source->target).

    Precomputed fixed source fields: continuous edge field E_s, normals N_s,
    log depth log D_s and validity masks on the coarse grid.
    Precomputed target structural points: original target-cloud coordinates X_t,
    edge weights w_t, normals N_t, original cloud IDs pid_t.

    For candidate T_s2t:
      T_c2i = inv(T_s2t) maps target structural points/normals into source camera.
      Bilinear zero-extension splatting of w_eff into coarse grid -> E_pre;
      centered soft Dice against blurred E_s -> edge channel.
      Masked normalized bilinear sampling of source N_s/logD_s at projected points
      -> directed normal agreement and weighted log-depth Pearson correlation.
      Each channel is gated by its own continuous support mass fraction rho_ch.
      score = edge_term + depth_term + normal_term (or pre-registered ablation).
    """

    def __init__(self, E_s, N_s, D_s_coarse, vc_s, X_t, w_t, N_t, pid_t,
                 K, H, W, stride=STRIDE, sigma=SIGMA, mode='full',
                 front_eps=FRONT_EPS, tau_log=TAU_LOG_DEPTH, use_facing=True):
        self.mode = str(mode)
        self.K = np.asarray(K, np.float64)
        self.H = int(H); self.W = int(W)
        self.stride = int(stride); self.sigma = float(sigma)
        self.nH = (self.H + self.stride - 1) // self.stride
        self.nW = (self.W + self.stride - 1) // self.stride
        self._n = self.nH * self.nW
        self.front_eps = float(front_eps)
        self.tau_log = float(tau_log)
        self.use_facing = bool(use_facing)

        self.E_s = np.asarray(E_s, np.float64)
        self.N_s = np.asarray(N_s, np.float64)
        self.vc_s = np.clip(np.nan_to_num(np.asarray(vc_s, np.float64), nan=0.0,
                                          posinf=0.0, neginf=0.0), 0.0, 1.0)
        dsc = np.asarray(D_s_coarse, np.float64)
        self.logD_s = np.where(dsc > 1e-6, np.log(np.maximum(dsc, 1e-6)), 0.0)
        self.vd_s = self.vc_s * (dsc > 1e-6).astype(np.float64)
        nrm_s = np.linalg.norm(np.nan_to_num(self.N_s, nan=0.0), axis=-1)
        # continuous normal validity and smooth normalization (no hard gate)
        self.vn_s = self.vc_s * (nrm_s / np.sqrt(nrm_s ** 2 + NORMAL_EPS ** 2))
        self.N_s_unit = self.N_s / np.sqrt(nrm_s[..., None] ** 2 + NORMAL_EPS ** 2)

        self.X_t = np.asarray(X_t, np.float64)
        self.w_t = np.maximum(np.asarray(w_t, np.float64), 0.0)
        self.w_sum = float(self.w_t.sum())
        self.N_t = np.asarray(N_t, np.float64)
        nn = np.linalg.norm(self.N_t, axis=1, keepdims=True)
        self.N_t = self.N_t / np.sqrt(nn ** 2 + NORMAL_EPS ** 2)
        self.pid_t = np.asarray(pid_t, np.int64)

        A = _blur(self.E_s, self.sigma)
        self.A = A
        self.A0 = A - A.mean()
        self.aa = float(np.sum(self.A0 * self.A0))

    # ---------- geometry ----------
    def _project(self, T_s2t):
        T_s2t = np.asarray(T_s2t, np.float64)
        if T_s2t.ndim == 2:
            T_s2t = T_s2t[None]
        M = len(T_s2t)
        Tci = np.linalg.inv(T_s2t)
        Rc = Tci[:, :3, :3]
        tc = Tci[:, :3, 3]
        Xs = np.einsum('mij,nj->mni', Rc, self.X_t) + tc[:, None, :]
        Nts = np.einsum('mij,nj->mni', Rc, self.N_t)
        z = Xs[:, :, 2]
        zsafe = np.maximum(z, 1e-6)
        front = 0.5 * (1.0 + np.tanh(z / max(self.front_eps, 1e-9)))
        u = self.K[0, 0] * Xs[:, :, 0] / zsafe + self.K[0, 2]
        v = self.K[1, 1] * Xs[:, :, 1] / zsafe + self.K[1, 2]
        gx = u / self.stride
        gy = v / self.stride
        w = np.broadcast_to(self.w_t[None, :], (M, len(self.w_t)))
        if self.use_facing:
            rn = np.sqrt(np.maximum(np.sum(Xs * Xs, axis=-1), 1e-12))
            ray = Xs / rn[..., None]
            nts_n = np.linalg.norm(Nts, axis=-1)
            dot_nr = np.sum(Nts * ray, axis=-1) / np.maximum(nts_n, 1e-6)
            facing = 0.5 * (1.0 - np.clip(dot_nr, -1.0, 1.0))
            w_eff = w * front * facing
        else:
            w_eff = w * front
        return T_s2t, Xs, z, Nts, gx, gy, w_eff

    def _bilinear_weights(self, gx, gy):
        x0 = np.floor(gx).astype(np.int64)
        y0 = np.floor(gy).astype(np.int64)
        fx = gx - x0
        fy = gy - y0
        return x0, y0, fx, fy

    def _sample_masked(self, grid, valid, gx, gy):
        """Masked normalized bilinear sample with zero-extension outside grid.
        Returns (value, valid_support_weight) where support is the bilinear
        weight landing on valid source cells (continuous near boundaries)."""
        x0, y0, fx, fy = self._bilinear_weights(gx, gy)
        if grid.ndim == 2:
            out_num = np.zeros_like(gx, dtype=np.float64)
        else:
            out_num = np.zeros(gx.shape + (grid.shape[-1],), np.float64)
        out_den = np.zeros_like(gx, dtype=np.float64)
        for dy, dx, bl in ((0, 0, (1 - fy) * (1 - fx)),
                           (0, 1, (1 - fy) * fx),
                           (1, 0, fy * (1 - fx)),
                           (1, 1, fy * fx)):
            yy = y0 + dy; xx = x0 + dx
            inb = (yy >= 0) & (yy < self.nH) & (xx >= 0) & (xx < self.nW)
            yy_c = np.clip(yy, 0, self.nH - 1)
            xx_c = np.clip(xx, 0, self.nW - 1)
            ww = bl * valid[yy_c, xx_c] * inb
            out_den += ww
            vals = grid[yy_c, xx_c]
            if grid.ndim == 2:
                out_num += ww * np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0)
            else:
                out_num += ww[..., None] * np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0)
        if grid.ndim == 2:
            val = np.where(out_den > 1e-12, out_num / np.maximum(out_den, 1e-12), 0.0)
        else:
            val = np.where(out_den[..., None] > 1e-12,
                           out_num / np.maximum(out_den[..., None], 1e-12), 0.0)
        return val, out_den

    def _splat(self, gx, gy, w_eff):
        M = gx.shape[0]
        x0, y0, fx, fy = self._bilinear_weights(gx, gy)
        out = np.zeros((M, self._n), np.float64)
        midx = np.arange(M)[:, None]
        for dy, dx, bl in ((0, 0, (1 - fy) * (1 - fx)),
                           (0, 1, (1 - fy) * fx),
                           (1, 0, fy * (1 - fx)),
                           (1, 1, fy * fx)):
            yy = y0 + dy; xx = x0 + dx
            m = (yy >= 0) & (yy < self.nH) & (xx >= 0) & (xx < self.nW) & (bl > 0) & (w_eff > 0)
            if not m.any():
                continue
            flat = (midx * self._n + yy * self.nW + xx)[m]
            out += np.bincount(flat, weights=(w_eff * bl)[m],
                               minlength=M * self._n).reshape(M, self._n)
        E = out.reshape(M, self.nH, self.nW)
        deposited = E.sum(axis=(1, 2))
        return E, deposited

    # ---------- score ----------
    def score_components(self, T_s2t):
        T_s2t = np.asarray(T_s2t, np.float64)
        if T_s2t.ndim == 2:
            T_s2t = T_s2t[None]
        M = len(T_s2t)
        _, Xs, z, Nts, gx, gy, w_eff = self._project(T_s2t)
        wsum = max(self.w_sum, 1e-12)
        w_eff_norm = w_eff / wsum
        # ---- edge channel ----
        E_pre, deposited = self._splat(gx, gy, w_eff)
        rho_e = np.clip(deposited / wsum, 0.0, 1.0)
        B = ndi.gaussian_filter(E_pre, sigma=(0.0, self.sigma, self.sigma), mode='nearest')
        B0 = B - B.mean(axis=(1, 2), keepdims=True)
        bb = np.sum(B0 * B0, axis=(1, 2))
        ab = np.sum(B0 * self.A0[None], axis=(1, 2))
        edge_cd = np.zeros(M, np.float64)
        good = (self.aa > 1e-12) & (bb > 1e-12)
        edge_cd[good] = 2.0 * ab[good] / (self.aa + bb[good] + 1e-12)
        edge_cd = np.clip(edge_cd, -1.0, 1.0)
        # ---- masked source normal sample ----
        ns, den_n = self._sample_masked(self.N_s_unit, self.vn_s, gx, gy)
        nn = np.linalg.norm(ns, axis=-1)
        unit_ns = ns / np.sqrt(nn[..., None] ** 2 + NORMAL_EPS ** 2)
        nts_n = np.linalg.norm(Nts, axis=-1)
        dot = np.sum(Nts * unit_ns, axis=-1) / np.sqrt(nts_n ** 2 + NORMAL_EPS ** 2)
        dot = np.clip(dot, -1.0, 1.0)
        wn = w_eff_norm * den_n                       # continuous support, no hard gate
        sw_n = np.sum(wn, axis=1)
        rho_n = np.clip(sw_n, 0.0, 1.0)
        normal_mean = np.sum(wn * dot, axis=1) / (sw_n + 1e-12)
        # ---- masked source log-depth sample ----
        ld, den_d = self._sample_masked(self.logD_s, self.vd_s, gx, gy)
        wd = w_eff_norm * den_d                       # continuous support
        sw_d = np.sum(wd, axis=1)
        rho_d = np.clip(sw_d, 0.0, 1.0)
        a = np.log(np.maximum(z, 1e-9))
        b = ld
        ma = np.sum(wd * a, axis=1) / (sw_d + 1e-12)
        mb = np.sum(wd * b, axis=1) / (sw_d + 1e-12)
        da = a - ma[:, None]; db = b - mb[:, None]
        va = np.sum(wd * da * da, axis=1)
        vb = np.sum(wd * db * db, axis=1)
        cov = np.sum(wd * da * db, axis=1)
        corr = cov / np.sqrt((va + 1e-12) * (vb + 1e-12))
        corr = np.clip(corr, -1.0, 1.0)
        va_n = va / (sw_d + 1e-12)
        vb_n = vb / (sw_d + 1e-12)
        tau2 = self.tau_log ** 2
        damp = (va_n / (va_n + tau2)) * (vb_n / (vb_n + tau2))
        use_sup = (self.mode != 'no_support')
        edge_term = edge_cd * _gate(rho_e, use_sup)
        depth_term = corr * damp * _gate(rho_d, use_sup)
        normal_term = normal_mean * _gate(rho_n, use_sup)
        if self.mode == 'full':
            score = edge_term + depth_term + normal_term
        elif self.mode == 'edge':
            score = edge_term
        elif self.mode == 'depth':
            score = depth_term
        elif self.mode == 'normal':
            score = normal_term
        elif self.mode == 'no_support':
            score = edge_cd + corr * damp + normal_mean
        elif self.mode == 'support_only':
            score = _gate(rho_e, True) + _gate(rho_d, True) + _gate(rho_n, True)
        else:
            raise ValueError('unknown fixed-field mode: ' + str(self.mode))
        return dict(score=score, edge_cd=edge_cd, edge_term=edge_term,
                    depth_corr=corr, depth_damp=damp, depth_term=depth_term,
                    normal_dot=normal_mean, normal_term=normal_term,
                    support_edge=rho_e, support_depth=rho_d, support_normal=rho_n,
                    deposited=deposited)

    def score_batch_T(self, T_s2t):
        return self.score_components(T_s2t)['score']

    def score_T(self, T_s2t):
        return float(self.score_batch_T(np.asarray(T_s2t, np.float64)[None])[0])

    @staticmethod
    def x_to_T(X):
        X = np.asarray(X, np.float64)
        if X.ndim == 1:
            X = X[None]
        R = Rot.from_rotvec(X[:, :3]).as_matrix()
        T = np.tile(np.eye(4), (len(X), 1, 1))
        T[:, :3, :3] = R
        T[:, :3, 3] = X[:, 3:6]
        return T

    def score_x_batch(self, X):
        X = np.asarray(X, np.float64)
        if X.ndim == 1:
            X = X[None]
        return self.score_batch_T(self.x_to_T(X))

    def components_x_batch(self, X):
        X = np.asarray(X, np.float64)
        if X.ndim == 1:
            X = X[None]
        return self.score_components(self.x_to_T(X))


def build_fixed_source_data(Ds, Q, Ks, Kt, H, W, stride=STRIDE, radius=RADIUS,
                            sigma=SIGMA, conf_ratio=CONF_RATIO):
    """Precompute fixed source fields and target structural points + IDs."""
    E_s, feat_s, conf_s, vc_s = edge_field(Ds, Ks, stride=stride, conf_ratio=conf_ratio)
    info_s = dict(valid=vc_s, conf=conf_s, support_frac=float(vc_s.mean()), kind='native_source')
    D_t, supp_t, spacing_t, win_id_t, coll = render_raw_depth_ids(Q, Kt, H, W, radius=radius)
    dist = ndi.distance_transform_edt(~supp_t).astype(np.float32)
    conf_t = np.exp(-0.5 * (dist / max(float(conf_ratio) * float(spacing_t), 1e-6)) ** 2)
    E_t, feat_t, conf_ts, vc_s_t = edge_field(D_t, Kt, stride=stride, conf_map=conf_t)
    vc = feat_t['vc']
    X_raster = feat_t['X'][vc].astype(np.float64)
    wt = E_t[vc].astype(np.float64)
    Nt = feat_t['N'][vc].astype(np.float64)
    ys0 = feat_t['ys0']; xs0 = feat_t['xs0']
    yy_c, xx_c = np.meshgrid(ys0, xs0, indexing='ij')
    pid_t = win_id_t[yy_c, xx_c][vc].astype(np.int64)
    ok_pid = (pid_t >= 0) & (pid_t < len(Q))
    if not ok_pid.all():
        raise ValueError('invalid target winning point ID in target structural points')
    # original target-cloud points, NOT raster backprojection (review fix)
    Xt = np.asarray(Q, np.float64)[pid_t].copy()
    dist_surr = np.linalg.norm(Xt - X_raster, axis=1) if len(Xt) else np.zeros(0)
    meta = dict(
        target_points=int(len(Xt)), target_weight_sum=float(wt.sum()),
        target_id_valid_frac=float(ok_pid.mean()) if len(pid_t) else 0.0,
        target_unique_ids=int(len(np.unique(pid_t[ok_pid]))) if ok_pid.any() else 0,
        target_support_frac=float(supp_t.mean()), target_spacing=float(spacing_t),
        target_depth_nonzero_frac=float((D_t > 0).mean()),
        source_edge_sum=float(E_s.sum()), source_support=float(info_s['support_frac']),
        target_cache_split_0p05=int((coll > 1).sum()),
        raster_to_original_median_m=float(np.median(dist_surr)) if len(dist_surr) else 0.0,
        raster_to_original_p95_m=float(np.percentile(dist_surr, 95)) if len(dist_surr) else 0.0,
        raster_to_original_max_m=float(dist_surr.max()) if len(dist_surr) else 0.0,
    )
    vsrc = feat_s['vc'].astype(np.float64) * np.asarray(conf_s, np.float64)
    obj = FixedSourceViewObjective(E_s, feat_s['N'], feat_s['Dc'], vsrc,
                                   Xt, wt, Nt, pid_t, Ks, H, W,
                                   stride=stride, sigma=sigma)
    data = dict(E_s=E_s, info_s=info_s, feat_s=feat_s,
                N_s=feat_s['N'], D_s_coarse=feat_s['Dc'], vc_s=vsrc,
                E_t=E_t, feat_t=feat_t, X_t=Xt, X_raster_t=X_raster,
                w_t=wt, N_t=Nt, pid_t=pid_t, D_t=D_t, supp_t=supp_t,
                spacing_t=spacing_t, win_id_t=win_id_t, meta=meta)
    return obj, data


def make_objective_from_data(data, K, H, W, stride=STRIDE, sigma=SIGMA,
                             mode='full', source_fields=None, w_t=None,
                             X_t=None, N_t=None, use_facing=True):
    """Rebuild objective from prepared data with optional substitutions for
    controls/ablations (same continuous formula)."""
    E_s = data['E_s'] if source_fields is None else source_fields['E_s']
    N_s = data['N_s'] if source_fields is None else source_fields['N_s']
    Dc = data['D_s_coarse'] if source_fields is None else source_fields['D_s_coarse']
    vc = data['vc_s'] if source_fields is None else source_fields['vc_s']
    wt = data['w_t'] if w_t is None else w_t
    Xt = data['X_t'] if X_t is None else X_t
    Nt = data['N_t'] if N_t is None else N_t
    return FixedSourceViewObjective(E_s, N_s, Dc, vc, Xt, wt, Nt,
                                    data['pid_t'], K, H, W, stride=stride,
                                    sigma=sigma, mode=mode, use_facing=use_facing)


def random_rotvecs(rng, n):
    """Uniform random rotation matrices as rotation vectors."""
    R = Rot.random(int(n), random_state=rng).as_matrix()
    return Rot.from_matrix(R).as_rotvec()


def de_global_run(obj, seed=0, pop=60, maxiter=23, trans_bound=TRANS_BOUND,
                  strategy='best1bin', mutation=(0.5, 1.0), recombination=0.7,
                  record_trajectory=False):
    """One D4-independent global DE run with uniform SO(3) x R^3 initialization.

    Custom vectorized DE (exact budget; final population and optional full
    evaluated-pose trajectory retained):
      initial = uniform SO(3) rotvecs + uniform t in [-2,2]^3 (no identity/D4 init)
      fixed maxiter generations, no early stop; clip to same parameter box.
    Budget = (maxiter+1)*pop pose evaluations.
    """
    dim = 6
    pop = int(pop); maxiter = int(maxiter)
    rng = np.random.RandomState(int(seed) * 1009 + 7)
    X = np.empty((pop, dim), np.float64)
    X[:, :3] = random_rotvecs(rng, pop)
    X[:, 3:6] = rng.uniform(-trans_bound, trans_bound, (pop, 3))
    S = obj.score_x_batch(X)
    n_eval = pop
    traj_x = [X.copy().astype(np.float32)] if record_trajectory else None
    traj_s = [S.copy().astype(np.float32)] if record_trajectory else None
    lb = np.array([-np.pi] * 3 + [-trans_bound] * 3, float)
    ub = np.array([np.pi] * 3 + [trans_bound] * 3, float)
    cr = float(recombination)
    for gen in range(maxiter):
        best = X[int(np.argmax(S))]
        r1 = np.empty(pop, np.int64); r2 = np.empty(pop, np.int64); r3 = np.empty(pop, np.int64)
        for i in range(pop):
            j = rng.choice(pop - 1, 3, replace=False)
            j = j + (j >= i)
            r1[i], r2[i], r3[i] = j
        F = rng.uniform(mutation[0], mutation[1], size=(pop, 1))
        if strategy == 'rand1bin':
            V = X[r1] + F * (X[r2] - X[r3])
        elif strategy == 'best1bin':
            V = best[None, :] + F * (X[r1] - X[r2])
        elif strategy == 'currenttobest1bin':
            V = X + F * (best[None, :] - X) + F * (X[r1] - X[r2])
        else:
            raise ValueError('unsupported strategy ' + str(strategy))
        cross = rng.rand(pop, dim) < cr
        jrand = rng.randint(0, dim, size=pop)
        cross[np.arange(pop), jrand] = True
        U = np.clip(np.where(cross, V, X), lb, ub)
        SU = obj.score_x_batch(U)
        IMP = SU > S
        if record_trajectory:
            traj_x.append(U.copy().astype(np.float32))
            traj_s.append(SU.copy().astype(np.float32))
        X[IMP] = U[IMP]; S[IMP] = SU[IMP]
        n_eval += pop
    bi = int(np.argmax(S))
    return dict(seed=int(seed), strategy=str(strategy),
                x_best=X[bi].copy(), T_best=obj.x_to_T(X[bi][None])[0],
                score_best=float(S[bi]), n_eval=int(n_eval),
                n_generations=maxiter, pop_x=X, pop_s=S,
                traj_x=traj_x, traj_s=traj_s)


def solve_global_fixed_field(obj, seeds=tuple(range(8)), pop=60, maxiter=23,
                             trans_bound=TRANS_BOUND, n_cand=13,
                             strategy='best1bin', record_trajectory=False):
    """D4-independent global proposal pool from uniform-start DE runs.

    Budget per pair: len(seeds)*(maxiter+1)*pop objective pose evaluations
    (8*24*60 = 11,520 frozen schedule; D4 archived has 11,795 score calls).
    Candidate retention: one best per run, then round-robin extra slots by each
    run's next-best final-population member (fixed quota per run, no distance
    threshold; no dedup threshold).  Returns provenance and optional trajectories.
    """
    runs = []
    for sd in seeds:
        runs.append(de_global_run(obj, seed=sd, pop=pop, maxiter=maxiter,
                                  trans_bound=trans_bound, strategy=strategy,
                                  record_trajectory=record_trajectory))
    n_runs = len(runs)
    n_cand = int(min(int(n_cand), n_runs * len(runs[0]['pop_x'])))
    run_orders = [np.argsort(-r['pop_s']) for r in runs]
    run_best_scores = [float(r['score_best']) for r in runs]
    run_order_by_best = np.argsort(-np.asarray(run_best_scores))
    taken = [set() for _ in runs]
    picked = []
    for ri in range(n_runs):
        j = int(run_orders[ri][0])
        picked.append((ri, j)); taken[ri].add(j)
    cursor = 1
    while len(picked) < n_cand:
        added = False
        for ri in run_order_by_best:
            if len(picked) >= n_cand:
                break
            while cursor < len(run_orders[ri]) and int(run_orders[ri][cursor]) in taken[ri]:
                cursor += 1
            if cursor < len(run_orders[ri]):
                j = int(run_orders[ri][cursor])
                picked.append((int(ri), j)); taken[ri].add(j); added = True
        if not added:
            break
    pool = []
    for ri, j in picked:
        r = runs[ri]
        T = obj.x_to_T(r['pop_x'][j][None])[0]
        pool.append(dict(T=T.tolist(), score=float(r['pop_s'][j]),
                         seed=int(r['seed']),
                         origin=('run_best' if j == int(run_orders[ri][0]) else 'run_roundrobin'),
                         run_rank=int(np.where(run_orders[ri] == j)[0][0]),
                         provenance=dict(run=int(ri), pop_index=int(j))))
    pool.sort(key=lambda z: (-z['score'], z['seed'], z['run_rank']))
    for i, c in enumerate(pool):
        c['rank'] = i
    traj = None
    if record_trajectory:
        traj = [dict(seed=int(r['seed']),
                     x=np.stack(r['traj_x'], axis=0).astype(np.float32),
                     s=np.stack(r['traj_s'], axis=0).astype(np.float32))
                for r in runs]
    return dict(candidates=pool,
                runs=[dict(seed=int(r['seed']), strategy=r['strategy'],
                           score_best=float(r['score_best']), n_eval=int(r['n_eval']),
                           n_generations=int(r['n_generations'])) for r in runs],
                n_eval_search=int(sum(r['n_eval'] for r in runs)),
                n_eval_total=int(sum(r['n_eval'] for r in runs)),
                n_unique_final=int(sum(len(r['pop_x']) for r in runs)),
                trajectory=traj)


if __name__ == '__main__':
    print('fixed_field_proposal: corrected fixed source-view projection module')
