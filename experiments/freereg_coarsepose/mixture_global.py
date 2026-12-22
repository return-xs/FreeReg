"""TF_MIX: fixed-template continuous Gaussian-mixture D4/D5 solver.

Implements the reviewed plan:
- Stage 1 keeps the existing robust DE proposals (raw + weighted-ICP refined +
  identity) and search budget.
- Candidate scoring, Stage-2 slot allocation, SE(3) backtracking refinement, and
  final selection all use one frozen normalized bidirectional Gaussian-mixture
  log-likelihood on fixed template/query points.
- Bandwidths are fixed from input geometry only (local plane residual, local
  point spacing, robust global statistics, sampling-resolution regularization);
  candidate poses / matching residuals never enter bandwidth estimation.
- No GT, no training, no hard geometric threshold classification; rigid output.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import differential_evolution
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
from scipy.special import logsumexp

from experiments.freereg_coarsepose import continuous_global as CG


def _bandwidth_stats(X, tr, res_factor=2.0, shrink=0.5):
    X = np.asarray(X, np.float64)
    tr = np.zeros(len(X), np.float64) if tr is None else np.asarray(tr, np.float64)
    if len(X) < 2:
        spacing = np.sqrt(max(float(np.median(tr) ** 2) if len(tr) else 0.0, 1e-6))
        d_nn = np.full(len(X), spacing)
    else:
        tree = cKDTree(X)
        d_nn = tree.query(X, k=2)[0][:, 1]
        spacing = max(float(np.median(d_nn)), 1e-6)
    tr_med = float(np.median(tr)) if len(tr) else 0.0
    res = float(res_factor) * spacing
    sig_n = np.sqrt(shrink * tr ** 2 + (1.0 - shrink) * tr_med ** 2 + res ** 2)
    sig_t = np.sqrt(shrink * d_nn ** 2 + (1.0 - shrink) * spacing ** 2 + res ** 2)
    return sig_n, sig_t, spacing


class MixtureObjective:
    """Bidirectional fixed-template anisotropic Gaussian-mixture log-likelihood."""

    def __init__(self, P, NP, wP, Q, NQ, wQ, trP=None, trQ=None,
                 n_query=350, n_template=512,
                 pi_mix=0.5, res_factor=2.0, shrink=0.5, seed=2,
                 use_orient=False, use_query_weight=False, mass_power=1.0,
                 query_weight_power=1.0, weight_floor=1.0,
                 norm_factor=1.0, tan_factor=1.0):
        self.P = np.asarray(P, np.float64)
        self.NP = np.asarray(NP, np.float64)
        self.wP = np.asarray(wP, np.float64)
        self.Q = np.asarray(Q, np.float64)
        self.NQ = np.asarray(NQ, np.float64)
        self.wQ = np.asarray(wQ, np.float64)
        self.pi_mix = float(pi_mix)
        if not (0.0 < self.pi_mix < 1.0):
            raise ValueError('pi_mix must be in (0,1)')
        self.log_pi = float(np.log(self.pi_mix))
        self.log_1m = float(np.log1p(-self.pi_mix))
        self.use_orient = bool(use_orient)
        self.use_query_weight = bool(use_query_weight)
        self.mass_power = float(mass_power)
        self.query_weight_power = float(query_weight_power)
        self.weight_floor = float(weight_floor)
        self.norm_factor = float(norm_factor)
        self.tan_factor = float(tan_factor)
        for arr, nm in ((self.P, 'P'), (self.NP, 'NP'), (self.Q, 'Q'), (self.NQ, 'NQ')):
            if arr.ndim != 2 or arr.shape[1] != 3:
                raise ValueError(f'{nm} must have shape (N,3)')
        if self.wP.ndim != 1 or self.wQ.ndim != 1:
            raise ValueError('wP/wQ must be 1D')
        if len(self.NP) != len(self.P) or len(self.wP) != len(self.P) or len(self.NQ) != len(self.Q) or len(self.wQ) != len(self.Q):
            raise ValueError('inconsistent source/target array lengths')
        if trP is not None and np.asarray(trP).shape != (len(self.P),):
            raise ValueError('trP shape mismatch')
        if trQ is not None and np.asarray(trQ).shape != (len(self.Q),):
            raise ValueError('trQ shape mismatch')
        if len(self.P) == 0 or len(self.Q) == 0:
            raise ValueError('empty structure points')
        if not (np.isfinite(self.P).all() and np.isfinite(self.NP).all()
                and np.isfinite(self.Q).all() and np.isfinite(self.NQ).all()):
            raise ValueError('non-finite structure arrays')
        trP = np.zeros(len(self.P), np.float64) if trP is None else np.asarray(trP, np.float64)
        trQ = np.zeros(len(self.Q), np.float64) if trQ is None else np.asarray(trQ, np.float64)
        # bandwidth statistics computed on the full frozen structure clouds,
        # then indexed to template/query subsets (so template budget is pure compute)
        sig_n_P, sig_t_P, spacing_P = _bandwidth_stats(self.P, trP, res_factor=res_factor, shrink=shrink)
        sig_n_Q, sig_t_Q, spacing_Q = _bandwidth_stats(self.Q, trQ, res_factor=res_factor, shrink=shrink)
        sig_n_P = sig_n_P * self.norm_factor; sig_t_P = sig_t_P * self.tan_factor
        sig_n_Q = sig_n_Q * self.norm_factor; sig_t_Q = sig_t_Q * self.tan_factor
        extP = self.P.max(0) - self.P.min(0)
        extQ = self.Q.max(0) - self.Q.min(0)
        marginP = max(2.0 * float(np.max(sig_t_P)), 1e-6)
        marginQ = max(2.0 * float(np.max(sig_t_Q)), 1e-6)
        VP = float(np.prod(np.maximum(extP + 2.0 * marginP, 1e-4)))
        VQ = float(np.prod(np.maximum(extQ + 2.0 * marginQ, 1e-4)))
        rs = np.random.RandomState(int(seed))
        ntq = min(int(n_query), len(P))
        ntgt = min(int(n_query), len(Q))
        ntp = min(int(n_template), len(P))
        ntt = min(int(n_template), len(Q))
        # fixed query samples (uniform over cached structure points)
        qi_s = np.sort(rs.choice(len(P), ntq, replace=False))
        qi_t = np.sort(rs.choice(len(Q), ntgt, replace=False))
        # fixed template components
        tp = np.sort(rs.choice(len(P), ntp, replace=False))
        tt = np.sort(rs.choice(len(Q), ntt, replace=False))
        self.Qs = self.P[qi_s]
        self.Qt = self.Q[qi_t]
        self.Qs_n = self.NP[qi_s] / np.maximum(np.linalg.norm(self.NP[qi_s], axis=1, keepdims=True), 1e-9)
        self.Qt_n = self.NQ[qi_t] / np.maximum(np.linalg.norm(self.NQ[qi_t], axis=1, keepdims=True), 1e-9)
        if self.use_query_weight:
            qw_s = np.power(self.weight_floor + np.maximum(self.wP[qi_s], 0.0), self.query_weight_power)
            qw_t = np.power(self.weight_floor + np.maximum(self.wQ[qi_t], 0.0), self.query_weight_power)
            self.Qs_w = qw_s / qw_s.sum(); self.Qt_w = qw_t / qw_t.sum()
        else:
            self.Qs_w = np.full(len(self.Qs), 1.0 / len(self.Qs))
            self.Qt_w = np.full(len(self.Qt), 1.0 / len(self.Qt))
        # target forward template
        self._fwd = self._make_template(self.Q[tt], self.NQ[tt], self.wQ[tt],
                                        sig_n_Q[tt], sig_t_Q[tt], VQ)
        # source reverse template
        self._rev = self._make_template(self.P[tp], self.NP[tp], self.wP[tp],
                                        sig_n_P[tp], sig_t_P[tp], VP)

    def _make_template(self, X, N, w, sig_n, sig_t, V):
        nrm = np.linalg.norm(N, axis=1, keepdims=True)
        bad = nrm[:, 0] < 1e-9
        N = N / np.maximum(nrm, 1e-9)
        sig_n = np.asarray(sig_n, np.float64).copy()
        sig_t = np.asarray(sig_t, np.float64).copy()
        if bad.any():
            N[bad] = np.array([0.0, 0.0, 1.0])
            sig_n[bad] = sig_t[bad]
        m = np.power(self.weight_floor + np.maximum(w, 0.0), self.mass_power)
        m = m / max(float(m.sum()), 1e-12)
        u = 1.0 / max(float(V), 1e-12)
        log_amp = (np.log(np.maximum(m, 1e-300)) - 1.5 * np.log(2.0 * np.pi)
                   - np.log(sig_n) - 2.0 * np.log(sig_t))
        return dict(X=X, N=N, qn=np.sum(X * N, 1), x2=np.sum(X * X, 1),
                    inv_n=1.0 / np.maximum(sig_n ** 2, 1e-12),
                    inv_t=1.0 / np.maximum(sig_t ** 2, 1e-12),
                    log_amp=log_amp, log_u=float(np.log(max(u, 1e-300))),
                    spacing=float(np.median(sig_t)), sig_n=sig_n, sig_t=sig_t, V=float(V))

    def _log_density(self, Xq, T, nq_rot=None):
        rn = Xq @ T['N'].T - T['qn'][None, :]
        d2 = (np.sum(Xq * Xq, 1)[:, None] + T['x2'][None, :]
              - 2.0 * (Xq @ T['X'].T))
        rt2 = np.maximum(d2 - rn * rn, 0.0)
        log_comp = (T['log_amp'][None, :]
                    - 0.5 * (rn * rn * T['inv_n'][None, :]
                             + rt2 * T['inv_t'][None, :]))
        if self.use_orient and nq_rot is not None:
            al = np.clip(nq_rot @ T['N'].T, 0.0, 1.0)
            log_comp = log_comp + 2.0 * np.log(np.maximum(al, 1e-12))
        return logsumexp(log_comp, axis=1)

    def _direction_score(self, Xq, T, nq_rot=None, qw=None):
        log_g = self._log_density(Xq, T, nq_rot)
        vals = np.logaddexp(self.log_1m, self.log_pi + log_g - T['log_u'])
        if qw is None:
            return float(np.mean(vals))
        return float(np.sum(qw * vals))

    def score_T(self, T):
        T = np.asarray(T, np.float64)
        R = T[:3, :3]
        t = T[:3, 3]
        # forward: source query points -> target frame
        xf = self.Qs @ R.T + t
        nf = self.Qs_n @ R.T if self.use_orient else None
        sf = self._direction_score(xf, self._fwd, nf, self.Qs_w)
        # reverse: target query points -> source frame (rigid inverse)
        xr = (self.Qt - t) @ R
        nr = self.Qt_n @ R if self.use_orient else None
        sr = self._direction_score(xr, self._rev, nr, self.Qt_w)
        return 0.5 * (sf + sr)

    def score_x(self, x):
        x = np.asarray(x, np.float64)
        R = Rot.from_rotvec(x[:3]).as_matrix()
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = x[3:6]
        return self.score_T(T)


def _to_x(T):
    R = Rot.from_matrix(np.asarray(T[:3, :3], np.float64)).as_rotvec()
    return np.concatenate([R, np.asarray(T[:3, 3], np.float64)])


def _interp_pose(T0, T1, alpha):
    R0 = np.asarray(T0[:3, :3], np.float64)
    R1 = np.asarray(T1[:3, :3], np.float64)
    dR = R1 @ R0.T
    rv = Rot.from_matrix(dR).as_rotvec() * float(alpha)
    R = Rot.from_rotvec(rv).as_matrix() @ R0
    t = (1.0 - float(alpha)) * np.asarray(T0[:3, 3], np.float64) + float(alpha) * np.asarray(T1[:3, 3], np.float64)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def generate_stage1_candidates(P, NP, wP, Q, NQ, wQ,
                               seeds=(0, 1), sigmas=(0.20, 0.12), seed_init=True,
                               trans_bound=2.0, maxiter=35, popsize=10, n_eval=350,
                               search_wexp=1.0, search_wfloor=0.3, refine_iters=25):
    """Baseline Stage-1 robust DE proposals: raw + refined + identity."""
    obj_search = CG.ContinuousObjective(P, NP, wP, Q, NQ, wQ, n_eval=n_eval,
                                        w_exp=search_wexp, w_floor=search_wfloor)
    cands = [(np.eye(4), 'identity')]
    for seed in seeds:
        for sg in sigmas:
            bounds = [(-np.pi, np.pi)] * 3 + [(-trans_bound, trans_bound)] * 3
            dim = 6
            if seed_init:
                popsize_eff = max(int(popsize), 1) * dim
                init = np.empty((popsize_eff, dim))
                init[0] = 0.0
                rng_i = np.random.RandomState(seed * 17 + int(sg * 1000))
                for k in range(1, popsize_eff):
                    init[k, :3] = rng_i.uniform(-np.pi, np.pi, 3)
                    init[k, 3:6] = rng_i.uniform(-trans_bound, trans_bound, 3)
                step = max(3, popsize_eff // 6)
                for k in range(1, popsize_eff, step):
                    init[k, :3] = rng_i.normal(0, 0.15, 3)
                    init[k, 3:6] = rng_i.normal(0, 0.15, 3)
                kwargs = dict(init=init, seed=int(seed * 101 + int(sg * 1000)))
            else:
                kwargs = dict(seed=seed)
            res = differential_evolution(
                lambda x, s=sg: -obj_search.score(x, s), bounds=bounds,
                maxiter=maxiter, popsize=popsize, tol=1e-3,
                mutation=(0.5, 1.0), recombination=0.7, polish=False,
                updating='immediate', workers=1, **kwargs)
            T = np.eye(4)
            T[:3, :3] = Rot.from_rotvec(res.x[:3]).as_matrix()
            T[:3, 3] = res.x[3:6]
            cands.append((T, f'de_seed{seed}_sig{sg}'))
            Tr = obj_search.refine_icp(res.x, iters=refine_iters)
            cands.append((Tr, f'refined_seed{seed}_sig{sg}'))
    return obj_search, cands


def solve_mixture(P, NP, wP, Q, NQ, wQ, trP=None, trQ=None,
                   seeds=(0, 1), sigmas=(0.20, 0.12), seed_init=True,
                   trans_bound=2.0, maxiter=35, popsize=10, n_eval=350,
                   n_cand_top=20, search_wexp=1.0, search_wfloor=0.3,
                   refine_iters=25, stage2_top=4, backtrack_steps=5,
                   backtrack_trials=3, backtrack_gamma=0.5,
                   n_query=350, n_template=512, pi_mix=0.5,
                   res_factor=2.0, shrink=0.5, use_orient=False,
                   scoring='mix', combo_w=0.05,
                   sel_wexp=2.0, sel_wfloor=0.0, sel_n_eval=400):
    """Stage-1 robust DE proposals + mixture (or old-score) scoring/backtracking/D5.

    scoring='mix' uses fixed-template mixture log-likelihood for slot allocation,
    backtracking acceptance and final D5 selection; scoring='old' uses the
    previous composite score with the same backtracking procedure (ablation).
    """
    obj_search, cands = generate_stage1_candidates(
        P, NP, wP, Q, NQ, wQ, seeds=seeds, sigmas=sigmas, seed_init=seed_init,
        trans_bound=trans_bound, maxiter=maxiter, popsize=popsize, n_eval=n_eval,
        search_wexp=search_wexp, search_wfloor=search_wfloor,
        refine_iters=refine_iters)
    if scoring == 'mix':
        mix = MixtureObjective(P, NP, wP, Q, NQ, wQ, trP=trP, trQ=trQ,
                               n_query=n_query, n_template=n_template,
                               pi_mix=pi_mix, res_factor=res_factor, shrink=shrink,
                               use_orient=use_orient)
        score_fn = mix.score_T
    elif scoring == 'old':
        obj_sel = CG.ContinuousObjective(P, NP, wP, Q, NQ, wQ, n_eval=sel_n_eval,
                                         w_exp=sel_wexp, w_floor=sel_wfloor)
        def score_fn(T):
            x = _to_x(T)
            return float(obj_sel.score(x) + combo_w * obj_search.score(x))
    else:
        raise ValueError("scoring must be 'mix' or 'old'")

    def _pose_key(T):
        return np.asarray(T, np.float64).tobytes()

    # score all Stage-1 candidates (raw / refined / identity)
    scored = [(float(score_fn(T)), T, tag) for T, tag in cands]
    scored.sort(key=lambda z: -z[0])
    # deduplicate exact-identical poses for Stage-2 slot allocation only
    seen_keys = set(); stage2_src = []
    for s, T, tag in scored:
        k = _pose_key(T)
        if k in seen_keys:
            continue
        seen_keys.add(k); stage2_src.append((s, T, tag))
    final_pool = [(s, T, tag) for s, T, tag in scored]
    if int(stage2_top) > 0:
        for ci, (sc0, T0, _) in enumerate(stage2_src[:int(stage2_top)]):
            cur_T = T0; cur_s = sc0
            for step in range(int(backtrack_steps)):
                x = _to_x(cur_T)
                Tprop = obj_search.refine_icp(x, iters=1)
                if not np.isfinite(Tprop).all():
                    break
                accepted = False
                for tr_i in range(max(1, int(backtrack_trials))):
                    alpha = float(backtrack_gamma) ** tr_i
                    Ttry = Tprop if tr_i == 0 else _interp_pose(cur_T, Tprop, alpha)
                    if not np.isfinite(Ttry).all():
                        continue
                    stry = float(score_fn(Ttry))
                    if np.isfinite(stry) and stry > cur_s + 1e-12:
                        cur_T = Ttry; cur_s = stry; accepted = True
                        break
                if not accepted:
                    break
            final_pool.append((cur_s, cur_T, 'stage2'))
    final_pool.sort(key=lambda z: -z[0])
    seen_final = set(); unique_pool = []
    for s, T, tag in final_pool:
        k = _pose_key(T)
        if k in seen_final:
            continue
        seen_final.add(k); unique_pool.append((s, T, tag))
    uniq = [(float(s), T) for s, T, _ in unique_pool[:max(1, int(n_cand_top))]]
    best_s, best_T = uniq[0]
    return best_T, best_s, uniq
