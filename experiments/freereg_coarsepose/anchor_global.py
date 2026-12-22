"""TF_ANCHOR: direction-balanced structural kernel + local anchor relation score.

Training-free continuous D4/D5 scoring:
1) Direction-balanced sharp structural kernel (old anisotropic kernel with
   IDW-style query normal-direction inverse density weights alpha_i and a
   continuous orientation factor).
2) Anchor relation consistency: for source/target matched pairs, compare
   local k-NN relation descriptors (normalized neighbor distances and relative
   normal angles) weighted continuously by local anchor specificity, so flat
   wall interiors carry little weight while finite edges/corners constrain
   tangential sliding.
Both channels are normalized weighted means in [0,1]; final score is their
equal average (single continuous score; no GT, no training, no hard thresholds).
"""
from __future__ import annotations
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot

from experiments.freereg_coarsepose import continuous_global as CG


def _unit_normals(N):
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)


def _nn_spacing(X):
    if len(X) < 2:
        return 1.0
    d = cKDTree(X).query(X, k=2)[0][:, 1]
    return max(float(np.median(d)), 1e-6)


def _local_descriptor(X, N, w, k=8):
    """Fixed-budget local kNN relation descriptor + anchor specificity."""
    X = np.asarray(X, np.float64); N = _unit_normals(np.asarray(N, np.float64))
    n = len(X)
    kk = int(min(max(2, k), max(1, n - 1)))
    tree = cKDTree(X)
    if n > 1:
        dist, idx_all = tree.query(X, k=kk + 1)
        if idx_all.ndim == 1:
            idx_all = idx_all[:, None]
        self_mask = idx_all == np.arange(n)[:, None]
        order = np.argsort(self_mask, axis=1, kind='stable')
        idx = np.take_along_axis(idx_all, order, axis=1)[:, :kk]
        dist = np.take_along_axis(dist, order, axis=1)[:, :kk]
    else:
        idx = np.zeros((n, 1), np.int64); dist = np.zeros((n, 1), np.float64)
    # normalized neighbor distances: scale-free per point
    med = np.median(dist, axis=1, keepdims=True)
    dist_ratio = dist / np.maximum(med, 1e-12)
    # relative normal change to fixed-budget neighbors
    ndots = np.abs(np.sum(N[:, None, :] * N[idx], axis=2))
    angle = 1.0 - np.clip(ndots, 0.0, 1.0)
    dist_desc = np.sort(dist_ratio, axis=1)
    angle_desc = np.sort(angle, axis=1)
    # continuous specificity = edge salience * local normal variation
    spec = np.maximum(np.asarray(w, np.float64), 0.0) * np.mean(angle, axis=1)
    return dict(dist=dist_desc, angle=angle_desc, spec=spec)


def _rel_sim(d1, d2, a1, a2):
    dd = np.mean((d1 - d2) ** 2, axis=1)
    da = np.mean((a1 - a2) ** 2, axis=1)
    return 1.0 / (1.0 + dd + da)


class AnchorObjective:
    def __init__(self, P, NP, wP, Q, NQ, wQ, trP=None, trQ=None,
                 n_query=400, k_rel=8, bandwidth='adaptive',
                 sg_old=0.15, st_old=0.40, orient='square',
                 dir_balance=True, anchor=True, seed=2, dir_mass='uniform',
                 anchor_weight=0.5):
        self.P = np.asarray(P, np.float64); self.NP = _unit_normals(np.asarray(NP, np.float64))
        self.wP = np.maximum(np.asarray(wP, np.float64), 0.0)
        self.Q = np.asarray(Q, np.float64); self.NQ = _unit_normals(np.asarray(NQ, np.float64))
        self.wQ = np.maximum(np.asarray(wQ, np.float64), 0.0)
        if len(self.P) == 0 or len(self.Q) == 0:
            raise ValueError('empty structure points')
        self.bandwidth = bandwidth; self.orient = orient
        self.dir_balance = bool(dir_balance); self.anchor = bool(anchor)
        self.dir_mass = dir_mass
        self.anchor_weight = float(anchor_weight)
        if not (0.0 <= self.anchor_weight <= 1.0):
            raise ValueError('anchor_weight must be in [0,1]')
        self.treeP = cKDTree(self.P); self.treeQ = cKDTree(self.Q)
        trP = np.zeros(len(self.P)) if trP is None else np.asarray(trP, np.float64)
        trQ = np.zeros(len(self.Q)) if trQ is None else np.asarray(trQ, np.float64)
        self.rP = float(np.median(trP)); self.rQ = float(np.median(trQ))
        self.hP = _nn_spacing(self.P); self.hQ = _nn_spacing(self.Q)
        if bandwidth == 'adaptive':
            bP = self.hP / np.sqrt(12.0); bQ = self.hQ / np.sqrt(12.0)
            sn2 = self.rP ** 2 + self.rQ ** 2 + bP ** 2 + bQ ** 2
            self.sg = float(np.sqrt(max(sn2, 1e-12)))
            self.st = float(np.sqrt(max(sn2 + self.hP ** 2 + self.hQ ** 2, 1e-12)))
        elif bandwidth == 'old':
            self.sg = float(sg_old); self.st = float(st_old)
        else:
            raise ValueError("bandwidth must be 'adaptive' or 'old'")
        self.sg2 = max(self.sg ** 2, 1e-12); self.st2 = max(self.st ** 2, 1e-12)
        rs = np.random.RandomState(int(seed))
        self.qi_s = np.sort(rs.choice(len(self.P), min(int(n_query), len(self.P)), replace=False))
        self.qi_t = np.sort(rs.choice(len(self.Q), min(int(n_query), len(self.Q)), replace=False))
        self.Pq = self.P[self.qi_s]; self.NPq = self.NP[self.qi_s]; self.wPq = self.wP[self.qi_s]
        self.Qt = self.Q[self.qi_t]; self.NQt = self.NQ[self.qi_t]; self.wQt = self.wQ[self.qi_t]
        # old sharp edge effective weights (w_exp=2, w_floor=0)
        self.wP_eff = self.wP ** 2; self.wQ_eff = self.wQ ** 2
        self.wPq_eff = self.wP_eff[self.qi_s]; self.wQt_eff = self.wQ_eff[self.qi_t]
        # IDW-style directional inverse-density weights on query sets
        if dir_balance:
            afP, aqP = self._mass_weights(self.wP, self.wPq)
            afQ, aqQ = self._mass_weights(self.wQ, self.wQt)
            self.alpha_s = self._direction_weights(self.NP, self.NPq, afP, aqP)
            self.alpha_t = self._direction_weights(self.NQ, self.NQt, afQ, aqQ)
        else:
            self.alpha_s = np.full(len(self.qi_s), 1.0 / len(self.qi_s))
            self.alpha_t = np.full(len(self.qi_t), 1.0 / len(self.qi_t))
        # anchor relation descriptors
        if self.anchor:
            self.dP = _local_descriptor(self.P, self.NP, self.wP, k=k_rel)
            self.dQ = _local_descriptor(self.Q, self.NQ, self.wQ, k=k_rel)
            self.spec_s = self.dP['spec'][self.qi_s]
            self.spec_t = self.dQ['spec'][self.qi_t]
            self.beta_s = self.spec_s / max(float(self.spec_s.sum()), 1e-12)
            self.beta_t = self.spec_t / max(float(self.spec_t.sum()), 1e-12)
            self.has_anchor_s = bool(self.spec_s.sum() > 1e-12)
            self.has_anchor_t = bool(self.spec_t.sum() > 1e-12)
        else:
            self.has_anchor_s = self.has_anchor_t = False

    def _mass_weights(self, w_full, w_query):
        if self.dir_mass == 'uniform':
            return np.ones_like(w_full), np.ones_like(w_query)
        if self.dir_mass == 'w':
            return np.maximum(w_full, 0.0), np.maximum(w_query, 0.0)
        if self.dir_mass == '1+w':
            return 1.0 + np.maximum(w_full, 0.0), 1.0 + np.maximum(w_query, 0.0)
        if self.dir_mass == 'sqrtw':
            return np.sqrt(np.maximum(w_full, 0.0)), np.sqrt(np.maximum(w_query, 0.0))
        raise ValueError('unknown dir_mass')

    @staticmethod
    def _direction_weights(N_full, N_query, a_full=None, a_query=None):
        # B_i=n_i n_i^T, M_X=sum a_i B_i / sum a_i;
        # d_i=1/3+tr(B_i M_X)=1/3+n_i^T M_X n_i; alpha_i ∝ a_i/d_i normalized over I_X
        if a_full is None:
            a_full = np.ones(len(N_full))
        if a_query is None:
            a_query = np.ones(len(N_query))
        a_full = np.asarray(a_full, np.float64)
        a_query = np.asarray(a_query, np.float64)
        sw = max(float(a_full.sum()), 1e-12)
        M = np.einsum('n,ni,nj->ij', a_full, N_full, N_full) / sw
        d = 1.0 / 3.0 + np.einsum('ni,ij,nj->n', N_query, M, N_query)
        num = a_query / np.maximum(d, 1e-12)
        return num / max(float(num.sum()), 1e-12)

    def _orient(self, dot):
        if self.orient == 'square':
            return np.clip(dot, 0.0, 1.0) ** 2
        if self.orient == 'legacy':
            a = np.maximum(np.clip(dot, 0.0, 1.0), 0.0)
            return 0.2 + 0.8 * a ** 2
        if self.orient == 'none':
            return np.ones_like(dot)
        raise ValueError("orient must be square/legacy/none")

    def score_parts(self, T):
        T = np.asarray(T, np.float64)
        R = T[:3, :3]; t = T[:3, 3]
        # forward: source query -> target frame/tree
        xf = self.Pq @ R.T + t
        d, j = self.treeQ.query(xf, k=1)
        r = xf - self.Q[j]
        rn = np.sum(r * self.NQ[j], 1)
        rt2 = np.maximum(np.sum(r * r, 1) - rn * rn, 0.0)
        al = np.sum((self.NPq @ R.T) * self.NQ[j], 1)
        kern_f = np.exp(-0.5 * (rn * rn / self.sg2 + rt2 / self.st2)) * self._orient(al)
        # Proper normalized weighted mean in [0,1]: normalize by the same
        # alpha/effective-weight mass on each direction; raw alpha alone was
        # ~20x smaller than the anchor channel's [0,1] scale and made the
        # declared channel combination anchor-dominated.
        den_f = float(np.sum(self.alpha_s * self.wPq_eff * self.wQ_eff[j]))
        kf = float(np.sum(self.alpha_s * self.wPq_eff * self.wQ_eff[j] * kern_f) / max(den_f, 1e-12))
        # reverse: target query -> source frame/tree
        xr = (self.Qt - t) @ R
        d2, ip = self.treeP.query(xr, k=1)
        rr = xr - self.P[ip]
        rnr = np.sum(rr * self.NP[ip], 1)
        rtr2 = np.maximum(np.sum(rr * rr, 1) - rnr * rnr, 0.0)
        alr = np.sum((self.NQt @ R) * self.NP[ip], 1)
        kern_r = np.exp(-0.5 * (rnr * rnr / self.sg2 + rtr2 / self.st2)) * self._orient(alr)
        den_r = float(np.sum(self.alpha_t * self.wQt_eff * self.wP_eff[ip]))
        kr = float(np.sum(self.alpha_t * self.wQt_eff * self.wP_eff[ip] * kern_r) / max(den_r, 1e-12))
        kernel = 0.5 * (kf + kr)
        anchor = 0.0; af = ar = None
        if self.anchor:
            if self.has_anchor_s:
                sim_f = _rel_sim(self.dP['dist'][self.qi_s], self.dQ['dist'][j],
                                 self.dP['angle'][self.qi_s], self.dQ['angle'][j])
                af = float(np.sum(self.beta_s * sim_f))
            if self.has_anchor_t:
                sim_r = _rel_sim(self.dQ['dist'][self.qi_t], self.dP['dist'][ip],
                                 self.dQ['angle'][self.qi_t], self.dP['angle'][ip])
                ar = float(np.sum(self.beta_t * sim_r))
            if af is not None and ar is not None:
                anchor = 0.5 * (af + ar)
            elif af is not None:
                anchor = af
            elif ar is not None:
                anchor = ar
            # channel fusion: (1-w)*kernel + w*anchor; default w=.5 equal average
            total = (1.0 - self.anchor_weight) * kernel + self.anchor_weight * anchor
            return dict(total=total, kernel=kernel,
                        anchor=anchor, anchor_f=af, anchor_r=ar)
        return dict(total=kernel, kernel=kernel, anchor=0.0, anchor_f=None, anchor_r=None)

    def score_T(self, T):
        return float(self.score_parts(T)['total'])


def solve_anchor(P, NP, wP, Q, NQ, wQ, trP=None, trQ=None,
                 seeds=(0, 1), sigmas=(0.20, 0.12), seed_init=True,
                 trans_bound=2.0, maxiter=35, popsize=10, n_eval=350,
                 n_cand_top=20, search_wexp=1.0, search_wfloor=0.3,
                 refine_iters=25, stage2_top=4, backtrack_steps=5,
                 backtrack_trials=3, backtrack_gamma=0.5,
                 n_query=400, k_rel=8, bandwidth='adaptive',
                 sg_old=0.15, st_old=0.40, orient='square',
                 dir_balance=True, anchor=True, dir_mass='uniform',
                 anchor_weight=0.5):
    """Stage-1 old DE proposals + TF_ANCHOR scoring/backtracking/D5."""
    from experiments.freereg_coarsepose import mixture_global as MG
    obj_search, cands = MG.generate_stage1_candidates(
        P, NP, wP, Q, NQ, wQ, seeds=seeds, sigmas=sigmas, seed_init=seed_init,
        trans_bound=trans_bound, maxiter=maxiter, popsize=popsize, n_eval=n_eval,
        search_wexp=search_wexp, search_wfloor=search_wfloor, refine_iters=refine_iters)
    obj = AnchorObjective(P, NP, wP, Q, NQ, wQ, trP=trP, trQ=trQ,
                          n_query=n_query, k_rel=k_rel, bandwidth=bandwidth,
                          sg_old=sg_old, st_old=st_old, orient=orient,
                          dir_balance=dir_balance, anchor=anchor, dir_mass=dir_mass,
                          anchor_weight=anchor_weight)
    score_fn = obj.score_T
    def _pose_key(T):
        return np.asarray(T, np.float64).tobytes()
    scored = [(float(score_fn(T)), T, tag) for T, tag in cands]
    scored.sort(key=lambda z: -z[0])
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
                x = MG._to_x(cur_T)
                Tprop = obj_search.refine_icp(x, iters=1)
                if not np.isfinite(Tprop).all():
                    break
                accepted = False
                for tr_i in range(max(1, int(backtrack_trials))):
                    alpha = float(backtrack_gamma) ** tr_i
                    Ttry = Tprop if tr_i == 0 else MG._interp_pose(cur_T, Tprop, alpha)
                    if not np.isfinite(Ttry).all():
                        continue
                    stry = float(score_fn(Ttry))
                    if np.isfinite(stry) and stry > cur_s + 1e-12:
                        cur_T = Ttry; cur_s = stry; accepted = True; break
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


def solve_anchor_select(P, NP, wP, Q, NQ, wQ, trP=None, trQ=None,
                        seeds=(0, 1), sigmas=(0.20, 0.12), seed_init=True,
                        trans_bound=2.0, maxiter=35, popsize=10, n_eval=350,
                        search_wexp=1.0, search_wfloor=0.3,
                        sel_wexp=2.0, sel_wfloor=0.0, sel_n_eval=400,
                        stage2_top=4, stage2_maxiter=25, stage2_popsize=10,
                        refine_iters=25, combo_w=0.05, n_cand_top=100,
                        n_query=400, k_rel=8, bandwidth='old',
                        sg_old=0.15, st_old=0.40, orient='square',
                        dir_balance=True, anchor=True, dir_mass='uniform',
                        anchor_weight=0.5):
    """Frozen baseline D4 generator (DE + refine + translation Stage2), then
    D5 selection only by TF_ANCHOR score over the complete candidate pool."""
    Tb, sb, uniq = CG.solve_continuous(
        P, NP, wP, Q, NQ, wQ, seeds=seeds, sigmas=sigmas, seed_init=seed_init,
        trans_bound=trans_bound, maxiter=maxiter, popsize=popsize, n_eval=n_eval,
        n_cand_top=n_cand_top, search_wexp=search_wexp,
        search_wfloor=search_wfloor, sel_wexp=sel_wexp,
        sel_wfloor=sel_wfloor, stage2_top=stage2_top,
        stage2_maxiter=stage2_maxiter, stage2_popsize=stage2_popsize,
        refine_iters=refine_iters, combo_w=combo_w)
    obj = AnchorObjective(P, NP, wP, Q, NQ, wQ, trP=trP, trQ=trQ,
                          n_query=n_query, k_rel=k_rel, bandwidth=bandwidth,
                          sg_old=sg_old, st_old=st_old, orient=orient,
                          dir_balance=dir_balance, anchor=anchor, dir_mass=dir_mass,
                          anchor_weight=anchor_weight)
    scored = [(float(obj.score_T(T)), T) for _, T in uniq]
    scored.sort(key=lambda z: -z[0])
    # dedup exact poses in returned list
    seen = set(); out = []
    for s, T in scored:
        k = np.asarray(T, np.float64).tobytes()
        if k in seen:
            continue
        seen.add(k); out.append((s, T))
    best_s, best_T = out[0]
    return best_T, best_s, out
