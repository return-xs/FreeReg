"""Threshold-free D1-D5 global registration by continuous structural likelihood.

D1/D2/D3 provide continuous feature/normal/edge fields on both sides (no hard
geometric thresholds).  D4 searches SO(3) x R^3 with a smooth, bounded
edge-weighted, signed-normal, bidirectional point-to-plane/point-to-point
Welsch likelihood, using differential evolution and continuous IRLS refinement.
D5 ranks all continuous candidates (including identity) by the same likelihood.
Training-free; uses no GT.
"""
from __future__ import annotations
import time
import numpy as np
from scipy.spatial import cKDTree
from scipy.optimize import differential_evolution
from scipy.spatial.transform import Rotation as Rot

from experiments.freereg_coarsepose import thresholdfree_features as TF
from experiments.freereg_biedge.baseline_fixes import umeyama_points


def build_structural_cloud(D, K, stride=4, maxpts=2500, seed=1):
    """D1 normals + D3 continuous edge weights on a subsampled 3D cloud."""
    feat = TF.local_features(D, K, stride=stride)
    mix = TF.plane_mixture(feat, k_max=6)
    edge = TF.continuous_edge_field(feat, mix)['edge_score']
    vc = feat['vc']
    X = feat['X'][vc].astype(float)
    N = feat['N'][vc].astype(float)
    tr = feat['tangent_res'][vc].astype(float)
    ew = edge[vc].astype(float)
    N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    ew = ew / max(float(ew.max()), 1e-6)
    rs = np.random.RandomState(seed)
    ii = np.sort(rs.choice(len(X), min(maxpts, len(X)), replace=False))
    return X[ii], N[ii], ew[ii], tr[ii]


class ContinuousObjective:
    """Finite-support anisotropic 3D structural likelihood (continuous, no thresholds)."""
    def __init__(self, P, NP, wP, Q, NQ, wQ, n_eval=350,
                 w_exp=2.0, w_floor=0.0, Dt=None, Kt=None, Ds=None, Ks=None,
                 free_w=0.0, free_sig=0.15, tree_workers=1):
        self.P = P; self.NP = NP; self.wP = wP
        self.Q = Q; self.NQ = NQ; self.wQ = wQ
        rs = np.random.RandomState(2)
        ii = rs.choice(len(P), min(n_eval, len(P)), replace=False)
        jj = rs.choice(len(Q), min(n_eval, len(Q)), replace=False)
        self.p = P[ii]; self.n = NP[ii]
        self.q = Q[jj]; self.nq = NQ[jj]
        self.treeQ = cKDTree(Q)
        self.treeP = cKDTree(P)
        self.wP_eff = (w_floor + (1.0 - w_floor) * wP ** w_exp)
        self.wQ_eff = (w_floor + (1.0 - w_floor) * wQ ** w_exp)
        self.wp_eff = self.wP_eff[ii]
        self.wq_eff = self.wQ_eff[jj]
        self.Dt = None if Dt is None else np.asarray(Dt, float)
        self.Kt = None if Kt is None else np.asarray(Kt, float)
        self.Ds = None if Ds is None else np.asarray(Ds, float)
        self.Ks = None if Ks is None else np.asarray(Ks, float)
        self.free_w = float(free_w)
        self.free_sig = float(free_sig)
        self.tree_workers = int(tree_workers)

    def _free_pen(self, pts, weights, D, K, normals=None):
        if D is None or K is None or self.free_w == 0.0:
            return 0.0
        z = pts[:, 2]
        okz = z > 0.05
        zsafe = np.maximum(z, 1e-6)
        u = np.round(pts[:, 0] / zsafe * K[0, 0] + K[0, 2]).astype(int)
        v = np.round(pts[:, 1] / zsafe * K[1, 1] + K[1, 2]).astype(int)
        H, W = D.shape
        inb = okz & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        zobs = np.zeros(len(pts), float)
        zobs[inb] = D[v[inb], u[inb]]
        obs = inb & (zobs > 0.05)
        viol = np.clip(zobs - z, 0.0, None)  # source in front of observed target surface
        pen = np.where(obs, 1.0 - np.exp(-0.5 * (viol / self.free_sig) ** 2), 0.0)
        ws = np.maximum(weights, 0.0)
        if normals is not None:
            rn = np.linalg.norm(pts, axis=1, keepdims=True)
            facing = np.clip(np.sum(normals * (-pts), 1) / np.maximum(rn[:, 0], 1e-6), 0.0, 1.0)
            ws = ws * facing
        sw = float(np.maximum(weights, 0.0).sum())
        return float(np.sum(ws * pen) / sw) if sw > 1e-12 else 0.0

    def _pose(self, x):
        R = Rot.from_rotvec(x[:3]).as_matrix(); t = np.asarray(x[3:6], float)
        logs = float(x[6]) if len(x) >= 7 else 0.0
        return R, t, float(np.exp(logs))

    def score(self, x, sg=0.15, st=0.40):
        R, t, sc = self._pose(x)
        pt = sc * (self.p @ R.T) + t
        d, j = self.treeQ.query(pt, k=1)
        r = pt - self.Q[j]
        rn = np.sum(r * self.NQ[j], 1)
        rt2 = np.maximum(np.sum(r * r, 1) - rn * rn, 0.0)
        al = np.maximum(np.sum((self.n @ R.T) * self.NQ[j], 1), 0.0)
        cw = self.wp_eff * self.wQ_eff[j]
        f3 = np.mean(cw * np.exp(-0.5 * ((rn / sg) ** 2 + rt2 / (st * st))) *
                     (0.2 + 0.8 * al ** 2))
        qs = ((self.q - t) @ R) / max(sc, 1e-6)
        dp, ip = self.treeP.query(qs, k=1)
        rr = qs - self.P[ip]
        rnr = np.sum(rr * self.NP[ip], 1)
        rtr2 = np.maximum(np.sum(rr * rr, 1) - rnr * rnr, 0.0)
        alr = np.maximum(np.sum((self.nq @ R) * self.NP[ip], 1), 0.0)
        cwr = self.wq_eff * self.wP_eff[ip]
        r3 = np.mean(cwr * np.exp(-0.5 * ((rnr / sg) ** 2 + rtr2 / (st * st))) *
                     (0.2 + 0.8 * alr ** 2))
        base = 0.5 * (f3 + r3)
        if self.free_w != 0.0:
            Rinv_q = (self.q - t) @ R
            pen_f = self._free_pen(pt, self.wp_eff, self.Dt, self.Kt, self.n @ R.T)
            pen_r = self._free_pen(Rinv_q, self.wq_eff, self.Ds, self.Ks, self.nq @ R)
            base -= self.free_w * 0.5 * (pen_f + pen_r)
        return float(base)

    def score_batch(self, X, sg=0.15, st=0.40):
        """Vectorized score for M poses (M,6) or (M,7), same formula as score()."""
        X = np.asarray(X, float)
        if X.ndim == 1:
            X = X[None]
        elif X.ndim != 2:
            raise ValueError('X must have shape (M,6|7)')
        if X.shape[1] not in (6, 7):
            raise ValueError('X must have shape (M,6|7)')
        if len(X) == 0:
            return np.zeros(0, float)
        if self.free_w != 0.0:
            return np.array([self.score(x, sg, st) for x in X], float)
        M = len(X)
        R = Rot.from_rotvec(X[:, :3]).as_matrix()            # (M,3,3)
        t = X[:, 3:6]
        logs = X[:, 6] if X.shape[1] >= 7 else np.zeros(M)
        sc = np.exp(logs)
        # forward: source structure points -> target
        pt = sc[:, None, None] * np.einsum('mij,nj->mni', R, self.p) + t[:, None, :]
        _, j = self.treeQ.query(pt.reshape(-1, 3), k=1, workers=self.tree_workers)
        j = j.reshape(M, -1)
        qj = self.Q[j]
        r = pt - qj
        rn = np.sum(r * self.NQ[j], -1)
        rt2 = np.maximum(np.sum(r * r, -1) - rn * rn, 0.0)
        nR = np.einsum('mij,nj->mni', R, self.n)
        al = np.maximum(np.sum(nR * self.NQ[j], -1), 0.0)
        cw = self.wp_eff[None, :] * self.wQ_eff[j]
        f3 = np.mean(cw * np.exp(-0.5 * ((rn / sg) ** 2 + rt2 / (st * st))) *
                     (0.2 + 0.8 * al ** 2), axis=1)
        # reverse: target structure points -> source frame
        diff = self.q[None, :, :] - t[:, None, :]
        qs = np.einsum('mnj,mji->mni', diff, R) / np.maximum(sc[:, None, None], 1e-6)
        _, ip = self.treeP.query(qs.reshape(-1, 3), k=1, workers=self.tree_workers)
        ip = ip.reshape(M, -1)
        rr = qs - self.P[ip]
        rnr = np.sum(rr * self.NP[ip], -1)
        rtr2 = np.maximum(np.sum(rr * rr, -1) - rnr * rnr, 0.0)
        nqR = np.einsum('nj,mji->mni', self.nq, R)
        alr = np.maximum(np.sum(nqR * self.NP[ip], -1), 0.0)
        cwr = self.wq_eff[None, :] * self.wP_eff[ip]
        r3 = np.mean(cwr * np.exp(-0.5 * ((rnr / sg) ** 2 + rtr2 / (st * st))) *
                     (0.2 + 0.8 * alr ** 2), axis=1)
        return 0.5 * (f3 + r3)

    def refine_icp(self, x, iters=25, allow_scale=False):
        R, t, sc = self._pose(x)
        for _ in range(int(iters)):
            Pt = sc * (self.P @ R.T) + t
            d, j = self.treeQ.query(Pt)
            r = Pt - self.Q[j]
            rn = np.sum(r * self.NQ[j], 1)
            rt2 = np.maximum(np.sum(r * r, 1) - rn * rn, 0.0)
            al = np.maximum(np.sum((self.NP @ R.T) * self.NQ[j], 1), 0.0)
            wq = (np.exp(-0.5 * ((rn / 0.15) ** 2 + rt2 / (0.40 ** 2))) *
                  self.wP_eff * self.wQ_eff[j] * (0.2 + 0.8 * al ** 2))
            Qs = ((self.Q - t) @ R) / max(sc, 1e-6)
            dp, ip = self.treeP.query(Qs)
            rr = Qs - self.P[ip]
            rnr = np.sum(rr * self.NP[ip], 1)
            rtr2 = np.maximum(np.sum(rr * rr, 1) - rnr * rnr, 0.0)
            alr = np.maximum(np.sum((self.NQ @ R) * self.NP[ip], 1), 0.0)
            wp = (np.exp(-0.5 * ((rnr / 0.15) ** 2 + rtr2 / (0.40 ** 2))) *
                  self.wQ_eff * self.wP_eff[ip] * (0.2 + 0.8 * alr ** 2))
            A = np.vstack([self.P, self.P[ip]])
            B = np.vstack([self.Q[j], self.Q])
            W = np.concatenate([wq, wp])
            if W.sum() < 1e-12:
                break
            Rn, tn, sn = umeyama_points(A, B, estimate_scale=bool(allow_scale), w=W)
            if not np.isfinite(sn) or sn <= 1e-4:
                break
            R, t, sc = Rn, tn, (float(sn) if allow_scale else sc)
        Tn = np.eye(4); Tn[:3, :3] = sc * R; Tn[:3, 3] = t
        return Tn

    @staticmethod
    def to_x(T):
        sc = float(np.linalg.det(T[:3, :3]) ** (1.0 / 3.0)) if abs(np.linalg.det(T[:3, :3])) > 1e-12 else 1.0
        if sc <= 1e-6:
            sc = 1.0
        R = T[:3, :3] / sc
        return np.concatenate([Rot.from_matrix(R).as_rotvec(), T[:3, 3], [np.log(sc)]])


def solve_continuous(P, NP, wP, Q, NQ, wQ, seeds=(0, 1, 2, 3),
                     sigmas=(0.20, 0.12), seed_init=True, trans_bound=2.0,
                     maxiter=35, popsize=10, n_eval=350, n_cand_top=20,
                     search_wexp=1.0, search_wfloor=0.3,
                     sel_wexp=2.0, sel_wfloor=0.0, stage2_top=10, combo_w=0.05,
                     search_scale=False, scale_bound=0.25,
                     Dt=None, Kt=None, Ds=None, Ks=None, free_w=0.0,
                     sel_n_eval=400, refine_iters=25,
                     stage2_maxiter=25, stage2_popsize=10,
                     coarse_n_eval=0, coarse_maxiter=0, coarse_popsize=0,
                     coarse_sigmas=None,
                     vectorized=False, tree_workers=1,
                     de_updating='immediate'):
    """Two-stage continuous registration.

    Stage 1: robust finite-support likelihood global DE search + weighted ICPr
    (IRLS/Umeyama proposal refinement).
    Stage 2: for top stage2_top rotation/pose candidates, optimize translation
    under the sharper finite-support structural likelihood.
    D5: score every raw/refined/identity/stage-2 candidate with the full composite
    continuous likelihood (sel + combo_w*search) and return top n_cand_top.
    Optional coarse proposal mode (coarse_n_eval/...): only Stage-1 DE uses a
    smaller sampled objective to propose raw candidates; scoring/refinement/
    selection/Stage 2 remain full resolution.  No hard geometric threshold;
    identity is a candidate.  With vectorized=True SciPy forces DE deferred
    updates; de_updating controls scalar DE for controlled ablations.
    """
    obj_search = ContinuousObjective(P, NP, wP, Q, NQ, wQ, n_eval=n_eval,
                                     w_exp=search_wexp, w_floor=search_wfloor,
                                     Dt=Dt, Kt=Kt, Ds=Ds, Ks=Ks, free_w=free_w,
                                     tree_workers=tree_workers)
    obj_sel = ContinuousObjective(P, NP, wP, Q, NQ, wQ, n_eval=sel_n_eval,
                                  w_exp=sel_wexp, w_floor=sel_wfloor,
                                  Dt=Dt, Kt=Kt, Ds=Ds, Ks=Ks, free_w=free_w,
                                  tree_workers=tree_workers)
    hierarchical = int(coarse_n_eval) > 0
    if hierarchical:
        obj_prop = ContinuousObjective(P, NP, wP, Q, NQ, wQ,
                                       n_eval=int(coarse_n_eval),
                                       w_exp=search_wexp, w_floor=search_wfloor,
                                       Dt=Dt, Kt=Kt, Ds=Ds, Ks=Ks, free_w=free_w,
                                       tree_workers=tree_workers)
        st1_maxiter = int(coarse_maxiter) if int(coarse_maxiter) > 0 else maxiter
        st1_popsize = int(coarse_popsize) if int(coarse_popsize) > 0 else popsize
        sig_list = tuple(coarse_sigmas) if coarse_sigmas is not None else tuple(sigmas)
    else:
        obj_prop = obj_search
        st1_maxiter = maxiter
        st1_popsize = popsize
        sig_list = tuple(sigmas)
    x_id = np.zeros(6)
    cands = [(obj_sel.score(x_id), np.eye(4))]
    for seed in seeds:
        for sg in sig_list:
            bounds = [(-np.pi, np.pi)] * 3 + [(-trans_bound, trans_bound)] * 3
            if search_scale:
                bounds = bounds + [(-scale_bound, scale_bound)]
            dim = 7 if search_scale else 6
            if seed_init:
                popsize_eff = max(int(st1_popsize), 1) * dim
                init = np.empty((popsize_eff, dim))
                init[0] = 0.0
                rng_i = np.random.RandomState(seed * 17 + int(sg * 1000))
                for k in range(1, popsize_eff):
                    init[k, :3] = rng_i.uniform(-np.pi, np.pi, 3)
                    init[k, 3:6] = rng_i.uniform(-trans_bound, trans_bound, 3)
                    if search_scale:
                        init[k, 6] = rng_i.uniform(-scale_bound, scale_bound)
                step = max(3, popsize_eff // 6)
                for k in range(1, popsize_eff, step):
                    init[k, :3] = rng_i.normal(0, 0.15, 3)
                    init[k, 3:6] = rng_i.normal(0, 0.15, 3)
                    if search_scale:
                        init[k, 6] = rng_i.normal(0, 0.06)
                kwargs = dict(init=init, seed=int(seed * 101 + int(sg * 1000)))
            else:
                kwargs = dict(seed=seed)
            if vectorized:
                def _batch_stage1(X, s=sg):
                    X = np.asarray(X, float)
                    if X.ndim == 2:
                        X = X.T
                    return -obj_prop.score_batch(X, s)
                res = differential_evolution(
                    _batch_stage1, bounds=bounds,
                    maxiter=st1_maxiter, popsize=st1_popsize, tol=1e-3,
                    mutation=(0.5, 1.0), recombination=0.7, polish=False,
                    vectorized=True, updating='deferred', workers=1, **kwargs)
            else:
                res = differential_evolution(
                    lambda x, s=sg: -obj_prop.score(x, s), bounds=bounds,
                    maxiter=st1_maxiter, popsize=st1_popsize, tol=1e-3,
                    mutation=(0.5, 1.0), recombination=0.7, polish=False,
                    updating=de_updating, workers=1, **kwargs)
            T = np.eye(4)
            sc0 = float(np.exp(res.x[6])) if search_scale and len(res.x) >= 7 else 1.0
            T[:3, :3] = sc0 * Rot.from_rotvec(res.x[:3]).as_matrix(); T[:3, 3] = res.x[3:6]
            # raw proposal retained for D5 composite selection
            cands.append((obj_sel.score(res.x), T))
            # weighted ICP/Umeyama proposal refinement (full structural points)
            Tr = obj_search.refine_icp(res.x, iters=refine_iters, allow_scale=search_scale)
            xr = obj_search.to_x(Tr)
            cands.append((obj_sel.score(xr), Tr))
    cands.sort(key=lambda z: -z[0])
    # stage2 rotation/pose candidates allocated by full sharp score only;
    # all raw/refined/identity candidates stay in the D5 pool.
    stage2_src = cands[:max(1, int(stage2_top))]
    final = []
    for ci, (_, T) in enumerate(stage2_src):
        det = abs(np.linalg.det(T[:3, :3]))
        sc_t = float(det ** (1.0 / 3.0)) if det > 1e-12 else 1.0
        if sc_t <= 1e-6:
            sc_t = 1.0
        rv = Rot.from_matrix(T[:3, :3] / sc_t).as_rotvec()
        if search_scale:
            def ev_t(z, rv=rv):
                return -obj_sel.score(np.concatenate([rv, z[:3], [z[3]]]))
            bnds = [(-trans_bound, trans_bound)] * 3 + [(-scale_bound, scale_bound)]
            res = differential_evolution(ev_t, bnds, maxiter=stage2_maxiter,
                                         popsize=stage2_popsize, seed=ci, polish=False,
                                         tol=1e-3, updating=de_updating)
            Tn = np.eye(4)
            Tn[:3, :3] = float(np.exp(res.x[3])) * Rot.from_rotvec(rv).as_matrix()
            Tn[:3, 3] = res.x[:3]
        else:
            if vectorized:
                def ev_t_batch(Z, rv=rv):
                    Z = np.asarray(Z, float)
                    if Z.ndim == 2:
                        Z = Z.T
                    else:
                        Z = Z[None]
                    X = np.column_stack([np.tile(rv, (len(Z), 1)), Z])
                    return -obj_sel.score_batch(X)
                res = differential_evolution(ev_t_batch,
                                             [(-trans_bound, trans_bound)] * 3,
                                             maxiter=stage2_maxiter, popsize=stage2_popsize,
                                             seed=ci, polish=False, tol=1e-3,
                                             vectorized=True, updating='deferred')
            else:
                def ev_t(z, rv=rv):
                    return -obj_sel.score(np.concatenate([rv, z]))
                res = differential_evolution(ev_t,
                                             [(-trans_bound, trans_bound)] * 3,
                                             maxiter=stage2_maxiter, popsize=stage2_popsize,
                                             seed=ci, polish=False, tol=1e-3,
                                             updating=de_updating)
            Tn = np.eye(4); Tn[:3, :3] = T[:3, :3]; Tn[:3, 3] = res.x
        final.append(Tn)
    # D5: all raw/refined/identity candidates + stage2 translations compete under
    # the same full composite continuous likelihood.
    scored = []
    for T in final + [T for _, T in cands]:
        x = obj_sel.to_x(T)
        sc = obj_sel.score(x) + combo_w * obj_search.score(x)
        scored.append((float(sc), T))
    scored.sort(key=lambda z: -z[0])
    uniq = scored[:int(n_cand_top)]
    best_sc, best_T = uniq[0]
    return best_T, best_sc, uniq
