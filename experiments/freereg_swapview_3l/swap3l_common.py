"""SwapView-3L: three same-camera continuous structural quasi-likelihoods.

No training, no GT at inference, no hard threshold classification, no z-score
or per-channel fixed weights.  See idea-stage/SWAPVIEW_3L_PLAN_20261222.md.

Three views under candidate T_s2t (source camera -> target camera):
  L_native : fixed native source obs vs fixed native target obs (fwd+bwd)
  L_srcview: fixed native source queries vs target cloud re-rendered in K_s
  L_tgtview: fixed native target queries vs source DA3 cloud re-rendered in K_t

All three use the same nearest-neighbour anisotropic Welsch structural kernel
and fixed query denominators.  The objective is non-smooth in T because
rendering/D1-D3 contain pixel rounding and BIC/rank operations; D4 therefore
uses a derivative-free pattern search that re-evaluates full J3 every step.
"""
from __future__ import annotations
import hashlib, json, time
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot

from experiments.freereg_swapview.swapview_common import (
    get_K, paths, source_cloud_from_depth, render_raw_depth_ids,
)
from experiments.freereg_swapview.d1d3_core import compute_d1_d3_fields

ROOT = Path('/home/data/return/paper_exam/FreeReg')
VERSION = 'swapview_3l_v3_20261222'
STRIDE = 4
RADIUS = 2
CONF_RATIO = 3.5
SIGMA_G = 0.15
SIGMA_T = 0.40
REGIMES = {
    'sel': dict(n_query=400, w_exp=2.0, w_floor=0.0),
    'search': dict(n_query=350, w_exp=1.0, w_floor=0.3),
}
QUERY_SEED = 0
KERNEL_BIAS = 0.2
KERNEL_ALIGN = 0.8
LOG_ZERO = -np.inf


def _unit_normals(N):
    N = np.asarray(N, np.float64)
    nn = np.linalg.norm(N, axis=1, keepdims=True)
    return np.where(nn > 1e-12, N / np.maximum(nn, 1e-12), 0.0)


def build_structural_observation(D, K, stride=STRIDE, support=None,
                                  spacing_px=None, conf_ratio=CONF_RATIO):
    """Continuous structural observation from raw depth (no fill).

    Returns points, unit normals, continuous weights w in [0,1], plus meta.
    Holes remain invalid and never receive invented structure.
    """
    D = np.asarray(D, np.float32)
    H, W = D.shape
    valid = np.isfinite(D) & (D > 0.0)
    if support is None:
        support = valid
    else:
        support = np.asarray(support, bool)
    if spacing_px is None:
        spacing_px = 1.0
    spacing_px = max(float(spacing_px), 1e-6)
    dist = ndi.distance_transform_edt(~support).astype(np.float64)
    conf_full = np.exp(-0.5 * (dist / max(float(conf_ratio) * spacing_px, 1e-9)) ** 2)
    feat, raw_edge = compute_d1_d3_fields(D, K, stride=int(stride))
    vc = np.asarray(feat['vc'], bool)
    ys = np.asarray(feat['ys0'], int); xs = np.asarray(feat['xs0'], int)
    conf_c = conf_full[np.ix_(ys, xs)].astype(np.float64)
    edge_c = np.clip(np.asarray(raw_edge, np.float64), 0.0, 1.0)
    w_grid = np.where(vc, edge_c * conf_c, 0.0)
    X = np.asarray(feat['X'], np.float64)[vc]
    N = _unit_normals(np.asarray(feat['N'], np.float64)[vc])
    w = np.clip(w_grid[vc], 0.0, 1.0)
    xx, yy = np.meshgrid(xs, ys, indexing='xy')
    UV = np.stack([xx, yy], axis=-1).astype(np.float64)[vc]
    ok = np.isfinite(X).all(1) & np.isfinite(N).all(1) & np.isfinite(w) & np.isfinite(UV).all(1)
    X = X[ok]; N = N[ok]; w = w[ok]; UV = UV[ok]
    # deterministic order is grid order; keep provenance index for diagnostics
    meta = dict(
        n_points=int(len(X)), support_frac=float(np.mean(support)),
        valid_coarse_frac=float(np.mean(vc)), spacing_px=float(spacing_px),
        weight_sum=float(w.sum()), weight_max=float(w.max()) if len(w) else 0.0,
        conf_ratio=float(conf_ratio), no_fill=True,
    )
    return dict(X=X, N=N, w=w, UV=UV, meta=meta)


def render_and_observe(cloud, K, H, W, radius=RADIUS, stride=STRIDE,
                       conf_ratio=CONF_RATIO, return_render=False):
    """Raw z-buffer render (no fill) + D1-D3 structural observation."""
    C = np.asarray(cloud, np.float64)
    if C.ndim != 2 or C.shape[1] != 3:
        raise ValueError('cloud must be (N,3)')
    D, supp, spacing, win_id, coll = render_raw_depth_ids(
        C, K, H, W, radius=int(radius))
    obs = build_structural_observation(
        D, K, stride=stride, support=supp, spacing_px=spacing,
        conf_ratio=conf_ratio)
    ok_ids = np.asarray(win_id)[np.asarray(win_id) >= 0]
    obs['meta'].update(dict(
        render_radius_px=int(radius), render_splat=True,
        no_hole_fill=True,
        render_splat_note='raw z-buffer with radius splat; no post-render hole filling',
        winner_id_unique=int(len(np.unique(ok_ids))),
        winner_id_total=int(len(ok_ids)),
        winner_id_hash=hashlib.sha256(
            np.ascontiguousarray(win_id, np.int32).tobytes()).hexdigest()[:16],
        spacing_px=float(spacing),
    ))
    # Per-point source provenance: coarse UV already in obs['UV']; attach
    # original cloud point index for rendered observations when available.
    uv = obs['UV']
    # winner ID at each coarse pixel; use rounded original coarse coordinates
    pid_grid = np.asarray(win_id, np.int64)
    u_int = np.rint(uv[:, 0]).astype(np.int64)
    v_int = np.rint(uv[:, 1]).astype(np.int64)
    ok_uv = (u_int >= 0) & (u_int < W) & (v_int >= 0) & (v_int < H)
    pid = np.full(len(uv), -1, np.int64)
    pid[ok_uv] = pid_grid[v_int[ok_uv], u_int[ok_uv]]
    obs['pid'] = pid
    obs['meta'].update(dict(
        pid_valid_frac=float((pid >= 0).mean()) if len(pid) else 0.0,
        pid_points=int((pid >= 0).sum()),
        uv_min=([float(uv[:, 0].min()), float(uv[:, 1].min())] if len(uv) else None),
        uv_max=([float(uv[:, 0].max()), float(uv[:, 1].max())] if len(uv) else None),
    ))
    if return_render:
        obs['_render'] = dict(D=D, support=supp, spacing=float(spacing),
                              win_id=win_id, collision=int(coll.sum()))
    return obs


def sample_query(obs, n, seed=QUERY_SEED):
    """Fixed deterministic query subset (same for every candidate pose)."""
    X = np.asarray(obs['X'], np.float64); N = np.asarray(obs['N'], np.float64)
    w = np.asarray(obs['w'], np.float64)
    m = len(X)
    n_use = int(min(int(n), m))
    if n_use == 0:
        idx = np.zeros(0, np.int64)
    else:
        rs = np.random.RandomState(int(seed))
        idx = np.sort(rs.choice(m, n_use, replace=False)).astype(np.int64)
    UV = obs.get('UV')
    UV = (np.asarray(UV, np.float64)[idx] if UV is not None
          else np.full((len(idx), 2), np.nan))
    pid = obs.get('pid')
    pid = (np.asarray(pid, np.int64)[idx] if pid is not None
           else np.full(len(idx), -1, np.int64))
    return dict(X=X[idx], N=N[idx], w=w[idx], UV=UV, pid=pid, idx=idx,
                n_total=int(n_use), n_source=int(m))


def effective_weight(w, w_exp, w_floor):
    w = np.clip(np.asarray(w, np.float64), 0.0, 1.0)
    return float(w_floor) + (1.0 - float(w_floor)) * (w ** float(w_exp))


def _logsumexp_terms(terms, denominator_n):
    terms = np.asarray(terms, np.float64)
    if len(terms) == 0:
        return LOG_ZERO
    finite = np.isfinite(terms)
    if not finite.any():
        return LOG_ZERO
    m = float(np.max(terms[finite]))
    s = float(np.sum(np.exp(terms[finite] - m)))
    return float(m + np.log(s) - np.log(max(float(denominator_n), 1.0)))


def kernel_nearest_details(query, target_obs, regime, sigma_g=SIGMA_G,
                           sigma_t=SIGMA_T, tree=None):
    """Per-query nearest-neighbour kernel terms (shared by scoring/diagnostics)."""
    Xq = np.asarray(query['X'], np.float64)
    Nq = np.asarray(query['N'], np.float64)
    wq = np.asarray(query['w'], np.float64)
    Xt = np.asarray(target_obs['X'], np.float64)
    Nt = np.asarray(target_obs['N'], np.float64)
    wt = np.asarray(target_obs['w'], np.float64)
    n_q = len(Xq)
    if n_q == 0 or len(Xt) == 0:
        return dict(logL=float(LOG_ZERO), j=np.full(n_q, -1, np.int64),
                    logk=np.full(n_q, np.nan), terms=np.full(n_q, LOG_ZERO),
                    response=np.zeros(n_q), n_q=n_q)
    if tree is None:
        tree = cKDTree(Xt)
    d, j = tree.query(Xq, k=1)
    r = Xq - Xt[j]
    m = Nt[j]
    rn = np.sum(r * m, axis=1)
    rr = np.sum(r * r, axis=1)
    rt2 = np.maximum(rr - rn * rn, 0.0)
    al = np.maximum(np.sum(Nq * m, axis=1), 0.0)
    logk = (-0.5 * ((rn / float(sigma_g)) ** 2 +
                     rt2 / (float(sigma_t) ** 2)) +
            np.log(KERNEL_BIAS + KERNEL_ALIGN * al * al))
    wq_eff = effective_weight(wq, regime['w_exp'], regime['w_floor'])
    wt_eff = effective_weight(wt[j], regime['w_exp'], regime['w_floor'])
    with np.errstate(divide='ignore', invalid='ignore'):
        terms = (np.log(wq_eff) + np.log(wt_eff) + logk)
    valid = (np.isfinite(wq_eff) & np.isfinite(wt_eff) &
             (wq_eff > 0.0) & (wt_eff > 0.0))
    terms = np.where(valid, terms, LOG_ZERO)
    response = np.where(np.isfinite(terms), np.exp(terms), 0.0)
    logL = _logsumexp_terms(terms, n_q)
    return dict(logL=float(logL), j=j.astype(np.int64), logk=logk,
                terms=terms, response=response, n_q=max(n_q, 1))


def log_kernel_nearest(query, target_obs, regime, sigma_g=SIGMA_G,
                       sigma_t=SIGMA_T, tree=None):
    """Log of fixed-query continuous structural quasi-likelihood.

    query: dict with X,N,w fixed; target_obs: observation containing X,N,w.
    Denominator is len(query.X) fixed for the pair/regime, never target count.
    """
    return kernel_nearest_details(query, target_obs, regime, sigma_g,
                                  sigma_t, tree)['logL']



def view_soft_proposal(engine, T, view, regime='search',
                       weight_mode='response', seed=0):
    """One weighted rigid proposal from local soft correspondences of a view.

    view in {'native_fwd','native_bwd','srcview','tgtview'}.
    weight_mode in {'response','uniform','shuffle'} (shuffle is negative control:
    preserves matched point sets/response weights but permutes query-point pairing).
    Empty observations / invalid index paths return valid=False (never raise).
    Proposals are candidates only; caller must evaluate full J3.
    """
    from experiments.freereg_biedge.baseline_fixes import umeyama_points

    T = np.asarray(T, np.float64)
    Tinv = _inv_se3(T)
    reg = REGIMES[regime]
    def _empty(reason, det=None):
        return dict(view=view, weight_mode=weight_mode, regime=regime,
                    logL=float(det['logL']) if det is not None else float(LOG_ZERO),
                    n_query=int(det.get('n_q', 0)) if det is not None else 0,
                    n_matched=0, valid=False, reason=reason)
    def _bad_j(det):
        return len(det.get('j', [])) == 0 or bool(np.any(det['j'] < 0))

    if view == 'native_fwd':
        q0 = engine.queries_s[regime]
        if len(q0['X']) == 0 or len(engine.obs_t['X']) == 0:
            return _empty('empty_observation')
        q = dict(X=_apply_T_points(q0['X'], T),
                 N=_apply_T_normals(q0['N'], T), w=q0['w'])
        det = kernel_nearest_details(q, engine.obs_t, reg,
                                     tree=engine.tree_t)
        if _bad_j(det):
            return _empty('empty_observation', det)
        j = det['j']
        pid = np.asarray(engine.obs_t.get('pid', np.full(len(engine.obs_t['X']), -1)), np.int64)[j]
        ok = pid >= 0
        if not ok.any():
            return _empty('no_valid_pid', det)
        A = np.asarray(q0['X'], float)[ok]
        B = np.asarray(engine.Q, float)[pid[ok]]
        resp = np.asarray(det['response'], float)[ok]
    elif view == 'native_bwd':
        q0 = engine.queries_t[regime]
        if len(q0['X']) == 0 or len(engine.obs_s['X']) == 0:
            return _empty('empty_observation')
        q = dict(X=_apply_T_points(q0['X'], Tinv),
                 N=_apply_T_normals(q0['N'], Tinv), w=q0['w'])
        det = kernel_nearest_details(q, engine.obs_s, reg,
                                     tree=engine.tree_s)
        if _bad_j(det):
            return _empty('empty_observation', det)
        j = det['j']
        ok = np.ones(len(j), bool)
        A = np.asarray(engine.obs_s['X'], float)[j[ok]]
        B = np.asarray(q0['X'], float)[ok]
        resp = np.asarray(det['response'], float)[ok]
    elif view == 'srcview':
        obs_sw = engine._swapped_target_in_source(T)
        q0 = engine.queries_s[regime]
        if len(obs_sw['X']) == 0 or len(q0['X']) == 0:
            return _empty('empty_swap_observation')
        det = kernel_nearest_details(q0, obs_sw, reg)
        if _bad_j(det):
            return _empty('empty_swap_observation', det)
        j = det['j']
        pid = np.asarray(obs_sw.get('pid', np.full(len(obs_sw['X']), -1)), np.int64)[j]
        ok = pid >= 0
        if not ok.any():
            return _empty('no_valid_pid', det)
        A = np.asarray(q0['X'], float)[ok]
        B = np.asarray(engine.Q, float)[pid[ok]]
        resp = np.asarray(det['response'], float)[ok]
    elif view == 'tgtview':
        obs_sw = engine._swapped_source_in_target(T)
        q0 = engine.queries_t[regime]
        if len(obs_sw['X']) == 0 or len(q0['X']) == 0:
            return _empty('empty_swap_observation')
        det = kernel_nearest_details(q0, obs_sw, reg)
        if _bad_j(det):
            return _empty('empty_swap_observation', det)
        j = det['j']
        pid = np.asarray(obs_sw.get('pid', np.full(len(obs_sw['X']), -1)), np.int64)[j]
        ok = pid >= 0
        if not ok.any():
            return _empty('no_valid_pid', det)
        A = np.asarray(engine.C_s, float)[pid[ok]]
        B = np.asarray(q0['X'], float)[ok]
        resp = np.asarray(det['response'], float)[ok]
    else:
        raise ValueError('unknown view ' + str(view))

    base = dict(view=view, weight_mode=weight_mode, regime=regime,
                logL=float(det['logL']), n_query=int(det['n_q']),
                n_matched=int(len(A)))
    if len(A) < 4:
        return dict(base, valid=False, reason='fewer_than_4_matches')
    if weight_mode == 'uniform':
        w = np.ones(len(A), float)
    elif weight_mode == 'response':
        w = np.maximum(np.asarray(resp, float), 0.0)
    elif weight_mode == 'shuffle':
        w = np.maximum(np.asarray(resp, float), 0.0)
        rs = np.random.RandomState(int(seed))
        perm = rs.permutation(len(A))
        # permute target side pairing only; point sets & weight multiset unchanged
        B = B[perm]
    else:
        raise ValueError('unknown weight_mode ' + str(weight_mode))
    if not np.isfinite(w).all() or w.sum() <= 0 or np.sum(w * w) <= 0:
        return dict(base, valid=False, reason='zero_weight')
    try:
        R, t, sc = umeyama_points(A, B, estimate_scale=False, w=w)
        Tp = np.eye(4); Tp[:3, :3] = R; Tp[:3, 3] = t
        if not valid_pose(Tp):
            return dict(base, valid=False, reason='invalid_T')
        rmse = float(np.sqrt(np.average(
            np.sum((A @ R.T + t - B) ** 2, axis=1), weights=w)))
    except Exception as e:
        return dict(base, valid=False, reason='umeyama:' + str(e))
    return dict(base, valid=True, T=Tp.tolist(), T_prop=Tp.tolist(),
                T_rmse=rmse, weight_sum=float(w.sum()))

def logaddexp2(a, b):
    """log(0.5*exp(a)+0.5*exp(b)) robustly."""
    a = float(a); b = float(b)
    if not np.isfinite(a) and not np.isfinite(b):
        return float(LOG_ZERO)
    if not np.isfinite(a):
        return float(b + np.log(0.5))
    if not np.isfinite(b):
        return float(a + np.log(0.5))
    m = max(a, b)
    return float(m + np.log(0.5 * (np.exp(a - m) + np.exp(b - m))))


def _inv_se3(T):
    T = np.asarray(T, np.float64)
    R = T[:3, :3]; t = T[:3, 3]
    Ti = np.eye(4)
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -R.T @ t
    return Ti


def _apply_T_points(X, T):
    T = np.asarray(T, np.float64)
    return np.asarray(X, np.float64) @ T[:3, :3].T + T[:3, 3]


def _apply_T_normals(N, T):
    T = np.asarray(T, np.float64)
    return np.asarray(N, np.float64) @ T[:3, :3].T


class Swap3LEngine:
    """Precomputes native observations and evaluates full SwapView-3L at T."""
    def __init__(self, row, dataset, stride=STRIDE, radius=RADIUS,
                 conf_ratio=CONF_RATIO, sigma_g=SIGMA_G, sigma_t=SIGMA_T,
                 query_seed=QUERY_SEED, K_s=None, K_t=None):
        self.row = row; self.dataset = dataset
        self.stride = int(stride); self.radius = int(radius)
        self.conf_ratio = float(conf_ratio)
        self.sigma_g = float(sigma_g); self.sigma_t = float(sigma_t)
        self.query_seed = int(query_seed)
        pp = paths(dataset, row)
        self.K_s = np.asarray(get_K(dataset, row) if K_s is None else K_s, np.float64)
        self.K_t = np.asarray(get_K(dataset, row) if K_t is None else K_t, np.float64)
        self.D_s = np.load(pp['source_da3']).astype(np.float32)
        self.Q = np.load(row['target_cloud']).astype(np.float64)
        self.H, self.W = self.D_s.shape
        if self.K_s.shape != (3, 3) or self.K_t.shape != (3, 3):
            raise ValueError('invalid K_s/K_t shape')
        # Native observations: raw/no fill.
        self.obs_s = build_structural_observation(
            self.D_s, self.K_s, stride=self.stride,
            support=np.isfinite(self.D_s) & (self.D_s > 0), spacing_px=1.0,
            conf_ratio=self.conf_ratio)
        self.obs_t = render_and_observe(
            self.Q, self.K_t, self.H, self.W, radius=self.radius,
            stride=self.stride, conf_ratio=self.conf_ratio, return_render=True)
        self.C_s = source_cloud_from_depth(self.D_s, self.K_s, stride=1)
        self._init_render = 1   # native target raw render
        self._init_d1d3 = 2     # source native + target native D1-D3
        self._setup_engine()

    @classmethod
    def from_components(cls, obs_s, obs_t, C_s, K_s, K_t, H, W,
                        stride=STRIDE, radius=RADIUS, conf_ratio=CONF_RATIO,
                        sigma_g=SIGMA_G, sigma_t=SIGMA_T,
                        query_seed=QUERY_SEED, dataset='synthetic'):
        """Build an engine from prebuilt native observations (unit tests)."""
        obj = cls.__new__(cls)
        obj.row = None; obj.dataset = dataset
        obj.stride = int(stride); obj.radius = int(radius)
        obj.conf_ratio = float(conf_ratio)
        obj.sigma_g = float(sigma_g); obj.sigma_t = float(sigma_t)
        obj.query_seed = int(query_seed)
        obj.K_s = np.asarray(K_s, np.float64)
        obj.K_t = np.asarray(K_t, np.float64)
        obj.D_s = None; obj.Q = None
        obj.H = int(H); obj.W = int(W)
        obj.obs_s = obs_s; obj.obs_t = obs_t
        obj.C_s = np.asarray(C_s, np.float64)
        obj._init_render = 0
        obj._init_d1d3 = 0
        obj._setup_engine()
        return obj

    def _setup_engine(self):
        # Fixed query subsets per regime.
        self.queries_s = {a: sample_query(self.obs_s, r['n_query'], self.query_seed)
                          for a, r in REGIMES.items()}
        self.queries_t = {a: sample_query(self.obs_t, r['n_query'], self.query_seed + 1)
                          for a, r in REGIMES.items()}
        self.tree_s = cKDTree(self.obs_s['X'])
        self.tree_t = cKDTree(self.obs_t['X'])
        self.n_eval = 0
        self.n_render = int(getattr(self, '_init_render', 0))
        self.n_d1d3 = int(getattr(self, '_init_d1d3', 0))
        self.eval_seconds = 0.0

    def _swapped_target_in_source(self, T):
        Tinv = _inv_se3(T)
        Q_s = _apply_T_points(self.Q, Tinv)
        self.n_render += 1; self.n_d1d3 += 1
        return render_and_observe(
            Q_s, self.K_s, self.H, self.W, radius=self.radius,
            stride=self.stride, conf_ratio=self.conf_ratio)

    def _swapped_source_in_target(self, T):
        Cs_t = _apply_T_points(self.C_s, T)
        self.n_render += 1; self.n_d1d3 += 1
        return render_and_observe(
            Cs_t, self.K_t, self.H, self.W, radius=self.radius,
            stride=self.stride, conf_ratio=self.conf_ratio)

    def evaluate(self, T, regimes=('sel', 'search')):
        """Return full three-view logs under requested regimes at candidate T."""
        T = np.asarray(T, np.float64)
        if T.shape != (4, 4) or not np.isfinite(T).all():
            raise ValueError('T must be finite 4x4')
        t0 = time.time()
        self.n_eval += 1
        Tinv = _inv_se3(T)
        obs_sw_t2s = self._swapped_target_in_source(T)
        obs_sw_s2t = self._swapped_source_in_target(T)
        out = dict(T=T.copy(), regimes={}, meta=dict(
            T_s2t=True,
            swap_t2s_points=int(len(obs_sw_t2s['X'])),
            swap_s2t_points=int(len(obs_sw_s2t['X'])),
            swap_t2s_weight_sum=float(obs_sw_t2s['w'].sum()),
            swap_s2t_weight_sum=float(obs_sw_s2t['w'].sum()),
            swap_t2s_winner_id_unique=obs_sw_t2s['meta'].get('winner_id_unique'),
            swap_s2t_winner_id_unique=obs_sw_s2t['meta'].get('winner_id_unique'),
            swap_t2s_winner_id_hash=obs_sw_t2s['meta'].get('winner_id_hash'),
            swap_s2t_winner_id_hash=obs_sw_s2t['meta'].get('winner_id_hash'),
            no_hole_fill=True, render_splat=True,
            render_radius_px=int(self.radius),
        ))
        for a in regimes:
            if a not in REGIMES:
                raise ValueError('unknown regime ' + str(a))
            reg = REGIMES[a]
            qs = self.queries_s[a]; qt = self.queries_t[a]
            # native forward: source query fixed, transformed by T -> target obs
            qs_f = dict(X=_apply_T_points(qs['X'], T),
                        N=_apply_T_normals(qs['N'], T), w=qs['w'],
                        idx=qs['idx'], n_total=qs['n_total'],
                        n_source=qs['n_source'])
            ln_fwd = log_kernel_nearest(qs_f, self.obs_t, reg,
                                        self.sigma_g, self.sigma_t,
                                        tree=self.tree_t)
            # native backward: target query transformed T^-1 -> source obs
            qt_b = dict(X=_apply_T_points(qt['X'], Tinv),
                        N=_apply_T_normals(qt['N'], Tinv), w=qt['w'],
                        idx=qt['idx'], n_total=qt['n_total'],
                        n_source=qt['n_source'])
            ln_bwd = log_kernel_nearest(qt_b, self.obs_s, reg,
                                        self.sigma_g, self.sigma_t,
                                        tree=self.tree_s)
            ln = logaddexp2(ln_fwd, ln_bwd)
            # source-camera view: fixed native source query vs swapped target
            ls = log_kernel_nearest(qs, obs_sw_t2s, reg,
                                    self.sigma_g, self.sigma_t)
            # target-camera view: fixed native target query vs swapped source
            lt = log_kernel_nearest(qt, obs_sw_s2t, reg,
                                    self.sigma_g, self.sigma_t)
            j3 = (ln + ls + lt) / 3.0
            out['regimes'][a] = dict(
                log_native=float(ln), log_native_fwd=float(ln_fwd),
                log_native_bwd=float(ln_bwd),
                log_srcview=float(ls), log_tgtview=float(lt),
                J3=float(j3),
                regime=dict(reg))
        self.eval_seconds += time.time() - t0
        return out

    def score_search(self, res):
        return float(res['regimes']['search']['J3'])

    def score_d5(self, res):
        # Equal-weight sum over the two original D5 regimes; no fixed 0.05.
        return float(sum(res['regimes'][a]['J3'] for a in ('sel', 'search')))
    def meta(self):
        return dict(version=VERSION, dataset=self.dataset,
                    stride=self.stride, radius=self.radius,
                    conf_ratio=self.conf_ratio,
                    sigma_g=self.sigma_g, sigma_t=self.sigma_t,
                    regimes=REGIMES, query_seed=self.query_seed,
                    K_s=self.K_s.tolist(), K_t=self.K_t.tolist(),
                    H=int(self.H), W=int(self.W),
                    obs_s=self.obs_s['meta'], obs_t=self.obs_t['meta'],
                    n_source_full_cloud=int(len(self.C_s)),
                    no_fill=True, training_free=True)


def perturb_pose(T, axis, delta_rot_deg, delta_trans):
    """Right-multiply small local rotation or add translation."""
    T = np.asarray(T, np.float64).copy()
    if axis < 3:
        rv = np.zeros(3); rv[int(axis)] = np.deg2rad(float(delta_rot_deg))
        T[:3, :3] = T[:3, :3] @ Rot.from_rotvec(rv).as_matrix()
    else:
        T[:3, 3] += np.array([0.0, 0.0, 0.0]);
        T[int(axis) - 3, 3] += float(delta_trans)
    return T


def _regimes_summary(res):
    out = {}
    for a, d in res['regimes'].items():
        out[a] = {k: float(v) for k, v in d.items() if k != 'regime'}
    return out


def pattern_search_l3(engine, T0, max_evals=24,
                      rot_steps_deg=(4.0, 2.0),
                      trans_steps_m=(0.10, 0.05),
                      regime='search', initial_res=None,
                      eval_regimes=('sel', 'search'),
                      seed_proposals=None):
    """Derivative-free pattern search on the real full J3 objective.

    Every neighbor evaluation re-renders both swapped views and recomputes
    D1-D3 + all three likelihoods via engine.evaluate().  No proxy score.
    Acceptance uses regime (default search); both regimes are evaluated on the
    same observation so D5 selection needs no extra render.

    Budget is split across the configured (rotation, translation) scales so
    that every configured scale is actually visited (unless max_evals is
    smaller than the number of scales).  All attempted (accepted or rejected)
    probes, per-probe seconds, and the accepted checkpoints are returned.
    """
    best_T = np.asarray(T0, np.float64).copy()
    if initial_res is None:
        t_init0 = time.time()
        best_res = engine.evaluate(best_T, regimes=eval_regimes)
        init_sec = time.time() - t_init0
    else:
        best_res = initial_res
        init_sec = 0.0
    best_score = float(best_res['regimes'][regime]['J3'])
    n_evals = 0
    scales = list(zip(rot_steps_deg, trans_steps_m))
    if not scales:
        raise ValueError('at least one scale is required')
    # Deterministic axis/sign order: six axes at -, then six axes at +.
    directions = [(int(ax), float(sg)) for ax in range(6) for sg in (-1.0, 1.0)]
    accepted = [dict(step=0, kind='initial', score=best_score,
                     T=best_T.tolist(), seconds=float(init_sec),
                     regimes=_regimes_summary(best_res),
                     logs={k: v for k, v in best_res['regimes'][regime].items()
                           if k != 'regime'})]
    history = []
    scales_executed = []
    budget = int(max_evals)
    # Optional region-position proposals consume the same fixed full-J3 budget
    # before axial probes; every evaluated proposal is recorded and later enters
    # the D5 candidate pool (including D4-rejected probes).
    for pi, prop in enumerate(list(seed_proposals or [])):
        if n_evals >= budget:
            break
        if not prop.get('valid', False) or prop.get('T_prop') is None:
            continue
        T_new = np.asarray(prop['T_prop'], np.float64)
        t_eval0 = time.time()
        res = engine.evaluate(T_new, regimes=eval_regimes)
        dt = time.time() - t_eval0
        n_evals += 1
        sc = float(res['regimes'][regime]['J3'])
        improve = bool(np.isfinite(sc) and sc > best_score)
        hist = dict(
            step=n_evals, scale_index=-1, kind='region_proposal',
            view=prop.get('view'), weight_mode=prop.get('weight_mode'),
            seed_index=int(pi), score=sc, accepted=improve,
            seconds=float(dt), T=T_new.tolist(),
            regimes=_regimes_summary(res),
            proposal_meta=dict(
                n_matched=prop.get('n_matched'),
                T_rmse=prop.get('T_rmse'),
                weight_sum=prop.get('weight_sum')))
        history.append(hist)
        if improve:
            best_T = T_new; best_res = res; best_score = sc
            accepted.append(dict(
                step=n_evals, kind='region_proposal',
                view=prop.get('view'), weight_mode=prop.get('weight_mode'),
                seed_index=int(pi), score=sc, T=T_new.tolist(),
                seconds=float(dt), regimes=_regimes_summary(res),
                logs={k: v for k, v in res['regimes'][regime].items()
                      if k != 'regime'}))
    for si, (r_step, t_step) in enumerate(scales):
        remaining = budget - n_evals
        if remaining <= 0:
            break
        scales_left = len(scales) - si
        quota = max(1, remaining // max(scales_left, 1))
        quota = min(quota, remaining, len(directions))
        if quota <= 0:
            continue
        executed_here = 0
        for axis, sign in directions[:quota]:
            if axis < 3:
                T_new = perturb_pose(best_T, axis, sign * r_step, 0.0)
            else:
                T_new = perturb_pose(best_T, axis, 0.0, sign * t_step)
            t_eval0 = time.time()
            res = engine.evaluate(T_new, regimes=eval_regimes)
            dt = time.time() - t_eval0
            n_evals += 1; executed_here += 1
            sc = float(res['regimes'][regime]['J3'])
            improve = bool(np.isfinite(sc) and sc > best_score)
            hist = dict(
                step=n_evals, scale_index=int(si),
                kind=('rot' if axis < 3 else 'trans'), axis=int(axis),
                sign=float(sign), r_step_deg=float(r_step),
                t_step_m=float(t_step), score=sc, accepted=improve,
                seconds=float(dt), T=T_new.tolist(),
                regimes=_regimes_summary(res))
            history.append(hist)
            if improve:
                best_T = T_new; best_res = res; best_score = sc
                accepted.append(dict(
                    step=n_evals, kind=('rot' if axis < 3 else 'trans'),
                    axis=int(axis), sign=float(sign),
                    r_step_deg=float(r_step), t_step_m=float(t_step),
                    score=sc, T=T_new.tolist(), seconds=float(dt),
                    regimes=_regimes_summary(res),
                    logs={k: v for k, v in res['regimes'][regime].items()
                          if k != 'regime'}))
        scales_executed.append(dict(
            scale_index=int(si), r_step_deg=float(r_step),
            t_step_m=float(t_step), probes=int(executed_here)))
    return dict(T=best_T, result=best_res, evals=int(n_evals),
                score=best_score, accepted=accepted, history=history,
                scales_executed=scales_executed,
                n_accepted=int(len(accepted) - 1))


def d5_score_from_result(res):
    """S_D5 = J3_sel + J3_search; equal sum over views/regimes, no 0.05."""
    return float(sum(float(res['regimes'][a]['J3']) for a in ('sel', 'search')))


def valid_pose(T):
    T = np.asarray(T, np.float64)
    if T.shape != (4, 4) or not np.isfinite(T).all():
        return False
    if not np.allclose(T[3], [0, 0, 0, 1], atol=1e-6):
        return False
    R = T[:3, :3]
    return bool(np.abs(R.T @ R - np.eye(3)).max() < 1e-3 and
                abs(np.linalg.det(R) - 1.0) < 1e-3)


def validate_pose(T):
    T = np.asarray(T, np.float64)
    if T.shape != (4, 4) or not np.isfinite(T).all():
        return False
    if not np.allclose(T[3], [0, 0, 0, 1], atol=1e-6):
        return False
    R = T[:3, :3]
    return bool(np.abs(R.T @ R - np.eye(3)).max() < 1e-3 and abs(np.linalg.det(R) - 1.0) < 1e-3)
