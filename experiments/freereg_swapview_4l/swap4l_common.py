"""SwapView-4L: four candidate likelihoods + fixed-mass ID-anchored cross-swap.

Views:
  orig      : native source obs vs native target obs (existing v3 query kernel)
  srcview   : fixed source queries vs target cloud re-rendered in source camera
  tgtview   : fixed target queries vs source DA3 cloud re-rendered in target camera
  crossswap : ID-anchored 3D consistency between visible original target points
              mapped to source camera (srcview pcd field) and visible original
              source-DA3 points observed from target (tgtview rgb field).
No training, no GT inference, no threshold classification.  The three same-view
terms use the existing v3 raw observations (F0) for comparability; crossswap uses
fixed original-ID samples and a fixed denominator (no nearest-neighbor/density
renormalization).
"""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

from experiments.freereg_swapview_3l import swap3l_common as S3
from experiments.freereg_swapview.swapview_common import render_raw_depth_ids

VERSION = 'swapview_4l_v1_20261223'
VIEWS = ('orig', 'srcview', 'tgtview', 'crossswap')
VIEW_KEYS = {
    'orig': 'log_native',
    'srcview': 'log_srcview',
    'tgtview': 'log_tgtview',
    'crossswap': 'log_crossswap',
}


def local_intrinsic_geometry(cloud, sample_idx, k=24, weight_mode='uniform'):
    """Fixed original-point local PCA normals and optional planarity weight.

    normals: camera-facing sign in native camera (n . (-p) > 0).
    planarity weight w = clip((lambda1-lambda0)/lambda2, 0, 1), fixed once per
    original point, no per-candidate recomputation, no floor.
    """
    C = np.asarray(cloud, np.float64)
    idx = np.asarray(sample_idx, np.int64)
    kk = int(min(max(4, k), len(C)))
    tree = cKDTree(C)
    _, nn = tree.query(C[idx], k=kk, workers=1)
    if nn.ndim == 1:
        nn = nn[:, None]
    pts = C[nn]  # M, k, 3
    cen = pts.mean(axis=1, keepdims=True)
    X = pts - cen
    cov = np.einsum('mki,mkj->mij', X, X) / max(kk, 1)
    vals, vecs = np.linalg.eigh(cov)
    n = vecs[:, :, 0]
    # Camera-facing sign convention in native camera: n . (-p) > 0.
    dot = np.sum(n * C[idx], axis=1)
    n = np.where((dot > 0.0)[:, None], -n, n)
    nnrm = np.linalg.norm(n, axis=1, keepdims=True)
    n = (n / np.maximum(nnrm, 1e-12)).astype(np.float64)
    if weight_mode == 'uniform':
        w = np.ones(len(idx), np.float64)
    elif weight_mode == 'planarity':
        lam = np.maximum(vals, 0.0)
        w = (lam[:, 1] - lam[:, 0]) / (lam[:, 2] + 1e-12)
        w = np.clip(w, 0.0, 1.0).astype(np.float64)
    else:
        raise ValueError('unknown cross_weight_mode ' + str(weight_mode))
    return n, w


def local_intrinsic_normals(cloud, sample_idx, k=24):
    """Local 3D PCA normals for fixed original points (no raster fill)."""
    n, _ = local_intrinsic_geometry(cloud, sample_idx, k=k,
                                    weight_mode='uniform')
    return n


def subset_of_logs(logs, subset):
    vals = [float(logs[v]) for v in subset]
    if any((not np.isfinite(x)) for x in vals):
        return float(-np.inf)
    return float(np.mean(vals))


def regime_logs(reg):
    return {v: float(reg[VIEW_KEYS[v]]) for v in VIEWS}


def subset_score_from_result(res, subset):
    if len(subset) == 0:
        raise ValueError('empty subset')
    total = 0.0
    for a in ('sel', 'search'):
        if a not in res['regimes']:
            return float(-np.inf)
        j = subset_of_logs(regime_logs(res['regimes'][a]), subset)
        if not np.isfinite(j):
            return float(-np.inf)
        total += j
    return float(total)


class FourLLEngine(S3.Swap3LEngine):
    """v3 same-view kernels + fixed-ID ID-anchored crossswap likelihood."""
    def __init__(self, row, dataset, cross_n_source=500, cross_n_target=500,
                 cross_knn=24, cross_seed=0, H_t=None, W_t=None,
                 cross_normal_mode='undirected',
                 cross_weight_mode='uniform', **kwargs):
        super().__init__(row, dataset, **kwargs)
        self.H_s, self.W_s = int(self.H), int(self.W)
        self.H_t = int(self.H_s if H_t is None else H_t)
        self.W_t = int(self.W_s if W_t is None else W_t)
        if (self.H_t, self.W_t) != (self.H_s, self.W_s):
            self.obs_t = S3.render_and_observe(
                self.Q, self.K_t, self.H_t, self.W_t, radius=self.radius,
                stride=self.stride, conf_ratio=self.conf_ratio, return_render=True)
            self.tree_t = cKDTree(self.obs_t['X'])
            self.queries_t = {a: S3.sample_query(self.obs_t, r['n_query'], self.query_seed + 1)
                              for a, r in S3.REGIMES.items()}
            # Count the extra target-size rasterization/D1-D3 actually executed.
            if hasattr(self, 'n_render'):
                self.n_render += 1
                self.n_d1d3 += 1
        self.cross_n_source = int(cross_n_source)
        self.cross_n_target = int(cross_n_target)
        self.cross_knn = int(cross_knn)
        self.cross_seed = int(cross_seed)
        if cross_normal_mode not in ('undirected', 'directed'):
            raise ValueError('cross_normal_mode must be undirected|directed')
        if cross_weight_mode not in ('uniform', 'planarity'):
            raise ValueError('cross_weight_mode must be uniform|planarity')
        self.cross_normal_mode = cross_normal_mode
        self.cross_weight_mode = cross_weight_mode
        self.cross_seconds = 0.0
        self._setup_cross_sets()

    @classmethod
    def from_base_engine(cls, base, cross_n_source=500, cross_n_target=500,
                         cross_knn=24, cross_seed=0,
                         cross_normal_mode='undirected',
                         cross_weight_mode='uniform'):
        obj = cls.__new__(cls)
        obj.__dict__.update(base.__dict__)
        obj.H_s, obj.W_s = int(getattr(obj, 'H_s', obj.H)), int(getattr(obj, 'W_s', obj.W))
        obj.H_t, obj.W_t = int(getattr(obj, 'H_t', obj.H)), int(getattr(obj, 'W_t', obj.W))
        obj.cross_n_source = int(cross_n_source)
        obj.cross_n_target = int(cross_n_target)
        obj.cross_knn = int(cross_knn)
        obj.cross_seed = int(cross_seed)
        if cross_normal_mode not in ('undirected', 'directed'):
            raise ValueError('cross_normal_mode must be undirected|directed')
        if cross_weight_mode not in ('uniform', 'planarity'):
            raise ValueError('cross_weight_mode must be uniform|planarity')
        obj.cross_normal_mode = cross_normal_mode
        obj.cross_weight_mode = cross_weight_mode
        obj.cross_seconds = 0.0
        obj._setup_cross_sets()
        return obj

    def _setup_cross_sets(self):
        rs = np.random.RandomState(self.cross_seed)
        Cs = np.asarray(self.C_s, np.float64)
        Q = np.asarray(self.Q, np.float64)
        ns = min(self.cross_n_source, len(Cs))
        nt = min(self.cross_n_target, len(Q))
        idx_s = np.sort(rs.choice(len(Cs), ns, replace=False)).astype(np.int64)
        idx_t = np.sort(rs.choice(len(Q), nt, replace=False)).astype(np.int64)
        self.cross_idx_s = idx_s
        self.cross_idx_t = idx_t
        self.cross_ps = Cs[idx_s].copy()
        self.cross_pt = Q[idx_t].copy()
        wm_s = getattr(self, 'cross_weight_mode', 'uniform')
        self.cross_ns, self.cross_ws = local_intrinsic_geometry(
            Cs, idx_s, k=self.cross_knn, weight_mode=wm_s)
        self.cross_nt, self.cross_wt = local_intrinsic_geometry(
            Q, idx_t, k=self.cross_knn, weight_mode=wm_s)
        self.cross_prob = dict(n_source=int(len(Cs)), n_target=int(len(Q)),
                               n_source_sample=int(len(idx_s)),
                               n_target_sample=int(len(idx_t)),
                               knn=int(self.cross_knn), seed=int(self.cross_seed),
                               normal_mode=getattr(self, 'cross_normal_mode', 'undirected'),
                               weight_mode=wm_s,
                               masses='uniform 1/N per cloud sample',
                               denominator='N_source_sample * N_target_sample fixed')
        self.n_cross_pairs_total = int(len(idx_s) * len(idx_t))

    def _render_obs_and_ids(self, cloud, K, H=None, W=None):
        H = self.H if H is None else H; W = self.W if W is None else W
        obs = S3.render_and_observe(cloud, K, H, W,
                                    radius=self.radius, stride=self.stride,
                                    conf_ratio=self.conf_ratio, return_render=True)
        win = np.asarray(obs['_render']['win_id'], np.int64).copy()
        obs.pop('_render', None)
        return obs, win

    @staticmethod
    def _visibility_mask(win_id, n_total, sample_idx):
        vis = np.zeros(int(n_total), dtype=bool)
        ids = np.asarray(win_id, np.int64)
        ids = ids[ids >= 0]
        if len(ids):
            vis[np.unique(ids)] = True
        return vis[np.asarray(sample_idx, np.int64)]

    def _swapped_target_in_source(self, T):
        Tinv = S3._inv_se3(T)
        Q_s = S3._apply_T_points(self.Q, Tinv)
        self.n_render += 1; self.n_d1d3 += 1
        return S3.render_and_observe(
            Q_s, self.K_s, self.H_s, self.W_s, radius=self.radius,
            stride=self.stride, conf_ratio=self.conf_ratio)

    def _swapped_source_in_target(self, T):
        Cs_t = S3._apply_T_points(self.C_s, T)
        self.n_render += 1; self.n_d1d3 += 1
        return S3.render_and_observe(
            Cs_t, self.K_t, self.H_t, self.W_t, radius=self.radius,
            stride=self.stride, conf_ratio=self.conf_ratio)

    def _crossswap_logL(self, T, Tinv, vis_t, vis_s):
        """ID-anchored 3D crossswap log-likelihood (stable log-domain, fixed denominator).

        * fixed mass 1/N per cloud; normal alignment/structural weight are explicit
          engine options (F0 default undirected + uniform; planarity/directed controls)
        * logsumexp preserves finite weak-match logL; in normal math -inf occurs for
          empty visibility or zero structural weight; nonfinite/exception are recorded
          separately in cross_status/view_errors.
        """
        n_vt = int(np.sum(vis_t)); n_vs = int(np.sum(vis_s))
        if n_vt == 0 or n_vs == 0:
            return float(-np.inf), dict(n_vis_target=n_vt, n_vis_source=n_vs,
                                        cross_L=0.0, cross_logL=-np.inf,
                                        mean_logk_visible=None,
                                        cross_status='empty_visibility')
        A = S3._apply_T_points(self.cross_pt[vis_t], Tinv)
        nA = S3._apply_T_normals(self.cross_nt[vis_t], Tinv)
        B = self.cross_ps[vis_s]
        nB = self.cross_ns[vis_s]
        d = A[:, None, :] - B[None, :, :]
        d2 = np.sum(d * d, axis=2)
        if (not np.isfinite(A).all() or not np.isfinite(B).all() or
                not np.isfinite(nA).all() or not np.isfinite(nB).all()):
            raise FloatingPointError('nonfinite crossswap geometry/normals')
        dot_signed = np.sum(nA[:, None, :] * nB[None, :, :], axis=2)
        if not np.isfinite(dot_signed).all():
            raise FloatingPointError('nonfinite crossswap normal alignment')
        if getattr(self, 'cross_normal_mode', 'undirected') == 'directed':
            dot = np.maximum(dot_signed, 0.0)
        else:
            dot = np.abs(dot_signed)
        log_align = np.log(0.2 + 0.8 * dot * dot)
        rnB = np.sum(d * nB[None, :, :], axis=2)
        rt2B = np.maximum(d2 - rnB * rnB, 0.0)
        logk1 = (-0.5 * ((rnB / self.sigma_g) ** 2 +
                         rt2B / (self.sigma_t ** 2)) + log_align)
        rnA = np.sum(d * nA[:, None, :], axis=2)
        rt2A = np.maximum(d2 - rnA * rnA, 0.0)
        logk2 = (-0.5 * ((rnA / self.sigma_g) ** 2 +
                         rt2A / (self.sigma_t ** 2)) + log_align)
        logk = np.logaddexp(logk1, logk2) - np.log(2.0)
        if (not np.isfinite(A).all() or not np.isfinite(B).all() or
                not np.isfinite(nA).all() or not np.isfinite(logk).all()):
            raise FloatingPointError('nonfinite crossswap geometry/kernel')
        if getattr(self, 'cross_weight_mode', 'uniform') == 'planarity':
            wA = self.cross_wt[vis_t]; wB = self.cross_ws[vis_s]
            if not np.isfinite(wA).all() or not np.isfinite(wB).all():
                raise FloatingPointError('nonfinite crossswap structural weights')
            mask = (wA[:, None] > 0) & (wB[None, :] > 0)
            if not mask.any():
                return float(-np.inf), dict(n_vis_target=n_vt, n_vis_source=n_vs,
                                            cross_L=0.0, cross_logL=-np.inf,
                                            mean_logk_visible=None,
                                            cross_status='zero_structural_weight')
            logwA = np.full(len(wA), -np.inf, np.float64)
            logwB = np.full(len(wB), -np.inf, np.float64)
            posA = wA > 0; posB = wB > 0
            logwA[posA] = np.log(wA[posA])
            logwB[posB] = np.log(wB[posB])
            logk = np.where(mask, logk + logwA[:, None] + logwB[None, :], -np.inf)
            finite_logk = logk[np.isfinite(logk)]
        else:
            finite_logk = logk
        m = float(np.max(finite_logk))
        logsum = float(m + np.log(np.sum(np.exp(finite_logk - m))))
        log_den = float(np.log(max(len(self.cross_idx_t) * len(self.cross_idx_s), 1)))
        logL = float(logsum - log_den)
        mean_logk = float(np.mean(finite_logk))
        cross_L = float(np.exp(logL)) if logL > -700.0 else 0.0
        return logL, dict(n_vis_target=n_vt, n_vis_source=n_vs,
                          cross_L=cross_L, cross_logL=logL,
                          mean_logk_visible=mean_logk,
                          cross_status='ok')

    def evaluate(self, T, regimes=('sel', 'search')):
        T = np.asarray(T, np.float64)
        if T.shape != (4, 4) or not np.isfinite(T).all():
            raise ValueError('T must be finite 4x4')
        t0 = time.time()
        self.n_eval += 1
        Tinv = S3._inv_se3(T)
        view_errors = {}
        obs_t2s = obs_s2t = None
        win_t2s = win_s2t = None
        self.n_d1d3 = int(getattr(self, 'n_d1d3', 0))
        try:
            Q_s = S3._apply_T_points(self.Q, Tinv)
            obs_t2s, win_t2s = self._render_obs_and_ids(Q_s, self.K_s, self.H_s, self.W_s)
            self.n_render += 1; self.n_d1d3 += 1
        except Exception as e:
            view_errors['srcview_render'] = str(e)
        try:
            Cs_t = S3._apply_T_points(self.C_s, T)
            obs_s2t, win_s2t = self._render_obs_and_ids(Cs_t, self.K_t, self.H_t, self.W_t)
            self.n_render += 1; self.n_d1d3 += 1
        except Exception as e:
            view_errors['tgtview_render'] = str(e)
        log_cross = float(-np.inf); cross_meta = dict(n_vis_target=0, n_vis_source=0,
                                                     cross_L=0.0, cross_logL=-np.inf,
                                                     cross_status='exception')
        vis_t = np.zeros(len(self.cross_idx_t), dtype=bool)
        vis_s = np.zeros(len(self.cross_idx_s), dtype=bool)
        cross_status = 'exception' if (obs_t2s is None or obs_s2t is None) else 'ok'
        if obs_t2s is not None and obs_s2t is not None:
            try:
                tc0 = time.time()
                vis_t = self._visibility_mask(win_t2s, len(self.Q), self.cross_idx_t)
                vis_s = self._visibility_mask(win_s2t, len(self.C_s), self.cross_idx_s)
                log_cross, cross_meta = self._crossswap_logL(T, Tinv, vis_t, vis_s)
                cross_status = cross_meta.get('cross_status', 'ok')
                self.cross_seconds += time.time() - tc0
            except Exception as e:
                msg = f'{type(e).__name__}: {e}'
                is_nf = isinstance(e, FloatingPointError) or 'nonfinite' in msg.lower()
                view_errors['crossswap_nonfinite' if is_nf else 'crossswap'] = msg
                cross_status = 'nonfinite' if is_nf else 'exception'
        out = dict(T=T.copy(), regimes={}, meta=dict(
            T_s2t=True,
            swap_t2s_points=(int(len(obs_t2s['X'])) if obs_t2s is not None else None),
            swap_s2t_points=(int(len(obs_s2t['X'])) if obs_s2t is not None else None),
            swap_t2s_winner_unique=(obs_t2s['meta'].get('winner_id_unique')
                                    if obs_t2s is not None else None),
            swap_s2t_winner_unique=(obs_s2t['meta'].get('winner_id_unique')
                                    if obs_s2t is not None else None),
            cross_vis_target=int(vis_t.sum()), cross_vis_source=int(vis_s.sum()),
            cross_vis_target_total=int(len(vis_t)),
            cross_vis_source_total=int(len(vis_s)),
            cross_L=float(cross_meta.get('cross_L', 0.0)),
            cross_logL=float(cross_meta.get('cross_logL', -np.inf)),
            cross_mean_logk_visible=cross_meta.get('mean_logk_visible'),
            cross_status=cross_status,
            view_errors=view_errors,
            no_hole_fill=True,
        ))
        for a in regimes:
            if a not in S3.REGIMES:
                raise ValueError('unknown regime ' + str(a))
            reg = S3.REGIMES[a]
            qs = self.queries_s[a]; qt = self.queries_t[a]
            # Native term independent of swap renders.
            try:
                qs_f = dict(X=S3._apply_T_points(qs['X'], T),
                            N=S3._apply_T_normals(qs['N'], T), w=qs['w'],
                            UV=qs.get('UV'), pid=qs.get('pid'))
                ln_fwd = S3.log_kernel_nearest(qs_f, self.obs_t, reg,
                                               self.sigma_g, self.sigma_t,
                                               tree=self.tree_t)
                qt_b = dict(X=S3._apply_T_points(qt['X'], Tinv),
                            N=S3._apply_T_normals(qt['N'], Tinv), w=qt['w'],
                            UV=qt.get('UV'), pid=qt.get('pid'))
                ln_bwd = S3.log_kernel_nearest(qt_b, self.obs_s, reg,
                                               self.sigma_g, self.sigma_t,
                                               tree=self.tree_s)
                ln = S3.logaddexp2(ln_fwd, ln_bwd)
            except Exception as e:
                view_errors.setdefault('orig', str(e))
                ln = ln_fwd = ln_bwd = float(-np.inf)
            ls = float(-np.inf)
            if obs_t2s is not None:
                try:
                    ls = S3.log_kernel_nearest(qs, obs_t2s, reg,
                                               self.sigma_g, self.sigma_t)
                except Exception as e:
                    view_errors.setdefault('srcview', str(e))
            lt = float(-np.inf)
            if obs_s2t is not None:
                try:
                    lt = S3.log_kernel_nearest(qt, obs_s2t, reg,
                                               self.sigma_g, self.sigma_t)
                except Exception as e:
                    view_errors.setdefault('tgtview', str(e))
            def _finite_or_neginf(v, name):
                if np.isnan(v):
                    view_errors.setdefault(name + '_nonfinite', 'NaN log value')
                    return float(-np.inf)
                return float(v)
            ln = _finite_or_neginf(ln, 'orig')
            ls = _finite_or_neginf(ls, 'srcview')
            lt = _finite_or_neginf(lt, 'tgtview')
            lc = _finite_or_neginf(log_cross, 'crossswap')
            out['regimes'][a] = dict(
                log_native=float(ln), log_native_fwd=float(ln_fwd),
                log_native_bwd=float(ln_bwd),
                log_srcview=float(ls), log_tgtview=float(lt),
                log_crossswap=float(lc),
                J_native=float(ln), J_srcview=float(ls),
                J_tgtview=float(lt), J_crossswap=float(lc),
                regime=dict(reg),
            )
        if view_errors:
            out['meta']['view_errors'] = view_errors
        self.eval_seconds += time.time() - t0
        return out

    def evaluate_crossswap_only(self, T):
        """Fast diagnostic path: same swap renders/visibility/cross kernel only."""
        T = np.asarray(T, np.float64)
        if T.shape != (4, 4) or not np.isfinite(T).all():
            raise ValueError('T must be finite 4x4')
        t0 = time.time()
        self.n_eval += 1
        Tinv = S3._inv_se3(T)
        view_errors = {}
        obs_t2s = obs_s2t = None
        win_t2s = win_s2t = None
        self.n_d1d3 = int(getattr(self, 'n_d1d3', 0))
        try:
            Q_s = S3._apply_T_points(self.Q, Tinv)
            obs_t2s, win_t2s = self._render_obs_and_ids(
                Q_s, self.K_s, self.H_s, self.W_s)
            self.n_render += 1; self.n_d1d3 += 1
        except Exception as e:
            view_errors['srcview_render'] = str(e)
        try:
            Cs_t = S3._apply_T_points(self.C_s, T)
            obs_s2t, win_s2t = self._render_obs_and_ids(
                Cs_t, self.K_t, self.H_t, self.W_t)
            self.n_render += 1; self.n_d1d3 += 1
        except Exception as e:
            view_errors['tgtview_render'] = str(e)
        log_cross = float(-np.inf)
        cross_meta = dict(n_vis_target=0, n_vis_source=0, cross_L=0.0,
                          cross_logL=-np.inf, mean_logk_visible=None,
                          cross_status='exception')
        vis_t = np.zeros(len(self.cross_idx_t), dtype=bool)
        vis_s = np.zeros(len(self.cross_idx_s), dtype=bool)
        cross_status = 'exception' if (obs_t2s is None or obs_s2t is None) else 'ok'
        if obs_t2s is not None and obs_s2t is not None:
            try:
                tc0 = time.time()
                vis_t = self._visibility_mask(win_t2s, len(self.Q),
                                              self.cross_idx_t)
                vis_s = self._visibility_mask(win_s2t, len(self.C_s),
                                              self.cross_idx_s)
                log_cross, cross_meta = self._crossswap_logL(
                    T, Tinv, vis_t, vis_s)
                cross_status = cross_meta.get('cross_status', 'ok')
                self.cross_seconds += time.time() - tc0
            except Exception as e:
                msg = f'{type(e).__name__}: {e}'
                is_nf = isinstance(e, FloatingPointError) or 'nonfinite' in msg.lower()
                view_errors['crossswap_nonfinite' if is_nf else 'crossswap'] = msg
                cross_status = 'nonfinite' if is_nf else 'exception'
        meta = dict(
            T_s2t=True,
            swap_t2s_points=(int(len(obs_t2s['X'])) if obs_t2s is not None else None),
            swap_s2t_points=(int(len(obs_s2t['X'])) if obs_s2t is not None else None),
            swap_t2s_winner_unique=(obs_t2s['meta'].get('winner_id_unique')
                                    if obs_t2s is not None else None),
            swap_s2t_winner_unique=(obs_s2t['meta'].get('winner_id_unique')
                                    if obs_s2t is not None else None),
            cross_vis_target=int(vis_t.sum()),
            cross_vis_source=int(vis_s.sum()),
            cross_vis_target_total=int(len(vis_t)),
            cross_vis_source_total=int(len(vis_s)),
            cross_L=float(cross_meta.get('cross_L', 0.0)),
            cross_logL=float(cross_meta.get('cross_logL', -np.inf)),
            cross_mean_logk_visible=cross_meta.get('mean_logk_visible'),
            view_errors=view_errors,
            no_hole_fill=True,
            cross_status=cross_status,
        )
        self.eval_seconds += time.time() - t0
        return dict(T=T.copy(), log_crossswap=float(log_cross), meta=meta)

    def score_search(self, res):
        raise ValueError('FourLLEngine requires explicit subset scoring')

    def score_d5(self, res):
        raise ValueError('FourLLEngine requires explicit subset scoring')

    def subset_regime_score(self, res, subset, regime='search'):
        if regime not in res.get('regimes', {}):
            return float(-np.inf)
        logs = {v: float(res['regimes'][regime][VIEW_KEYS[v]]) for v in VIEWS}
        return subset_of_logs(logs, tuple(subset))

    def subset_d5_score(self, res, subset):
        total = 0.0
        for a in ('sel', 'search'):
            j = self.subset_regime_score(res, subset, a)
            if not np.isfinite(j):
                return float(-np.inf)
            total += j
        return float(total)

    def meta(self):
        m = super().meta()
        m.update(dict(version=VERSION, views=list(VIEWS),
                      cross_sample=self.cross_prob,
                      cross_no_fill=True,
                      camera=dict(H_s=int(getattr(self, 'H_s', self.H)),
                                  W_s=int(getattr(self, 'W_s', self.W)),
                                  H_t=int(getattr(self, 'H_t', self.H)),
                                  W_t=int(getattr(self, 'W_t', self.W)),
                                  K_s=self.K_s.tolist(), K_t=self.K_t.tolist()),
                      cross_contract=dict(
                          mass='uniform 1/N per cloud fixed sample',
                          denominator='fixed N_t*N_s',
                          normal_alignment=('directed max(dot,0) (same-view style)'
                                            if getattr(self, 'cross_normal_mode', 'undirected') == 'directed'
                                            else 'undirected abs(dot); differs from same-view directed'),
                          structural_weight=('uniform w_i=w_j=1' if getattr(self, 'cross_weight_mode', 'uniform') == 'uniform'
                                             else 'fixed intrinsic planarity w_i*w_j (no floor)'),
                          normal_mode=getattr(self, 'cross_normal_mode', 'undirected'),
                          weight_mode=getattr(self, 'cross_weight_mode', 'uniform'),
                          normal_note='crossswap intrinsic normals are oriented in native source/target cameras and rotated rigidly; same-view terms re-estimate oriented normals from rendered depth toward current camera; directed matches only max(dot,0) algebraic form',
                          weight_note='planarity w_i is a fixed structural attribute, not calibrated evidence reliability and not equal to D3 edge salience',
                          regimes='crossswap logL identical in sel/search; not independent evidence',
                          cross_seconds=float(getattr(self, 'cross_seconds', 0.0)),
                          note='F0 raw same-view + ID-anchored crossswap; no defaults changed')))
        return m
