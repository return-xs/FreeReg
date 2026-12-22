"""R1 D6: Source-view visibility-consistent structural likelihood (H-NAT1).

Contribution is scoped to the frozen source-view fixed-field framework:
absolute metric depth-normal joint validation, asymmetric continuous
downweighting of match contributions behind the predicted source surface,
regularized centered-cosine edge consistency, and single-objective argmax on
the same frozen B14 candidate bank (no z-score hand weights, no pool expansion,
no training, no GT/sensor depth, no hard threshold classification).

Fixed constants (pre-registered, not tuned on RGBDScenesV2):
  FRONT_EPS=0.05, NORMAL_EPS=0.01, SIGMA_Z=0.15, SIGMA_OCC=0.40,
  EDGE_SIGMA=2.0, ANG_BASE=0.2, ANG_SCALE=0.8, EDGE_EPS=1e-12, STRIDE=4.
SIGMA_Z/SIGMA_OCC are transferred fixed priors from frozen D5 sg/st constants,
not claimed physically equivalent to D5 point-plane/tangential residuals.
"""
from __future__ import annotations
import numpy as np
from scipy import ndimage as ndi

D6_FORMULA_VERSION = 'd6_svsl_v1_20261222'
D6_CONSTANTS = dict(
    FRONT_EPS=0.05, NORMAL_EPS=0.01, SIGMA_Z=0.15, SIGMA_OCC=0.40,
    EDGE_SIGMA=2.0, ANG_BASE=0.2, ANG_SCALE=0.8, EDGE_EPS=1e-12,
    STRIDE=4, D6_WEIGHT=0.5, SOURCE_REP='dense_source_grid',
    TARGET_REP_PRIMARY='filled_target_field', TARGET_REP_RAW='raw_target_field',
    Z_DIV_EPS=1e-6, SUPPORT_W_EPS=1e-12,
)
D6_METHODS = (
    'd6_primary', 'd6_raw', 'd6_no_occ', 'd6_no_normal', 'd6_no_depth',
    'd6_point_only', 'd6_edge_only', 'fsv_full_fill_control',
)


def _valid_se3(T):
    T = np.asarray(T, dtype=np.float64)
    if T.shape != (4, 4) or not np.isfinite(T).all():
        return False
    if not np.allclose(T[3], [0, 0, 0, 1], atol=1e-6):
        return False
    R = T[:3, :3]
    if np.abs(R.T @ R - np.eye(3)).max() > 1e-3:
        return False
    if abs(np.linalg.det(R) - 1.0) > 1e-3:
        return False
    return True


class D6SourceViewObjective:
    """Vectorized D6 objective over M candidate T_i2c poses."""

    def __init__(self, fields, K, H, W, stride=4,
                 front_eps=0.05, normal_eps=0.01, sigma_z=0.15, sigma_occ=0.40,
                 edge_sigma=2.0, ang_base=0.2, ang_scale=0.8, edge_eps=1e-12):
        self.K = np.asarray(K, dtype=np.float64)
        self.H = int(H); self.W = int(W); self.stride = int(stride)
        self.nH = (self.H + self.stride - 1) // self.stride
        self.nW = (self.W + self.stride - 1) // self.stride
        self._n = self.nH * self.nW
        self.front_eps = float(front_eps); self.normal_eps = float(normal_eps)
        self.sigma_z = float(sigma_z); self.sigma_occ = float(sigma_occ)
        self.edge_sigma = float(edge_sigma)
        self.ang_base = float(ang_base); self.ang_scale = float(ang_scale)
        self.edge_eps = float(edge_eps)

        self.E_s = np.asarray(fields['E_s'], dtype=np.float64)
        self.N_s = np.asarray(fields['N_s'], dtype=np.float64)
        self.D_s_coarse = np.asarray(fields['D_s_coarse'], dtype=np.float64)
        raw_vc = np.asarray(fields['vc_s'], dtype=np.float64)
        self.X_t = np.asarray(fields['X_t'], dtype=np.float64)
        self.N_t = np.asarray(fields['N_t'], dtype=np.float64)
        raw_w = np.asarray(fields['w_t'], dtype=np.float64)
        # finite/shape checks BEFORE any legal clipping/cleaning (no silent hiding)
        for nm, arr in (('E_s', self.E_s), ('N_s', self.N_s), ('D_s_coarse', self.D_s_coarse),
                        ('vc_s', raw_vc), ('X_t', self.X_t), ('N_t', self.N_t), ('w_t', raw_w)):
            if not np.isfinite(arr).all():
                raise ValueError(f'nonfinite D6 field {nm}')
        if self.E_s.shape != (self.nH, self.nW):
            raise ValueError(f'E_s shape {self.E_s.shape} != {(self.nH, self.nW)}')
        if self.D_s_coarse.shape != (self.nH, self.nW):
            raise ValueError(f'D_s_coarse shape {self.D_s_coarse.shape}')
        if raw_vc.shape != (self.nH, self.nW):
            raise ValueError(f'vc_s shape {raw_vc.shape}')
        if self.N_s.shape != (self.nH, self.nW, 3):
            raise ValueError(f'N_s shape {self.N_s.shape}')
        if self.X_t.ndim != 2 or self.X_t.shape[1] != 3 or self.N_t.shape != self.X_t.shape \
                or raw_w.shape != (len(self.X_t),):
            raise ValueError('bad target field shapes')
        self.vc_s = np.clip(raw_vc, 0.0, 1.0)
        self.w_t = np.maximum(raw_w, 0.0)
        nrm_s = np.linalg.norm(self.N_s, axis=-1)
        self.N_s_unit = self.N_s / np.sqrt(nrm_s[..., None] ** 2 + self.normal_eps ** 2)
        self.vn_s = self.vc_s * (nrm_s / np.sqrt(nrm_s ** 2 + self.normal_eps ** 2))
        self.vd_s = self.vc_s * (self.D_s_coarse > 1e-6).astype(np.float64)
        self.A = ndi.gaussian_filter(self.E_s, sigma=(self.edge_sigma, self.edge_sigma), mode='nearest')
        self.A0 = self.A - self.A.mean()
        self.aa = float(np.sum(self.A0 * self.A0))
        self.wsum_raw = float(self.w_t.sum())
        self.wsum = max(self.wsum_raw, 1e-12)

    def _project(self, Ts):
        M = len(Ts)
        Tci = np.linalg.inv(Ts)
        Rc = Tci[:, :3, :3]; tc = Tci[:, :3, 3]
        Xs = np.einsum('mij,nj->mni', Rc, self.X_t) + tc[:, None, :]
        Nts = np.einsum('mij,nj->mni', Rc, self.N_t)
        z = Xs[:, :, 2]
        zsafe = np.maximum(z, 1e-6)
        front = 0.5 * (1.0 + np.tanh(z / self.front_eps))
        u = self.K[0, 0] * Xs[:, :, 0] / zsafe + self.K[0, 2]
        v = self.K[1, 1] * Xs[:, :, 1] / zsafe + self.K[1, 2]
        gx = u / self.stride; gy = v / self.stride
        rn = np.sqrt(np.maximum(np.sum(Xs * Xs, axis=-1), 1e-12))
        ray = Xs / rn[..., None]
        nts_norm = np.linalg.norm(Nts, axis=-1)
        Nts_unit = Nts / np.sqrt(nts_norm[..., None] ** 2 + self.normal_eps ** 2)
        dot_nr = np.sum(Nts_unit * ray, axis=-1)
        facing = 0.5 * (1.0 - np.clip(dot_nr, -1.0, 1.0))
        w_eff = self.w_t[None, :] * front * facing
        return z, Nts_unit, gx, gy, w_eff

    @staticmethod
    def _bilinear_weights(gx, gy):
        x0 = np.floor(gx).astype(np.int64)
        y0 = np.floor(gy).astype(np.int64)
        return x0, y0, gx - x0, gy - y0

    def _sample_masked(self, grid, valid, gx, gy):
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
            out += np.bincount(flat, weights=(w_eff * bl)[m], minlength=M * self._n).reshape(M, self._n)
        E = out.reshape(M, self.nH, self.nW)
        return E, E.sum(axis=(1, 2))

    def score_components(self, Ts, no_occ=False, no_normal=False, no_depth=False,
                         point_only=False, edge_only=False):
        Ts = np.asarray(Ts, dtype=np.float64)
        if Ts.ndim != 3 or Ts.shape[1:] != (4, 4) or len(Ts) == 0:
            raise ValueError('Ts must be (M,4,4) non-empty')
        for i in range(len(Ts)):
            if not _valid_se3(Ts[i]):
                raise ValueError(f'invalid candidate T at {i}')
        z, Nts_unit, gx, gy, w_eff = self._project(Ts)
        M = len(Ts)
        if self.wsum_raw <= 1e-12 or len(self.X_t) == 0:
            zeros = np.zeros(M, np.float64)
            return dict(score=zeros.copy(), S_vis=zeros.copy(), S_edge=zeros.copy())
        d_i, den_d = self._sample_masked(self.D_s_coarse, self.vd_s, gx, gy)
        n_i, den_n = self._sample_masked(self.N_s_unit, self.vn_s, gx, gy)
        s_i = den_d
        if no_depth:
            Kz = np.ones_like(z); occ = np.ones_like(z)
        else:
            diff = z - d_i
            Kz = np.exp(-0.5 * (diff / self.sigma_z) ** 2)
            occ = np.ones_like(z) if no_occ else np.exp(-0.5 * (np.maximum(diff, 0.0) / self.sigma_occ) ** 2)
        if no_normal:
            ang = np.ones_like(z)
        else:
            n_unit = n_i / np.sqrt(np.sum(n_i * n_i, axis=-1, keepdims=True) + self.normal_eps ** 2)
            dot_ns = np.sum(Nts_unit * n_unit, axis=-1)
            ang = self.ang_base + self.ang_scale * np.maximum(dot_ns, 0.0) ** 2
        S_vis = np.sum(w_eff * s_i * occ * Kz * ang, axis=1) / self.wsum
        E_pre, deposited = self._splat(gx, gy, w_eff)
        B = ndi.gaussian_filter(E_pre, sigma=(0.0, self.edge_sigma, self.edge_sigma), mode='nearest')
        B0 = B - B.mean(axis=(1, 2), keepdims=True)
        bb = np.sum(B0 * B0, axis=(1, 2))
        ab = np.sum(B0 * self.A0[None], axis=(1, 2))
        denom = np.sqrt((self.aa + self.edge_eps) * (bb + self.edge_eps))
        ce = np.clip(ab / denom, -1.0, 1.0)
        rho_e = np.clip(deposited / self.wsum, 0.0, 1.0)
        S_edge = rho_e * np.maximum(ce, 0.0)
        if point_only and edge_only:
            raise ValueError('point_only and edge_only are mutually exclusive')
        if point_only:
            score = S_vis
        elif edge_only:
            score = S_edge
        else:
            score = 0.5 * (S_vis + S_edge)
        for nm, arr in (('score', score), ('S_vis', S_vis), ('S_edge', S_edge)):
            if not np.isfinite(arr).all():
                raise ValueError(f'nonfinite D6 {nm}')
        return dict(score=score, S_vis=S_vis, S_edge=S_edge)

    def score_batch(self, Ts, **kw):
        return self.score_components(Ts, **kw)['score']
