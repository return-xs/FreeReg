"""Minimal Instance Field pilot (protocol PICF-P1-20261220), revision after Codex review.

Source: frozen SAM3 raw queries -> continuous soft membership M_s and signed
boundary vector (Gx_s,Gy_s) from the SAME max-score query (no project threshold).
Target: colorless point cloud geometry only (raw depth z-buffer, boundary/sides,
free-space), no target RGB/instance identity.
Pilot evaluates directed occlusion ownership (primary) plus undirected, single-side
sign-flip, direction-shuffled, DA3-only and cross controls, and surface/free-space
components. Offline GT is used ONLY for candidate metrics and observability tests.
Frozen default method is unchanged.
"""
from __future__ import annotations
import argparse, hashlib, json, math, sys, time
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from scipy.stats import rankdata
from scipy.spatial.transform import Rotation as Rot
from PIL import Image

ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_swapview.swapview_common import get_K, paths, render_raw_depth, T_gt_s2t
from experiments.freereg_swapview.analyze_global_trajectory import _S4, _cand_metrics
from experiments.freereg_d1d.d1d_multievidence_selector import (
    D1D_CHANNEL_ORDER, D1D_ZSCORE_STD_EPS)

STRIDE = 4
SIGMA_BLUR = 2.0
FRONT_EPS = 0.05
SIGMA_LOG_DEPTH = 0.15
SIGMA_OCC = 0.15
TAU_FREE = 0.10
DELTA_OCC_PX = 2.0

CHANNELS_NEW = (
    'boundary', 'surface', 'free_safe',
    'occ_dir', 'occ_undir', 'occ_signflip', 'occ_shuffled', 'occ_spatial_shift',
    'occ_da3', 'occ_cross_mn_gw', 'occ_cross_gn_mw',
)
PRIMARY = 'inst_occ_dir'
SUPPORT_KEYS = ('rho_m', 'rho_b', 'rho_surface', 'rho_occ')
CONTROL_SPECS = [
    ('near_rot+3_x', 'near_rot', 3.0, 0.0), ('near_rot-3_x', 'near_rot', -3.0, 0.0),
    ('near_rot+3_y', 'near_rot', 3.0, 1.0), ('near_rot-3_y', 'near_rot', -3.0, 1.0),
    ('near_rot+3_z', 'near_rot', 3.0, 2.0), ('near_rot-3_z', 'near_rot', -3.0, 2.0),
    ('near_tr+005_x', 'near_tr', 0.05, 0.0), ('near_tr-005_x', 'near_tr', -0.05, 0.0),
    ('near_tr+005_y', 'near_tr', 0.05, 1.0), ('near_tr-005_y', 'near_tr', -0.05, 1.0),
    ('near_tr+005_z', 'near_tr', 0.05, 2.0), ('near_tr-005_z', 'near_tr', -0.05, 2.0),
    ('far_rot+15_x', 'far_rot', 15.0, 0.0), ('far_rot-15_x', 'far_rot', -15.0, 0.0),
    ('far_rot+15_y', 'far_rot', 15.0, 1.0), ('far_rot-15_y', 'far_rot', -15.0, 1.0),
    ('far_rot+15_z', 'far_rot', 15.0, 2.0), ('far_rot-15_z', 'far_rot', -15.0, 2.0),
    ('far_tr+025_x', 'far_tr', 0.25, 0.0), ('far_tr-025_x', 'far_tr', -0.25, 0.0),
    ('far_tr+025_y', 'far_tr', 0.25, 1.0), ('far_tr-025_y', 'far_tr', -0.25, 1.0),
    ('far_tr+025_z', 'far_tr', 0.25, 2.0), ('far_tr-025_z', 'far_tr', -0.25, 2.0),
]


def build_control_transforms():
    """Return fixed near/far rotation/translation control transforms (review fix)."""
    out = []
    for name, kind, val, ax in CONTROL_SPECS:
        Td = np.eye(4)
        if 'rot' in kind:
            rv = np.zeros(3); rv[int(ax)] = math.radians(float(val))
            Td[:3, :3] = Rot.from_rotvec(rv).as_matrix()
        else:
            Td[int(ax), 3] = float(val)
        out.append((name, kind, Td))
    return out


def _zscore(x):
    x = np.asarray(x, float); sd = float(np.std(x, ddof=0))
    if sd <= D1D_ZSCORE_STD_EPS:
        return np.zeros_like(x)
    return (x - float(np.mean(x))) / sd


def _unit(gx, gy):
    n = np.sqrt(gx * gx + gy * gy)
    return np.where(n > 1e-12, gx / np.maximum(n, 1e-12), 0.0), np.where(n > 1e-12, gy / np.maximum(n, 1e-12), 0.0)


def splat_coarse(weights, gx, gy, nH, nW):
    x0 = np.floor(gx).astype(np.int64); y0 = np.floor(gy).astype(np.int64)
    fx = gx - x0; fy = gy - y0
    out = np.zeros(nH * nW, np.float64)
    for dy, dx, bl in ((0, 0, (1 - fy) * (1 - fx)), (0, 1, (1 - fy) * fx),
                       (1, 0, fy * (1 - fx)), (1, 1, fy * fx)):
        yy = y0 + dy; xx = x0 + dx
        ww = weights * bl
        m = (yy >= 0) & (yy < nH) & (xx >= 0) & (xx < nW) & (ww > 0)
        if m.any():
            np.add.at(out, yy[m] * nW + xx[m], ww[m])
    return out.reshape(nH, nW), float(out.sum())


def sample_masked(grid, valid, u, v):
    H, W = grid.shape
    x0 = np.floor(u).astype(np.int64); y0 = np.floor(v).astype(np.int64)
    fx = u - x0; fy = v - y0
    num = np.zeros_like(u, dtype=np.float64); den = np.zeros_like(u, dtype=np.float64)
    for dy, dx, bl in ((0, 0, (1 - fy) * (1 - fx)), (0, 1, (1 - fy) * fx),
                       (1, 0, fy * (1 - fx)), (1, 1, fy * fx)):
        yy = y0 + dy; xx = x0 + dx
        inb = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
        yc = np.clip(yy, 0, H - 1); xc = np.clip(xx, 0, W - 1)
        ww = bl * valid[yc, xc] * inb
        den += ww
        num += ww * grid[yc, xc]
    return np.where(den > 1e-12, num / np.maximum(den, 1e-12), 0.0), den


def build_target_fields(Q, K, H, W, stride=STRIDE):
    D_t, supp_t, spacing = render_raw_depth(Q, K, H, W, radius=2)
    supp = supp_t.astype(bool)
    logD = np.zeros_like(D_t, dtype=np.float64)
    logD[supp] = np.log(np.maximum(D_t[supp].astype(np.float64), 1e-9))
    dx = np.zeros_like(logD); dy = np.zeros_like(logD)
    vx = supp[:, 1:] & supp[:, :-1]; vy = supp[1:, :] & supp[:-1, :]
    dx[:, :-1] = np.where(vx, logD[:, 1:] - logD[:, :-1], 0.0)
    dy[:-1, :] = np.where(vy, logD[1:, :] - logD[:-1, :], 0.0)
    B_full = ndi.gaussian_filter(np.sqrt(dx * dx + dy * dy), 1.0)
    nH, nW = H // stride, W // stride
    B_c = B_full.reshape(nH, stride, nW, stride).mean(axis=(1, 3))
    supp_c = supp.reshape(nH, stride, nW, stride).mean(axis=(1, 3)).astype(np.float64)
    A = ndi.gaussian_filter(B_c, sigma=SIGMA_BLUR, mode='nearest')
    A0 = A - A.mean(); aa = float(np.sum(A0 * A0))
    return dict(D_t_f=D_t.astype(np.float64), supp_t=supp.astype(np.float64),
                B_c=B_c, supp_c=supp_c, A0=A0, aa=aa, spacing=float(spacing),
                nH=nH, nW=nW)


def build_source_grid(Ds, K, M_s, Gx_s, Gy_s, stride=STRIDE):
    H, W = Ds.shape
    ys = np.arange(stride // 2, H, stride)
    xs = np.arange(stride // 2, W, stride)
    D_sc = Ds[np.ix_(ys, xs)].astype(np.float64)
    M_sc = M_s[np.ix_(ys, xs)].astype(np.float64)
    gx_s = Gx_s[np.ix_(ys, xs)].astype(np.float64)
    gy_s = Gy_s[np.ix_(ys, xs)].astype(np.float64)
    B_sc = np.sqrt(gx_s * gx_s + gy_s * gy_s)
    uu = np.broadcast_to(xs[None, :], D_sc.shape).astype(np.float64)
    vv = np.broadcast_to(ys[:, None], D_sc.shape).astype(np.float64)
    valid = np.isfinite(D_sc) & (D_sc > 1e-6)
    Dv = D_sc[valid]; uv = uu[valid]; vv2 = vv[valid]
    X = np.stack([(uv - K[0, 2]) / K[0, 0] * Dv,
                  (vv2 - K[1, 2]) / K[1, 1] * Dv, Dv], axis=1)
    nx_m, ny_m = _unit(gx_s, gy_s)
    # DA3-only boundary direction/weight from same depth field
    logD = np.log(np.maximum(Ds.astype(np.float64), 1e-6))
    gx_g = np.gradient(logD, axis=1); gy_g = np.gradient(logD, axis=0)
    bg_all = np.sqrt(gx_g * gx_g + gy_g * gy_g)
    Bg_sc = bg_all[np.ix_(ys, xs)]
    nx_g, ny_g = _unit(gx_g[np.ix_(ys, xs)], gy_g[np.ix_(ys, xs)])
    # direction-randomized control: rotate unit vectors by fixed-seed random angles
    rng = np.random.RandomState(0)
    theta = rng.uniform(0.0, 2.0 * np.pi, size=M_sc.shape)
    nx_sh = nx_m * np.cos(theta) - ny_m * np.sin(theta)
    ny_sh = nx_m * np.sin(theta) + ny_m * np.cos(theta)
    # spatial-shift control: shift mask boundary vectors spatially (fixed 23,31 px)
    gx_sp = np.roll(gx_s, shift=(5, 7), axis=(0, 1))
    gy_sp = np.roll(gy_s, shift=(5, 7), axis=(0, 1))
    nx_sp, ny_sp = _unit(gx_sp, gy_sp)
    B_sp = np.sqrt(gx_sp * gx_sp + gy_sp * gy_sp)
    return dict(X=X.astype(np.float64), M=M_sc[valid], B=B_sc[valid],
                Ds=Ds.astype(np.float64), Ds_valid=(np.isfinite(Ds) & (Ds > 1e-6)).astype(np.float64),
                grid_valid=valid, u_grid=uu, v_grid=vv, B_grid=B_sc,
                Bg_grid=Bg_sc, nx_m=nx_m, ny_m=ny_m, nx_g=nx_g, ny_g=ny_g,
                nx_sh=nx_sh, ny_sh=ny_sh, nx_sp=nx_sp, ny_sp=ny_sp, B_sp_grid=B_sp,
                H=H, W=W, K=K)


def _occ_score(src, u_src_grid, v_src_grid, nx, ny, weights_edge, D_t_s, supp_s):
    D_s = src['Ds']; v_s = src['Ds_valid']
    du = DELTA_OCC_PX * nx; dv = DELTA_OCC_PX * ny
    up = u_src_grid + du; vp = v_src_grid + dv
    um = u_src_grid - du; vm = v_src_grid - dv
    ds_p, den_sp = sample_masked(D_s, v_s, up, vp)
    ds_m, den_sm = sample_masked(D_s, v_s, um, vm)
    dt_p, den_tp = sample_masked(D_t_s, supp_s, up, vp)
    dt_m, den_tm = sample_masked(D_t_s, supp_s, um, vm)
    orient = np.sqrt(nx * nx + ny * ny)
    ds = np.log(ds_p + 1e-6) - np.log(ds_m + 1e-6)
    dt = np.log(dt_p + 1e-6) - np.log(dt_m + 1e-6)
    # fixed source evidence denominator; zero gradient / zero source depth contrast
    # gives zero evidence (never perfect score)
    base = weights_edge * orient * np.abs(ds) * den_sp * den_sm
    den_fixed = float(base.sum())
    if den_fixed <= 1e-12:
        return 0.0, 0.0, 0.0, 0.0
    num_w = base * den_tp * den_tm
    support = float(num_w.sum() / den_fixed)
    e_dir = float(np.sum(num_w * np.exp(-0.5 * ((ds - dt) / SIGMA_OCC) ** 2)) / den_fixed)
    e_und = float(np.sum(num_w * np.exp(-0.5 * ((np.abs(ds) - np.abs(dt)) / SIGMA_OCC) ** 2)) / den_fixed)
    e_sign = float(np.sum(num_w * np.exp(-0.5 * ((ds + dt) / SIGMA_OCC) ** 2)) / den_fixed)
    return e_dir, e_und, e_sign, support


def eval_instance_pose(T, src, tgt, K, stride=STRIDE):
    T = np.asarray(T, np.float64)
    R = T[:3, :3]; t = T[:3, 3]
    Xt = src['X'] @ R.T + t
    z = Xt[:, 2]; zs = np.maximum(z, 1e-6)
    front = 0.5 * (1.0 + np.tanh(z / FRONT_EPS))
    u = K[0, 0] * Xt[:, 0] / zs + K[0, 2]
    v = K[1, 1] * Xt[:, 1] / zs + K[1, 2]
    # boundary soft Dice on coarse target grid
    wB = src['B'] * front
    E_pre, dep = splat_coarse(wB, u / stride, v / stride, tgt['nH'], tgt['nW'])
    rhoB = float(np.clip(dep / (float(wB.sum()) + 1e-12), 0.0, 1.0))
    Bb = ndi.gaussian_filter(E_pre, sigma=SIGMA_BLUR, mode='nearest')
    B0 = Bb - Bb.mean(); bb = float(np.sum(B0 * B0))
    edge_cd = 0.0
    if tgt['aa'] > 1e-12 and bb > 1e-12:
        edge_cd = float(np.clip(2.0 * np.sum(B0 * tgt['A0']) / (tgt['aa'] + bb + 1e-12), -1.0, 1.0))
    E_boundary = edge_cd * rhoB
    # surface + one-sided free-space score normalized by fixed source interior evidence
    Dval, den = sample_masked(tgt['D_t_f'], tgt['supp_t'], u, v)
    wM = src['M'] * front
    den_fixed_M = float(wM.sum())
    w_s = wM * den
    if den_fixed_M > 1e-12:
        logratio = np.log((Dval + 1e-6) / (zs + 1e-6))
        kernel = np.exp(-0.5 * (logratio / SIGMA_LOG_DEPTH) ** 2)
        E_surface = float(np.sum(w_s * kernel) / den_fixed_M)
        sig = 1.0 / (1.0 + np.exp(-np.clip(logratio / TAU_FREE, -50.0, 50.0)))
        E_free = float(np.sum(w_s * sig) / den_fixed_M)
        rho_surface = float(w_s.sum() / den_fixed_M)
    else:
        E_surface = 0.0; E_free = 0.0; rho_surface = 0.0
    # directed occlusion ownership in source view (full target cloud rendered under T_c2i)
    Tci = np.linalg.inv(T)
    Q = tgt['Q']
    Qs = Q @ Tci[:3, :3].T + Tci[:3, 3]
    D_ts, supp_ts, _ = render_raw_depth(Qs, K, src['H'], src['W'], radius=2)
    D_ts = np.asarray(D_ts, dtype=np.float64)
    supp_s = supp_ts.astype(np.float64)
    gv = src['grid_valid']
    ug = src['u_grid'][gv]; vg = src['v_grid'][gv]
    occ_dir, occ_und, occ_sign, sup_occ = _occ_score(
        src, ug, vg, src['nx_m'][gv], src['ny_m'][gv], src['B_grid'][gv], D_ts, supp_s)
    occ_sh, _, _, _ = _occ_score(
        src, ug, vg, src['nx_sh'][gv], src['ny_sh'][gv], src['B_grid'][gv], D_ts, supp_s)
    occ_sp, _, _, _ = _occ_score(
        src, ug, vg, src['nx_sp'][gv], src['ny_sp'][gv], src['B_sp_grid'][gv], D_ts, supp_s)
    occ_da3, _, _, _ = _occ_score(
        src, ug, vg, src['nx_g'][gv], src['ny_g'][gv], src['Bg_grid'][gv], D_ts, supp_s)
    occ_mn_gw, _, _, _ = _occ_score(
        src, ug, vg, src['nx_m'][gv], src['ny_m'][gv], src['Bg_grid'][gv], D_ts, supp_s)
    occ_gn_mw, _, _, _ = _occ_score(
        src, ug, vg, src['nx_g'][gv], src['ny_g'][gv], src['B_grid'][gv], D_ts, supp_s)
    return dict(boundary=E_boundary, surface=E_surface, free_safe=-E_free,
                occ_dir=occ_dir, occ_undir=occ_und, occ_signflip=occ_sign,
                occ_shuffled=occ_sh, occ_spatial_shift=occ_sp,
                occ_da3=occ_da3, occ_cross_mn_gw=occ_mn_gw, occ_cross_gn_mw=occ_gn_mw,
                rho_m=float(np.sum(wM * den) / (float(wM.sum()) + 1e-12)),
                rho_b=rhoB, rho_surface=rho_surface, rho_occ=sup_occ)


def load_formal(ds):
    fp = ROOT / ('output/freereg_swapview/full_eval_d1d_7s.json' if ds == '7scenes'
                 else 'output/freereg_swapview/full_eval_d1d_scannet.json')
    d = json.load(open(fp))
    rows = {r['pair_id']: r for r in d['rows']}; meta = d['meta']
    anc = json.load(open(ROOT / meta['anchor_file']))
    ak = 'records' if 'records' in anc else ('pairs' if 'pairs' in anc else 'rows')
    am = {r['pair_id']: r for r in anc[ak]}
    d4 = {r['pair_id']: r for r in json.load(open(ROOT / meta['d4_candidates']))['rows']}
    sp = {r['pair_id']: r for r in json.load(open(ROOT / meta['sp_candidates']))['rows']}
    return rows, am, d4, sp


def candidate_bank_Ts(ds, pid, row, am, d4m, spm):
    inner = row['selection']['selection']; all_src = inner['all_sources']
    Ts = ([np.asarray(am[pid]['T'], float)] +
          [np.asarray(c['T'], float) for c in d4m[pid]['candidates']] +
          [np.asarray(c['T'], float) for c in spm[pid]['candidates']])
    if len(Ts) != len(all_src):
        raise ValueError(f'{ds}/{pid} candidate count mismatch {len(Ts)} vs {len(all_src)}')
    bank = list(map(int, inner['bank_pool_indices']))
    return bank, np.asarray([Ts[i] for i in bank], float), inner


def auc(scores, labels):
    s = np.asarray(scores, float); y = np.asarray(labels, int)
    if not (y == 1).any() or not (y == 0).any():
        return None
    pos = s[y == 1]; neg = s[y == 0]
    return float(np.mean((pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])))


def spearman(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    if len(a) < 3 or np.std(a) <= 1e-12 or np.std(b) <= 1e-12:
        return None
    ra = rankdata(a); rb = rankdata(b)
    if np.std(ra) <= 1e-12 or np.std(rb) <= 1e-12:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


def texture_proxy(rgb_path):
    im = np.asarray(Image.open(rgb_path).convert('L'), dtype=np.float32)
    gx = im[:, 1:] - im[:, :-1]; gy = im[1:, :] - im[:-1, :]
    g = np.sqrt(gx[:-1, :] ** 2 + gy[:, :-1] ** 2)
    hist = np.histogram(im, bins=32, range=(0, 256))[0].astype(np.float64)
    p = hist / max(hist.sum(), 1.0)
    ent = float(-(p[p > 0] * np.log(p[p > 0])).sum())
    return dict(grad_mean=float(g.mean()), grad_std=float(g.std()),
                intensity_std=float(im.std()), entropy=float(ent))


def channel_eval_dataset(rows, score_map, combined_idx_map):
    """Per-dataset scene-macro metrics with fixed denominators and NA disclosure."""
    from collections import defaultdict
    by_scene = defaultdict(list)
    for r in rows:
        by_scene[r['scene']].append(r)
    sc_names = sorted(by_scene)
    per_scene = {}
    for sc in sc_names:
        sub = by_scene[sc]
        sel_rr = []; rre_sel = []; rte_sel = []; bad = []
        n_valid_pose = 0
        auc_list = []; srr_list = []; srt_list = []
        rep = reg = 0; miss_n = miss_rep = 0; oracle_n = top1_or = 0
        for r in sub:
            pid = r['pair_id']
            m = r['metrics']; y = np.asarray(m['RR'], int)
            rre = np.asarray(m['RRE'], float); rte = np.asarray(m['RTE'], float)
            sc_v = np.asarray(score_map[pid], float)
            j = int(np.argmax(sc_v))
            valid_pose = bool(np.isfinite(float(rre[j])) and np.isfinite(float(rte[j])))
            sel_rr.append(float(y[j]) if valid_pose else 0.0)
            if valid_pose:
                rre_sel.append(float(rre[j])); rte_sel.append(float(rte[j]))
            bad.append(float((not valid_pose) or (float(rre[j]) >= 5.0) or (float(rte[j]) >= 0.1)))
            n_valid_pose += int(valid_pose)
            orc = r['oracle']; comb_rr = r['selected_RR']
            if orc == 1:
                oracle_n += 1; top1_or += int(y[j] == 1)
                a = auc(sc_v, y)
                if a is not None: auc_list.append(a)
                sa = spearman(sc_v, -rre); sb = spearman(sc_v, -rte)
                if sa is not None: srr_list.append(sa)
                if sb is not None: srt_list.append(sb)
                if comb_rr == 0:
                    miss_n += 1
                    if int(y[j]) == 1: miss_rep += 1
            if comb_rr == 0 and int(y[j]) == 1: rep += 1
            if comb_rr == 1 and int(y[j]) == 0: reg += 1
        per_scene[sc] = dict(
            n=len(sub), selected_RR=float(np.mean(sel_rr)) if sel_rr else None,
            RRE_mean=float(np.mean(rre_sel)) if rre_sel else None,
            RRE_median=float(np.median(rre_sel)) if rre_sel else None,
            RTE_mean=float(np.mean(rte_sel)) if rte_sel else None,
            RTE_median=float(np.median(rte_sel)) if rte_sel else None,
            bad_rate=float(np.mean(bad)) if bad else None, bad_total=int(np.sum(bad)),
            pair_auc_mean=float(np.mean(auc_list)) if auc_list else None,
            auc_pairs_defined=len(auc_list),
            spearman_negRRE_mean=float(np.mean(srr_list)) if srr_list else None,
            spearman_negRTE_mean=float(np.mean(srt_list)) if srt_list else None,
            repairs=int(rep), regressions=int(reg), oracle_n=int(oracle_n),
            top1_RR_given_oracle=float(top1_or / oracle_n) if oracle_n else None,
            selection_miss_n=int(miss_n), selection_miss_repairs=int(miss_rep),
            selection_miss_repair_rate=float(miss_rep / miss_n) if miss_n else None,
            valid_pose_n=int(n_valid_pose))
    def macro(key):
        vals = [per_scene[s][key] for s in sc_names if per_scene[s][key] is not None]
        return float(np.mean(vals)) if vals else None
    # paired scene bootstrap CI for scene-macro RR improvement vs combined
    deltas = []
    for sc in sc_names:
        sub = by_scene[sc]
        ch_rr = []; comb_rr = []
        for r in sub:
            y = np.asarray(r['metrics']['RR'], int)
            sc_v = np.asarray(score_map[r['pair_id']], float)
            j = int(np.argmax(sc_v))
            ch_rr.append(int(y[j])); comb_rr.append(int(r['selected_RR']))
        deltas.append(float(np.mean(ch_rr) - np.mean(comb_rr)))
    deltas = np.asarray(deltas, float)
    rng = np.random.RandomState(0)
    boots = [float(np.mean(deltas[rng.randint(0, len(deltas), len(deltas))])) for _ in range(1000)]
    ci = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    n_na = sum(1 for sc in sc_names for r in by_scene[sc]
               if r['oracle'] == 1 and auc(np.asarray(score_map[r['pair_id']], float), np.asarray(r['metrics']['RR'], int)) is None)
    return dict(
        n_pairs=len(rows), n_scenes=len(sc_names),
        n_oracle_pairs=int(sum(r['oracle'] for r in rows)),
        n_pairs_auc_defined=int(sum(per_scene[s]['auc_pairs_defined'] for s in sc_names)),
        n_oracle_pairs_auc_na=int(n_na),
        selected_RR_scene_macro=macro('selected_RR'),
        selected_RRE_mean_scene_macro=macro('RRE_mean'),
        selected_RRE_median_scene_macro=macro('RRE_median'),
        selected_RTE_mean_scene_macro=macro('RTE_mean'),
        selected_RTE_median_scene_macro=macro('RTE_median'),
        bad_rate_scene_macro=macro('bad_rate'),
        bad_total=int(sum(per_scene[s]['bad_total'] for s in sc_names)),
        valid_pose_total=int(sum(per_scene[s]['valid_pose_n'] for s in sc_names)),
        within_pair_AUC_scene_macro=macro('pair_auc_mean'),
        top1_RR_given_oracle_scene_macro=macro('top1_RR_given_oracle'),
        top1_RR_given_oracle_pooled=float(sum(per_scene[s]['top1_RR_given_oracle'] * per_scene[s]['oracle_n']
                                              for s in sc_names if per_scene[s]['oracle_n']) /
                                          max(1, sum(per_scene[s]['oracle_n'] for s in sc_names))),
        spearman_negRRE_scene_macro=macro('spearman_negRRE_mean'),
        spearman_negRTE_scene_macro=macro('spearman_negRTE_mean'),
        paired_repairs_vs_combined=int(sum(per_scene[s]['repairs'] for s in sc_names)),
        paired_regressions_vs_combined=int(sum(per_scene[s]['regressions'] for s in sc_names)),
        net_repairs_scene_macro=float(np.mean([per_scene[s]['repairs'] / per_scene[s]['n'] for s in sc_names]) -
                                      np.mean([per_scene[s]['regressions'] / per_scene[s]['n'] for s in sc_names])),
        selection_miss_n=int(sum(per_scene[s]['selection_miss_n'] for s in sc_names)),
        selection_miss_repairs=int(sum(per_scene[s]['selection_miss_repairs'] for s in sc_names)),
        selection_miss_repair_rate_scene_macro=macro('selection_miss_repair_rate'),
        delta_RR_scene_macro_vs_combined=float(np.mean(deltas)),
        delta_RR_scene_bootstrap95_CI=ci,
        per_scene=per_scene)


def conditional_residual(rows, target_key, feature_keys):
    """In-sample offline OLS residual after demeaning within pair (explanatory only)."""
    ys = []; Xs = []
    for r in rows:
        y = np.asarray(r['new_z'][target_key], float)
        feats = []
        for k in feature_keys:
            if k in r['existing_z']:
                feats.append(np.asarray(r['existing_z'][k], float))
            elif k == 'combined':
                feats.append(np.asarray(r['existing_combined'], float))
            elif k in r.get('supports', {}):
                feats.append(np.asarray(r['supports'][k], float))
        if not feats:
            continue
        feats = np.stack(feats, 1)
        # within-pair centering (pair intercepts removed)
        yc = y - y.mean(); fc = feats - feats.mean(0, keepdims=True)
        ys.append(yc); Xs.append(fc)
    if not ys:
        return None
    Y = np.concatenate(ys); X = np.vstack(Xs)
    beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
    res = Y - X @ beta
    out = {}; idx = 0
    for r in rows:
        n = len(r['metrics']['RR'])
        sc = res[idx:idx + n]; idx += n
        out[r['pair_id']] = _zscore(sc)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', default=str(ROOT / 'output/freereg_instancefield/pilot_pairs.json'))
    ap.add_argument('--fields', default=str(ROOT / 'output/freereg_instancefield/sam3_fields'))
    ap.add_argument('--out', default=str(ROOT / 'output/freereg_instancefield/pilot_results.json'))
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--skip-controls', action='store_true')
    ap.add_argument('--skip-gt-depth', action='store_true')
    args = ap.parse_args()
    pj = json.load(open(args.pairs))['pairs']
    if args.limit:
        pj = pj[:int(args.limit)]
    formal = {ds: load_formal(ds) for ds in ('7scenes', 'scannet')}
    ctrl_T = build_control_transforms()

    all_rows = []; gt_obs = []; gt_depth_obs = []
    timing = dict(field_build_s=0.0, candidate_eval_s=0.0, control_eval_s=0.0,
                  gt_depth_eval_s=0.0, total_main_s=0.0)
    t_all0 = time.time()
    sam3_load = []; sam3_infer = []
    for pi, row in enumerate(pj):
        ds = row['dataset']; pid = row['pair_id']; scene = row['scene']
        rows_d, am, d4m, spm = formal[ds]; fr = rows_d[pid]
        K = get_K(ds, row); pp = paths(ds, row)
        Ds = np.load(pp['source_da3']).astype(np.float32)
        H, W = Ds.shape
        Q = np.load(row['target_cloud']).astype(np.float64)
        rgb_res = str(Path(row['source_rgb']).resolve())
        digest = hashlib.sha1(rgb_res.encode()).hexdigest()[:16]
        fpath = Path(args.fields) / ds / scene / digest
        z = np.load(fpath / 'fields.npz')
        fm = json.load(open(fpath / 'meta.json'))
        if str(Path(fm.get('source_rgb', '')).resolve()) != rgb_res:
            raise ValueError(f'{ds}/{pid}: SAM3 cache key/content mismatch {fm.get("source_rgb")} vs {row["source_rgb"]}')
        M_s = z['M_s'].astype(np.float64)
        Gx_s = z['Gx_s'].astype(np.float64); Gy_s = z['Gy_s'].astype(np.float64)
        if M_s.shape != Ds.shape:
            raise ValueError(f'SAM3 field shape {M_s.shape} != DA3 {Ds.shape} for {ds}/{pid}')
        sam3_load.append(float(fm.get('t_load_s', 0.0))); sam3_infer.append(float(fm.get('t_infer_s', 0.0)))
        t0 = time.time()
        src = build_source_grid(Ds, K, M_s, Gx_s, Gy_s)
        tgt = build_target_fields(Q, K, H, W); tgt['Q'] = Q
        timing['field_build_s'] += time.time() - t0
        bank, bTs, inner = candidate_bank_Ts(ds, pid, fr, am, d4m, spm)
        T_gt_s2t_row = T_gt_s2t(row)
        T_gt_c2i = np.linalg.inv(T_gt_s2t_row)
        S = _S4(Q)
        cm = _cand_metrics(bTs, T_gt_c2i, S)   # FIX: GT must be cloud->image (c2i)
        sel_pool = int(inner['selected_pool_index']); sel_j = bank.index(sel_pool)
        bm = fr['branches']['new_multiev']['metric']
        if int(cm['RR'][sel_j]) != int(bm['RR']) or abs(float(cm['RRE'][sel_j]) - float(bm['RRE'])) > 1e-6:
            raise ValueError(f'{ds}/{pid} bank reconstruction mismatch with archived selected metric')
        t1 = time.time()
        recs = [eval_instance_pose(T, src, tgt, K) for T in bTs]
        timing['candidate_eval_s'] += time.time() - t1
        raw_scores = {k: np.asarray([r[k] for r in recs], float) for k in CHANNELS_NEW}
        z_scores = {k: _zscore(raw_scores[k]) for k in CHANNELS_NEW}
        supports = {k: np.asarray([r[k] for r in recs], float) for k in SUPPORT_KEYS}
        ex_z = {}
        for k in D1D_CHANNEL_ORDER:
            v = inner.get('candidate_z_scores', {}).get(k)
            if v is None or len(v) != len(bank):
                v = _zscore(np.asarray([inner['channels_all'][k][i] for i in bank], float))
            ex_z[k] = np.asarray(v, float)
        comb = np.asarray(inner['candidate_combined_scores'], float)
        if len(comb) != len(bank) or int(np.argmax(comb)) != sel_j:
            raise ValueError(f'{ds}/{pid} combined score reconstruction mismatch')
        metrics = dict(RR=cm['RR'].astype(int), RRE=cm['RRE'].astype(float), RTE=cm['RTE'].astype(float))
        all_rows.append(dict(dataset=ds, pair_id=pid, scene=scene,
                             oracle=int(cm['RR'].max() == 1),
                             selected_RR=int(cm['RR'][sel_j]),
                             bank_pool_indices=bank,
                             existing_z={k: np.asarray(v, float).tolist() for k, v in ex_z.items()},
                             existing_combined=comb.tolist(),
                             new_raw={k: np.asarray(v, float).tolist() for k, v in raw_scores.items()},
                             new_z={k: np.asarray(v, float).tolist() for k, v in z_scores.items()},
                             supports={k: np.asarray(v, float).tolist() for k, v in supports.items()},
                             metrics=dict(RR=metrics['RR'].tolist(), RRE=metrics['RRE'].tolist(),
                                          RTE=metrics['RTE'].tolist()),
                             sam3=dict(raw_query_count=fm.get('raw_query_count', fm.get('n_total_detections')),
                                       raw_query_count_note='raw query slots, NOT instance count',
                                       t_infer_s=fm.get('t_infer_s')),
                             texture=texture_proxy(row['source_rgb'])))
        # Offline GT observability controls
        g = eval_instance_pose(T_gt_s2t_row, src, tgt, K)
        ctrls = []
        if not args.skip_controls:
            t2 = time.time()
            for cname, ckind, Td in ctrl_T:
                c = eval_instance_pose(Td @ T_gt_s2t_row, src, tgt, K)
                ctrls.append(dict(name=cname, kind=ckind, **c))
            timing['control_eval_s'] += time.time() - t2
        gt_obs.append(dict(dataset=ds, pair_id=pid, scene=scene, gt=g, controls=ctrls))
        # Offline GT-depth intervention diagnostic (never used in scoring/selection)
        if not args.skip_gt_depth and row.get('source_depth_gt'):
            try:
                gt_im = np.asarray(Image.open(row['source_depth_gt'])).astype(np.float64)
                if gt_im.shape == Ds.shape and gt_im.max() > 0:
                    Dgt = (gt_im / 1000.0).astype(np.float32)  # dataset GT depth PNG is millimetres
                    t3 = time.time()
                    src_gt = build_source_grid(Dgt, K, M_s, Gx_s, Gy_s)
                    g_gt = eval_instance_pose(T_gt_s2t_row, src_gt, tgt, K)
                    # small fixed subset of controls for GT-depth intervention
                    c_sub = []
                    for cname, ckind, Td in ctrl_T[::6]:
                        c_sub.append(dict(name=cname, kind=ckind, **eval_instance_pose(Td @ T_gt_s2t_row, src_gt, tgt, K)))
                    timing['gt_depth_eval_s'] += time.time() - t3
                    gt_depth_obs.append(dict(dataset=ds, pair_id=pid, scene=scene, gt=g_gt, controls=c_sub))
            except Exception as e:
                timing['gt_depth_error'] = repr(e)
        if (pi + 1) % 8 == 0:
            print('processed %d/%d elapsed %.1fs' % (pi + 1, len(pj), time.time() - t0), flush=True)
    timing['total_main_s'] = float(time.time() - t_all0)

    # ===== per-dataset channel evaluation =====
    datasets = ('7scenes', 'scannet')
    channel_results = {}
    for ds in datasets:
        ds_rows = [r for r in all_rows if r['dataset'] == ds]
        if not ds_rows:
            continue
        combined_idx_map = {r['pair_id']: int(np.argmax(r['existing_combined'])) for r in ds_rows}
        score_maps = {}
        for k in D1D_CHANNEL_ORDER:
            score_maps['existing_' + k] = {r['pair_id']: np.asarray(r['existing_z'][k], float) for r in ds_rows}
        score_maps['existing_combined'] = {r['pair_id']: np.asarray(r['existing_combined'], float) for r in ds_rows}
        for k in CHANNELS_NEW:
            score_maps['inst_' + k] = {r['pair_id']: np.asarray(r['new_z'][k], float) for r in ds_rows}
        # fixed single fusion rule for primary channel only (diagnostic; no tuning)
        score_maps['combined_plus_' + PRIMARY + '_w1'] = {
            r['pair_id']: np.asarray(r['existing_combined'], float) + np.asarray(r['new_z']['occ_dir'], float)
            for r in ds_rows}
        # offline conditional residuals (explanatory only; NOT a selector)
        feat_full = ['combined'] + list(D1D_CHANNEL_ORDER) + list(SUPPORT_KEYS)
        feat_old = ['combined'] + list(D1D_CHANNEL_ORDER)
        for tgt_key in ('occ_dir', 'surface', 'boundary'):
            for fname, feats in (('cond_old', feat_old), ('cond_old_support', feat_full)):
                res = conditional_residual(ds_rows, tgt_key, feats)
                if res is not None:
                    score_maps[f'inst_{tgt_key}_{fname}'] = res
        channel_results[ds] = {name: channel_eval_dataset(ds_rows, sc, combined_idx_map)
                               for name, sc in score_maps.items()}

    # ===== GT observability summary per dataset (scene-macro + pooled) =====
    def summarize_obs(obs_list):
        from collections import defaultdict
        out = {}
        for ds in datasets:
            sub = [x for x in obs_list if x['dataset'] == ds]
            if not sub:
                continue
            scs = defaultdict(list)
            for x in sub: scs[x['scene']].append(x)
            comps = ('boundary', 'surface', 'free_safe', 'occ_dir', 'occ_undir', 'occ_signflip',
                     'occ_shuffled', 'occ_spatial_shift', 'occ_da3', 'occ_cross_mn_gw',
                     'occ_cross_gn_mw', 'rho_m', 'rho_b', 'rho_surface', 'rho_occ')
            d = dict(n_pairs=len(sub), n_scenes=len(scs), components={})
            for comp in comps:
                # near/far control means separately
                vals = {}
                for kind_set in ('near', 'far'):
                    dsets = []
                    fracs = []
                    for x in sub:
                        cs = [c[comp] for c in x['controls'] if (c['kind'] == kind_set or c['kind'].startswith(kind_set))]
                        if not cs:
                            continue
                        cmean = float(np.mean(cs))
                        diff = x['gt'][comp] - cmean
                        # sign convention: free_safe higher=better; all other comps we report raw diff
                        dsets.append(diff)
                        fracs.append(float(diff > 0))
                    vals[kind_set] = dict(
                        mean_gt_minus_ctrl=float(np.mean(dsets)) if dsets else None,
                        median_gt_minus_ctrl=float(np.median(dsets)) if dsets else None,
                        frac_gt_gt_ctrl=float(np.mean(fracs)) if fracs else None)
                # scene macro over scenes for near/far diffs (recompute simple per-scene macro means)
                for kind_set in ('near', 'far'):
                    scene_d = []
                    for sc, xs in scs.items():
                        dd = []
                        for x in xs:
                            cs = [c[comp] for c in x['controls'] if (c['kind'] == kind_set or c['kind'].startswith(kind_set))]
                            if cs: dd.append(x['gt'][comp] - float(np.mean(cs)))
                        if dd: scene_d.append(float(np.mean(dd)))
                    vals[kind_set]['scene_macro_mean_gt_minus_ctrl'] = float(np.mean(scene_d)) if scene_d else None
                d['components'][comp] = dict(
                    gt_mean=float(np.mean([x['gt'][comp] for x in sub])),
                    gt_median=float(np.median([x['gt'][comp] for x in sub])),
                    **{f'{k}_{kk}': vv for k, v in vals.items() for kk, vv in v.items()})
            out[ds] = d
        return out

    obs_summary = summarize_obs(gt_obs)
    gt_depth_summary = summarize_obs(gt_depth_obs) if gt_depth_obs else {}

    out = dict(
        config=dict(protocol='PICF-P1-20261220', pilot_pairs=args.pairs, n_pairs=len(all_rows),
                    stride=STRIDE, sigma_blur=SIGMA_BLUR, front_eps=FRONT_EPS,
                    sigma_log_depth=SIGMA_LOG_DEPTH, sigma_occ=SIGMA_OCC,
                    tau_free=TAU_FREE, delta_occ_px=DELTA_OCC_PX,
                    primary_channel=PRIMARY,
                    control_specs=[(n, k, v, a) for n, k, v, a in CONTROL_SPECS],
                    note='GT only offline metrics/observability; no threshold in scoring; fixed constants; pilot not default; raw SAM3 forward_grounding'),
        channel_results_by_dataset=channel_results,
        gt_observability=obs_summary,
        gt_depth_intervention=gt_depth_summary,
        timing=dict(**timing, sam3_t_load_s_first=float(np.mean(sam3_load)) if sam3_load else None,
                    sam3_t_infer_s_mean=float(np.mean(sam3_infer)) if sam3_infer else None,
                    sam3_t_infer_s_median=float(np.median(sam3_infer)) if sam3_infer else None,
                    n_unique_source_frames=len(set((r['dataset'], r['source_rgb']) for r in pj)),
                    note='heavy controls + target renders; reported for pilot cost transparency; not end-to-end FPS'),
        rows=all_rows,
        gt_obs=gt_obs,
        gt_depth_obs=gt_depth_obs,
    )
    outp = Path(args.out); outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(outp, 'w'), indent=1)
    print('\nSAVED', outp, 'elapsed %.1fs' % timing['total_main_s'])
    for ds in datasets:
        if ds not in channel_results:
            continue
        print('\n=== %s (%d pairs) ===' % (ds, channel_results[ds]['existing_combined']['n_pairs']))
        for name in ['existing_combined', 'existing_normal_dot', 'existing_d5', 'existing_edge_cd',
                     'inst_occ_dir', 'inst_occ_undir', 'inst_occ_signflip', 'inst_occ_shuffled',
                     'inst_occ_spatial_shift', 'inst_occ_da3', 'inst_occ_cross_mn_gw', 'inst_occ_cross_gn_mw',
                     'inst_surface', 'inst_free_safe', 'inst_boundary', 'combined_plus_' + PRIMARY + '_w1',
                     'inst_occ_dir_cond_old', 'inst_occ_dir_cond_old_support']:
            if name in channel_results[ds]:
                r = channel_results[ds][name]
                print('%-32s RR %.4f RRE %.3f/%.3f RTE %.4f/%.4f bad %.4f/%d AUC %.4f top1/or %.4f rep/reg %d/%d miss %d/%d dRR %+0.4f CI[%+0.4f,%+0.4f]' % (
                    name, r['selected_RR_scene_macro'], r['selected_RRE_mean_scene_macro'],
                    r['selected_RRE_median_scene_macro'], r['selected_RTE_mean_scene_macro'],
                    r['selected_RTE_median_scene_macro'], r['bad_rate_scene_macro'], r['bad_total'],
                    r['within_pair_AUC_scene_macro'] or 0, r['top1_RR_given_oracle_scene_macro'] or 0,
                    r['paired_repairs_vs_combined'], r['paired_regressions_vs_combined'],
                    r['selection_miss_repairs'], r['selection_miss_n'],
                    r['delta_RR_scene_macro_vs_combined'], r['delta_RR_scene_bootstrap95_CI'][0],
                    r['delta_RR_scene_bootstrap95_CI'][1]))
    print('\nGT observability primary components (near/far control diffs):')
    print(json.dumps({ds: {k: {kk: vv for kk, vv in obs_summary[ds]['components'][k].items()
                               if 'scene_macro_mean' in kk or 'frac' in kk}
                           for k in ('occ_dir', 'occ_undir', 'occ_signflip', 'occ_shuffled',
                                     'occ_da3', 'occ_cross_mn_gw', 'occ_cross_gn_mw', 'surface', 'free_safe')}
                    for ds in obs_summary}, indent=1))
    print('timing', json.dumps(timing, indent=1))


if __name__ == '__main__':
    main()
