"""P13: fixed multi-channel structural comparison (edge term + rendering).

Fixes over P12:
  1. Surfel rendering: each target pixel splats a small disk at the source grid
     (no single-pixel holes); z-buffer still keeps the nearest surface.
  2. Fixed source edge support: all source structural edge pixels are scored;
     edges outside the rendered coverage are penalized, not deleted.
  3. Per-physical-edge normalization: connected edge components, equal weight.
  4. Bidirectional truncated Chamfer with local orientation gate and
     crease/occlusion type separation.
  5. Non-circular shifted control (warpAffine with zero border).
  6. Arms B (normal+plane only), C (B+original F1), D (B+fixed edge), E
     (reliability-gated edge).

Dev candidates: A + 6-DoF perturbations (rot x/y/z +-3 deg, trans x/y/z +-0.1 m).
GT only for reporting RRE/RTE and success flags.
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, '.')
from experiments.freereg_creasepnp import common as C  # noqa: E402
from experiments.freereg_creasepnp.p4_generative_view import arm_A  # noqa: E402

ROOT = Path('.').resolve()
OUT = ROOT / 'output/freereg_creasepnp'
EDGE = OUT / 'edgeviz'
CACHE = ROOT / 'output/matchanything/strict_holdout_cache_roma.pkl'


def backproject(D, K):
    H, W = D.shape
    v, u = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
    return np.stack([(u - K[0, 2]) / K[0, 0] * D,
                     (v - K[1, 2]) / K[1, 1] * D, D], -1)


def render_surfel(T_st, Dt, Lt, Nt, Kt, Hs, Ws, Ks, r=2):
    """Splat each target pixel disk; nearest-surface z-buffer."""
    T = np.linalg.inv(T_st)
    R, t = T[:3, :3], T[:3, 3]
    X = backproject(Dt, Kt)
    valid = Dt > 0.05
    X = X[valid]; lab = Lt[valid]
    Y = X @ R.T + t
    z = Y[:, 2]
    ok = z > 0.2
    u = Ks[0, 0] * Y[:, 0] / np.maximum(z, 1e-6) + Ks[0, 2]
    v = Ks[1, 1] * Y[:, 1] / np.maximum(z, 1e-6) + Ks[1, 2]
    ok &= (u >= 0) & (u < Ws - 1) & (v >= 0) & (v < Hs - 1)
    u = np.round(u[ok]).astype(int); v = np.round(v[ok]).astype(int)
    z = z[ok]; lab = lab[ok]
    Zb = np.full((Hs, Ws), np.inf, np.float32)
    Lb = np.full((Hs, Ws), -1, np.int32)
    Nb = np.zeros((Hs, Ws, 3), np.float32)
    nlab = R @ Nt.T  # rotated label normals (3, K)
    offs = [(dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1)
            if dy * dy + dx * dx <= r * r + 1]
    for dy, dx in offs:
        uu = u + dx; vv = v + dy
        m = (uu >= 0) & (uu < Ws) & (vv >= 0) & (vv < Hs)
        uu, vv, zz, ll = uu[m], vv[m], z[m], lab[m]
        better = zz < Zb[vv, uu]
        uu, vv, zz, ll = uu[better], vv[better], zz[better], ll[better]
        Zb[vv, uu] = zz
        Lb[vv, uu] = ll
        Nb[vv, uu] = nlab[:, ll].T
    Dr = np.where(np.isfinite(Zb), Zb, 0.0).astype(np.float32)
    return Dr, Lb, Nb, Dr > 0


def boundary_split(L, D, N, min_angle=20.0, jump=0.05, relative=False):
    H, W = L.shape
    ec = np.zeros((H, W), np.uint8); eo = np.zeros((H, W), np.uint8)
    for dy, dx in ((0, 1), (1, 0)):
        a = L[:H - dy, :W - dx]; b = L[dy:, dx:]
        sel = (a >= 0) & (b >= 0) & (a != b)
        ys, xs = np.nonzero(sel)
        if len(ys) == 0:
            continue
        ia = a[ys, xs].astype(int); ib = b[ys, xs].astype(int)
        ang = np.degrees(np.arccos(np.clip(np.abs(np.sum(N[ia] * N[ib], 1)), -1, 1)))
        keep = ang >= min_angle
        ys, xs = ys[keep], xs[keep]
        d1 = D[ys, xs]; d2 = D[ys + dy, xs + dx]
        thr = jump * np.maximum(np.abs(d1), np.abs(d2)) if relative else jump
        occ = np.abs(d1 - d2) > thr
        for y, x, o in zip(ys, xs, occ):
            (eo if o else ec)[y, x] = 1
    return ec, eo


def dil(m, r=2):
    return cv2.dilate(m.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0


def comps(mask, min_px=30):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    out = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < min_px:
            continue
        ys, xs = np.nonzero(lab == i)
        out.append((ys, xs))
    return out


def orient_map(mask, rad=2):
    """Local tangent orientation (deg, mod 180) from image moments."""
    m = mask.astype(np.float32)
    H, W = m.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    k = 2 * rad + 1
    S = cv2.boxFilter(m, -1, (k, k), normalize=True)
    Sx = cv2.boxFilter(m * xx, -1, (k, k), normalize=True)
    Sy = cv2.boxFilter(m * yy, -1, (k, k), normalize=True)
    Sxx = cv2.boxFilter(m * xx * xx, -1, (k, k), normalize=True)
    Syy = cv2.boxFilter(m * yy * yy, -1, (k, k), normalize=True)
    Sxy = cv2.boxFilter(m * xx * yy, -1, (k, k), normalize=True)
    mx = Sx / np.maximum(S, 1e-6); my = Sy / np.maximum(S, 1e-6)
    cxx = Sxx / np.maximum(S, 1e-6) - mx * mx
    cyy = Syy / np.maximum(S, 1e-6) - my * my
    cxy = Sxy / np.maximum(S, 1e-6) - mx * my
    theta = 0.5 * np.arctan2(2 * cxy, cxx - cyy)  # major axis
    return (np.degrees(theta) + 180) % 180


def nearest_map(other_mask):
    """For every pixel, nearest other-mask pixel coordinate and orientation."""
    dt, lab = cv2.distanceTransformWithLabels(
        (1 - other_mask).astype(np.uint8), cv2.DIST_L2, 5,
        labelType=cv2.DIST_LABEL_PIXEL)
    ys_o, xs_o = np.nonzero(other_mask)
    lo = lab[ys_o, xs_o]
    maxl = int(max(lab.max(), lo.max(), 1))
    cy = np.zeros(maxl + 1); cx = np.zeros(maxl + 1)
    cy[lo] = ys_o; cx[lo] = xs_o
    om = orient_map(other_mask)
    oo = np.zeros(maxl + 1); oo[lo] = om[ys_o, xs_o]
    return dt, lab, cy, cx, oo


def chamfer_score(src_mask, tgt_mask, tau=20.0, ori_thr=35.0):
    """Bidirectional truncated Chamfer, per physical component, orientation-gated."""
    if src_mask.sum() < 30 or tgt_mask.sum() < 30:
        return 0.0, 0, 0
    dt_t, lab_t, cy, cx, oo = nearest_map(tgt_mask)
    om_s = orient_map(src_mask)
    sc = []
    for ys, xs in comps(src_mask):
        d = dt_t[ys, xs]
        lab = lab_t[ys, xs]
        o_s = om_s[ys, xs]
        o_t = oo[lab]
        ang = np.abs(((o_s - o_t + 90) % 180) - 90)
        ok = (d <= tau) & (ang <= ori_thr)
        miss = np.where(ok, d, tau)
        sc.append(1.0 - float(np.mean(miss)) / tau)
    dt_s, lab_s, cy2, cx2, oo2 = nearest_map(src_mask)
    om_t = orient_map(tgt_mask)
    for ys, xs in comps(tgt_mask):
        d = dt_s[ys, xs]
        lab = lab_s[ys, xs]
        o_t = om_t[ys, xs]
        o_s = oo2[lab]
        ang = np.abs(((o_t - o_s + 90) % 180) - 90)
        ok = (d <= tau) & (ang <= ori_thr)
        miss = np.where(ok, d, tau)
        sc.append(1.0 - float(np.mean(miss)) / tau)
    if not sc:
        return 0.0, 0, 0
    return float(np.mean(sc)), len(comps(src_mask)), len(comps(tgt_mask))


def edge_terms(Es, Er, Es_c, Es_o, Er_c, Er_o, tau=20.0):
    """Type-matched, component-normalized edge score + original F1."""
    s_c, nc_s, _ = chamfer_score(Es_c, Er_c, tau)
    s_o, no_s, _ = chamfer_score(Es_o, Er_o, tau)
    vals = [v for v in (s_c, s_o) if v > 0]
    fixed = float(np.mean(vals)) if vals else 0.0
    # original F1 (for arm C), on the union masks
    a = Es.astype(bool); b = Er.astype(bool)
    if a.sum() > 30 and b.sum() > 30:
        p = (a & dil(b, 2)).sum() / a.sum()
        r = (b & dil(a, 2)).sum() / b.sum()
        f1 = float(2 * p * r / max(p + r, 1e-9))
    else:
        f1 = 0.0
    return fixed, f1


def score_candidate(T, Ds, Ls, Ns_lab, Ns_px, Es, Es_c, Es_o,
                    Dt, Lt, Nt, Hs, Ws, shift=0, tau=20.0):
    Dr, Lr, Nr, cov = render_surfel(T, Dt, Lt, Nt, C.K_T, Hs, Ws, C.K_S, r=2)
    common = (Dr > 0) & (Ds > 0) & (Ls >= 0) & (Lr >= 0)
    if common.sum() < 500:
        return None
    Er_c, Er_o = boundary_split(Lr, Dr, Nt, 20.0, 0.05, False)
    Er = (Er_c | Er_o).astype(np.uint8)
    if shift:
        M = np.float32([[1, 0, shift], [0, 1, shift]])
        Er = cv2.warpAffine(Er, M, (Ws, Hs), flags=cv2.INTER_NEAREST, borderValue=0)
        Er_c = cv2.warpAffine(Er_c, M, (Ws, Hs), flags=cv2.INTER_NEAREST, borderValue=0)
        Er_o = cv2.warpAffine(Er_o, M, (Ws, Hs), flags=cv2.INTER_NEAREST, borderValue=0)
        cov = cv2.warpAffine(cov.astype(np.uint8), M, (Ws, Hs),
                             flags=cv2.INTER_NEAREST, borderValue=0) > 0
    # fixed source support: every source edge pixel counts; outside coverage = miss
    ys, xs = np.nonzero(Es)
    supported = cov[ys, xs]
    fixed_e, f1 = edge_terms(Es, Er, Es_c, Es_o, Er_c, Er_o, tau)
    # penalize unsupported source edges explicitly (not delete them)
    frac_sup = float(supported.mean()) if len(ys) else 0.0
    fixed_e = fixed_e * frac_sup
    # normals/planes with a frozen source-edge exclusion band
    band = dil(Es, 3)
    okn = common & ~band
    ncos = float(np.mean(np.abs(np.sum(Ns_px[okn] * Nr[okn], 1)))) if okn.sum() > 200 else 0.0
    okp = common
    pcos = float(np.mean(np.abs(np.sum(Ns_lab[Ls[okp]] * Nr[okp], 1)))) if okp.sum() > 200 else 0.0
    B = 0.5 * (ncos + pcos)
    Cscore = 0.5 * (B + f1)
    D = 0.5 * (B + fixed_e)
    # reliability of the edge evidence: coverage, independent components, diversity
    n_s = len(comps(Es)); n_r = len(comps(Er))
    o = orient_map(Er)[Er > 0]
    if len(o) > 50:
        h, _ = np.histogram(o, bins=12, range=(0, 180))
        p = h / max(h.sum(), 1); ent = float(-(p[p > 0] * np.log(p[p > 0])).sum())
    else:
        ent = 0.0
    reliable = (frac_sup >= 0.4) and (n_s >= 5) and (n_r >= 5) and (ent >= 1.0)
    E = D if reliable else B
    return dict(normal_cos=ncos, plane_cos=pcos, edge_fixed=fixed_e, edge_f1=f1,
                B=B, C=Cscore, D=D, E=E, coverage=float(common.mean()),
                edge_support=frac_sup, n_src_edges=n_s, n_tgt_edges=n_r,
                orient_entropy=ent, reliable=bool(reliable), n_common=int(common.sum()))


def perturb6(T, drv, dtv):
    R, _ = cv2.Rodrigues(np.asarray(drv, float).reshape(3, 1))
    T2 = T.copy(); T2[:3, :3] = R @ T[:3, :3]
    T2[:3, 3] = T[:3, 3] + np.asarray(dtv, float)
    return T2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--indices', default='23,0')
    ap.add_argument('--out', default='p13_dev')
    args = ap.parse_args()
    data = pickle.load(open(CACHE, 'rb'))['scannet']
    rows = []
    for idx in [int(x) for x in args.indices.split(',') if x.strip()]:
        e = data[idx]; scene, src, tgt = e['pair']
        A = C.load_assets(scene, src, tgt)
        dsrc = np.load(ROOT / 'output/freereg_da3/strict-full-scannet' / scene /
                       'zoe' / f'{src}.depth.gen.npy').astype(np.float32)
        dsrc[~np.isfinite(dsrc) | (dsrc <= 0)] = 0
        sp = EDGE / f'src_edges_{scene}_{src}.npz'
        if sp.exists():
            z = np.load(sp); Ls, Ns = z['L'], z['N']
        else:
            Ls, Ns, _ = C.source_plane_labels(dsrc, C.K_S)
            np.savez_compressed(sp, L=Ls, N=Ns)
        tp = EDGE / f'tgt_labels_{scene}_{tgt}.npz'
        if tp.exists():
            z = np.load(tp); Lt, Nt = z['L'], z['N']
        else:
            Lt, Nt, _ = C.source_plane_labels(A['Dt'], C.K_T)
            np.savez_compressed(tp, L=Lt, N=Nt)
        Ns_px, _ = C.perspective_normals(dsrc, C.K_S, smooth=5)
        Es_c, Es_o = boundary_split(Ls, dsrc, Ns, 20.0, 0.05, True)
        Es = (Es_c | Es_o).astype(np.uint8)
        T_A = arm_A(e)
        cands = [('A', T_A)]
        for ax, i in (('x', 0), ('y', 1), ('z', 2)):
            for dr in (-3, 3):
                v = np.zeros(3); v[i] = np.radians(dr)
                cands.append((f'rot{ax}{dr:+d}', perturb6(T_A, v, np.zeros(3))))
        for ax, i in (('x', 0), ('y', 1), ('z', 2)):
            for dt in (-0.1, 0.1):
                v = np.zeros(3); v[i] = dt
                cands.append((f't{ax}{dt:+.1f}', perturb6(T_A, np.zeros(3), v)))
        for name, T in cands:
            sc = score_candidate(T, dsrc, Ls, Ns, Ns_px, Es, Es_c, Es_o,
                                 A['Dt'], Lt, Nt, A['rgb'].shape[0], A['rgb'].shape[1])
            if sc is None:
                continue
            sc['shift'] = score_candidate(T, dsrc, Ls, Ns, Ns_px, Es, Es_c, Es_o,
                                          A['Dt'], Lt, Nt, A['rgb'].shape[0],
                                          A['rgb'].shape[1], shift=40)
            rre, rte = C.pose_err(e['gt'], T)
            row = dict(pair=idx, pose=name, rre=float(rre), rte=float(rte), **sc)
            rows.append(row)
            print(json.dumps({k: v for k, v in row.items() if k != 'shift'}), flush=True)
    json.dump(rows, open(OUT / f'{args.out}.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
