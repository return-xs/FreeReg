"""P12: spatially-aligned multi-channel structural comparison WITH key-edge detection.

Channels: depth grayscale, perspective normals, plane labels, and — required —
key structural edges (plane-label boundaries, dihedral >= 20 deg, crease vs
occlusion split by depth jump).

Both sides run the SAME edge detector:
  source  : DA3 depth -> plane labels/normals -> boundary + dihedral filter
  rendered: target metric depth/planes/normals z-buffered at candidate pose ->
            same boundary + dihedral filter

Scores at the SAME pixels:
  edge F1 (source edges vs rendered edges; orientation-gated variant too)
  normal |cos| excluding edge bands (boundary normals are invalid)
  plane-label normal |cos|
Controls:
  global statistics (histograms, no spatial alignment)
  shifted rendered edges (same density, wrong location)

Candidates: A + rotY +-3/+-6 + tX +-0.15.  GT only for RRE/RTE reporting.
"""
import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, '.')
from experiments.freereg_creasepnp import common as C  # noqa: E402
from experiments.freereg_creasepnp.p4_generative_view import arm_A, perturb  # noqa: E402

ROOT = Path('.').resolve()
OUT = ROOT / 'output/freereg_creasepnp'
EDGE = OUT / 'edgeviz'
CACHE = ROOT / 'output/matchanything/strict_holdout_cache_roma.pkl'


def backproject(D, K):
    H, W = D.shape
    v, u = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
    return np.stack([(u - K[0, 2]) / K[0, 0] * D,
                     (v - K[1, 2]) / K[1, 1] * D, D], -1)


def render_target_channels(scene, tgt, T_st, H, W, K_s, K_t, Dt, Lt, Nt):
    """Z-buffer target depth, plane label, and rotated normal at the source grid."""
    T = np.linalg.inv(T_st)
    R, t = T[:3, :3], T[:3, 3]
    X = backproject(Dt, K_t)
    valid = Dt > 0.05
    X = X[valid]
    lab = Lt[valid]
    Y = X @ R.T + t
    z = Y[:, 2]
    ok = z > 0.2
    u = K_s[0, 0] * Y[:, 0] / np.maximum(z, 1e-6) + K_s[0, 2]
    v = K_s[1, 1] * Y[:, 1] / np.maximum(z, 1e-6) + K_s[1, 2]
    ok &= (u >= 0) & (u < W - 1) & (v >= 0) & (v < H - 1)
    uu = np.clip(np.round(u[ok]), 0, W - 1).astype(int)
    vv = np.clip(np.round(v[ok]), 0, H - 1).astype(int)
    zz = z[ok]; ll = lab[ok]
    order = np.argsort(-zz)                 # far first, near overwrites
    uu, vv, zz, ll = uu[order], vv[order], zz[order], ll[order]
    Dr = np.zeros((H, W), np.float32)
    Lr = np.full((H, W), -1, np.int32)
    Dr[vv, uu] = zz
    Lr[vv, uu] = ll
    Nr = np.zeros((H, W, 3), np.float32)
    good = Lr >= 0
    Nr[good] = (R @ Nt[Lr[good]].T).T
    return Dr, Lr, Nr


def boundary_edges(L, D, N, min_angle=20.0, jump=0.05, relative=False):
    """Key structural edges: label boundary + dihedral filter; crease vs occlusion."""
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


def edge_f1(a, b, valid, r=2):
    a = a.astype(bool) & valid; b = b.astype(bool) & valid
    if a.sum() < 50 or b.sum() < 50:
        return 0.0
    da, db = dil(a, r), dil(b, r)
    p = (a & db).sum() / max(a.sum(), 1)
    rec = (b & da).sum() / max(b.sum(), 1)
    return float(2 * p * rec / max(p + rec, 1e-9))


def edge_orient(m):
    gx = cv2.Sobel(m.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(m.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    return (np.degrees(np.arctan2(gy, gx)) + 180) % 180


def hist_intersection(a, b, bins=18, rng=(0, 180)):
    ha, _ = np.histogram(a, bins=bins, range=rng)
    hb, _ = np.histogram(b, bins=bins, range=rng)
    ha = ha / max(ha.sum(), 1); hb = hb / max(hb.sum(), 1)
    return float(np.minimum(ha, hb).sum())


def score_candidate(T, Ds, Ls, Ns_lab, Ns_px, Ks, Dt, Lt, Nt, Kt, Hs, Ws, shift=0):
    Dr, Lr, Nr = render_target_channels('', '', T, Hs, Ws, Ks, Kt, Dt, Lt, Nt)
    common = (Dr > 0) & (Ds > 0) & (Ls >= 0) & (Lr >= 0)
    if common.sum() < 500:
        return None
    ec_s, eo_s = boundary_edges(Ls, Ds, Ns_lab, 20.0, 0.05, relative=True)
    ec_r, eo_r = boundary_edges(Lr, Dr, Nt, 20.0, 0.05, relative=False)
    es = (ec_s | eo_s).astype(np.uint8)
    er = (ec_r | eo_r).astype(np.uint8)
    if shift:
        er = np.roll(np.roll(er, shift, 0), shift, 1)
        eo_r = np.roll(np.roll(eo_r, shift, 0), shift, 1)
        Lr_s = np.roll(np.roll(Lr, shift, 0), shift, 1)
    else:
        Lr_s = Lr
    valid = dil(common, 2)
    f1 = edge_f1(es, er, valid, 2)
    # orientation agreement on matched edge pixels
    band = dil(es | er, 2)
    ms = (es > 0) & band & valid; mr = (er > 0) & band & valid
    if ms.sum() > 50 and mr.sum() > 50:
        a1 = edge_orient(es)[ms]; a2 = edge_orient(er)[mr]
        h1, _ = np.histogram(a1, bins=18, range=(0, 180))
        h2, _ = np.histogram(a2, bins=18, range=(0, 180))
        orient = float(np.minimum(h1 / max(h1.sum(), 1), h2 / max(h2.sum(), 1)).sum())
    else:
        orient = 0.0
    # normals away from edges; keep boundary normals out
    nband = dil(es | er, 3)
    okn = common & ~nband
    ncos = float(np.mean(np.abs(np.sum(Ns_px[okn] * Nr[okn], 1)))) if okn.sum() > 200 else 0.0
    # plane-label normal agreement (source label vs rendered target label)
    okp = common
    pcos = float(np.mean(np.abs(np.sum(Ns_lab[Ls[okp]] * Nr[okp], 1)))) if okp.sum() > 200 else 0.0
    # global-statistics control: orientation histograms + normal z hist, no spatial alignment
    g_edge = hist_intersection(edge_orient(es)[es > 0], edge_orient(er)[er > 0])
    g_norm = hist_intersection(Ns_px[okn][:, 2], Nr[okn][:, 2], bins=20, rng=(-1, 1))
    combined = float(np.mean([f1, ncos, pcos]))
    return dict(edge_f1=f1, edge_orient=orient, normal_cos=ncos, plane_cos=pcos,
                global_edge=g_edge, global_norm=g_norm, combined=combined,
                coverage=float(common.mean()), n_common=int(common.sum()))


def main():
    data = pickle.load(open(CACHE, 'rb'))['scannet']
    rows = []
    for idx in (23, 0):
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
            np.savez_compressed(sp, L=Ls, N=Ns, edges_from_labels=None)
        z2 = np.load(EDGE / f'tgt_labels_{scene}_{tgt}.npz'); Lt, Nt = z2['L'], z2['N']
        Ns_p, _ = C.perspective_normals(dsrc, C.K_S, smooth=5)
        T_A = arm_A(e)
        cands = [('A', T_A)]
        for dr in (-6, -3, 3, 6):
            cands.append((f'rotY{dr:+d}', perturb(T_A, dr=dr, axis='y')))
        for dt in (-0.15, 0.15):
            cands.append((f'tX{dt:+.2f}', perturb(T_A, dt=dt)))
        for name, T in cands:
            sc = score_candidate(T, dsrc, Ls, Ns, Ns_p, C.K_S, A['Dt'], Lt, Nt, C.K_T,
                                 A['rgb'].shape[0], A['rgb'].shape[1])
            sc['shift'] = score_candidate(T, dsrc, Ls, Ns, Ns_p, C.K_S, A['Dt'], Lt, Nt,
                                          C.K_T, A['rgb'].shape[0], A['rgb'].shape[1], shift=40)
            rre, rte = C.pose_err(e['gt'], T)
            row = dict(pair=idx, pose=name, rre=float(rre), rte=float(rte), **sc)
            rows.append(row)
            print(json.dumps({k: v for k, v in row.items() if k != 'shift'}), flush=True)
    json.dump(rows, open(OUT / 'p12_multichannel.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
