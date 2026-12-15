"""P11 (corrected): plane-agreement candidate score, salvage of E54.

Fixes from review:
  - target normals must be rotated into the source frame: n_s = R_ts n_t
  - exclude target label -1 (unassigned) instead of indexing Nt[-1]
  - per-plane equal weight (a large plane must not dominate)
  - visibility: keep a target point only if its projected z matches the
    full-surface z-buffer at that pixel
  - report coverage on the same valid-target denominator

Candidates: A + rotY +-3/+-6 + tX +-0.15.  GT is used only to report RRE/RTE.
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, '.')
from experiments.freereg_creasepnp import common as C  # noqa: E402
from experiments.freereg_creasepnp.p4_generative_view import (  # noqa: E402
    arm_A, perturb, render_target_at_source)

ROOT = Path('.').resolve()
OUT = ROOT / 'output/freereg_creasepnp'
CACHE = ROOT / 'output/matchanything/strict_holdout_cache_roma.pkl'


def backproject(D, K):
    H, W = D.shape
    v, u = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
    return np.stack([(u - K[0, 2]) / K[0, 0] * D,
                     (v - K[1, 2]) / K[1, 1] * D, D], -1)


def score_planes(T_st, X, lab_t, Ks, Ls, Ns, Nt, Hs, Ws, Dvis, thr=20.0, mode='cos'):
    T = np.linalg.inv(T_st)
    R = T[:3, :3]
    Y = X @ R.T + T[:3, 3]
    z = Y[:, 2]
    ok = z > 0.2
    u = Ks[0, 0] * Y[:, 0] / np.maximum(z, 1e-6) + Ks[0, 2]
    v = Ks[1, 1] * Y[:, 1] / np.maximum(z, 1e-6) + Ks[1, 2]
    ok &= (u >= 0) & (u < Ws - 1) & (v >= 0) & (v < Hs - 1)
    ui = np.clip(np.round(u), 0, Ws - 1).astype(int)
    vi = np.clip(np.round(v), 0, Hs - 1).astype(int)
    # visibility against the full target z-buffer rendered at this pose
    dz = Dvis[vi, ui]
    ok &= (dz > 0) & (np.abs(z - dz) < 0.05)
    ls = Ls[vi, ui]
    ok &= (ls >= 0) & (lab_t >= 0)
    if ok.sum() < 200:
        return -1.0, 0.0
    ls = ls[ok]; lt = lab_t[ok]
    total, wsum = 0.0, 0.0
    for j in np.unique(lt):
        m = lt == j
        if m.sum() < 50:
            continue
        n_ts = R @ Nt[j]
        cosv = np.abs(Ns[ls[m]] @ n_ts)
        if mode == 'cos':
            val = float(np.mean(cosv))
        else:
            val = float((np.degrees(np.arccos(np.clip(cosv, -1, 1))) < thr).mean())
        total += val; wsum += 1.0
    cov = float(ok.sum() / max(len(X), 1))
    return (total / max(wsum, 1e-9), cov)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['binary', 'cos'], default='cos')
    args = ap.parse_args()
    data = pickle.load(open(CACHE, 'rb'))['scannet']
    rows = []
    for idx in (23, 0):
        e = data[idx]; scene, src, tgt = e['pair']
        A = C.load_assets(scene, src, tgt)
        dsrc = np.load(ROOT / 'output/freereg_da3/strict-full-scannet' / scene /
                       'zoe' / f'{src}.depth.gen.npy').astype(np.float32)
        dsrc[~np.isfinite(dsrc) | (dsrc <= 0)] = 0
        cp = ROOT / 'output/freereg_creasepnp/edgeviz' / f'src_edges_{scene}_{src}.npz'
        if cp.exists():
            zz = np.load(cp); Ls, Ns = zz['L'], zz['N']
        else:
            Ls, Ns, _ = C.source_plane_labels(dsrc, C.K_S)
        tp = ROOT / 'output/freereg_creasepnp/edgeviz' / f'tgt_labels_{scene}_{tgt}.npz'
        if tp.exists():
            zz = np.load(tp); Lt, Nt = zz['L'], zz['N']
        else:
            Lt, Nt, _ = C.source_plane_labels(A['Dt'], C.K_T)
            np.savez_compressed(tp, L=Lt, N=Nt)
        X = backproject(A['Dt'], C.K_T)
        step = 3
        sub = np.zeros_like(A['Dt'], bool); sub[::step, ::step] = True
        sub &= (A['Dt'] > 0.05) & (Lt >= 0)
        X = X[sub]; lab_t = Lt[sub]
        T_A = arm_A(e)
        cands = [('A', T_A)]
        for dr in (-6, -3, 3, 6):
            cands.append((f'rotY{dr:+d}', perturb(T_A, dr=dr, axis='y')))
        for dt in (-0.15, 0.15):
            cands.append((f'tX{dt:+.2f}', perturb(T_A, dt=dt)))
        for name, T in cands:
            Dvis = render_target_at_source(scene, tgt, T, A['rgb'].shape[0],
                                           A['rgb'].shape[1], C.K_S, C.K_T)
            sc, cov = score_planes(T, X, lab_t, C.K_S, Ls, Ns, Nt,
                                   A['rgb'].shape[0], A['rgb'].shape[1], Dvis,
                                   mode=args.mode)
            rre, rte = C.pose_err(e['gt'], T)
            row = dict(pair=idx, pose=name, rre=float(rre), rte=float(rte),
                       plane_score=sc, coverage=cov)
            rows.append(row)
            print(json.dumps(row), flush=True)
    json.dump(rows, open(OUT / f'p11_plane_score_{args.mode}_v2.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
