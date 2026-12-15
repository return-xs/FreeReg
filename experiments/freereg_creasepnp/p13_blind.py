"""P13 blind evaluation harness: fixed P12 edge/render, arms A/B/C/D/E.

- Pairs: all 24 ScanNet holdout pairs except dev 0 and 23.
- Caches source/target plane labels in parallel (no GT used).
- Candidates: A + 12 six-DoF perturbations + 2 PnP alternatives.
- Arms: A always A; B normal+plane; C B+original F1; D B+fixed edge;
        E reliability-gated fixed edge.
- Success: RRE < 5 deg AND RTE < 0.20 m.  GT read only after selection.
"""
import argparse
import json
import os
import pickle
import sys
import time
import multiprocessing as mp
from pathlib import Path

# Single-threaded BLAS per worker: the 2024-12 run deadlocked in OpenBLAS
# futex waits after fork with 4 BLAS threads per worker.  Must be set before
# numpy is imported.
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import numpy as np
import cv2

ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_creasepnp import common as C  # noqa: E402
from experiments.freereg_creasepnp.p4_generative_view import arm_A  # noqa: E402
from experiments.freereg_creasepnp.p13_multichannel_v2 import (  # noqa: E402
    boundary_split, score_candidate, perturb6)

CACHE = ROOT / 'output/matchanything/strict_holdout_cache_roma.pkl'
EDGE = ROOT / 'output/freereg_creasepnp/edgeviz'
OUT = ROOT / 'output/freereg_creasepnp'


def prepare_one(idx):
    os.environ.setdefault('OMP_NUM_THREADS', '4')
    data = pickle.load(open(CACHE, 'rb'))['scannet']
    e = data[idx]; scene, src, tgt = e['pair']
    A = C.load_assets(scene, src, tgt)
    dsrc = np.load(ROOT / 'output/freereg_da3/strict-full-scannet' / scene /
                   'zoe' / f'{src}.depth.gen.npy').astype(np.float32)
    dsrc[~np.isfinite(dsrc) | (dsrc <= 0)] = 0
    sp = EDGE / f'src_edges_{scene}_{src}.npz'
    if not sp.exists():
        Ls, Ns, _ = C.source_plane_labels(dsrc, C.K_S)
        np.savez_compressed(sp, L=Ls, N=Ns)
    tp = EDGE / f'tgt_labels_{scene}_{tgt}.npz'
    if not tp.exists():
        Lt, Nt, _ = C.source_plane_labels(A['Dt'], C.K_T)
        np.savez_compressed(tp, L=Lt, N=Nt)
    return idx


def eval_one(idx):
    data = pickle.load(open(CACHE, 'rb'))['scannet']
    e = data[idx]; scene, src, tgt = e['pair']
    A = C.load_assets(scene, src, tgt)
    dsrc = np.load(ROOT / 'output/freereg_da3/strict-full-scannet' / scene /
                   'zoe' / f'{src}.depth.gen.npy').astype(np.float32)
    dsrc[~np.isfinite(dsrc) | (dsrc <= 0)] = 0
    Ls = np.load(EDGE / f'src_edges_{scene}_{src}.npz')['L']
    Ns = np.load(EDGE / f'src_edges_{scene}_{src}.npz')['N']
    Lt = np.load(EDGE / f'tgt_labels_{scene}_{tgt}.npz')['L']
    Nt = np.load(EDGE / f'tgt_labels_{scene}_{tgt}.npz')['N']
    Ns_px, _ = C.perspective_normals(dsrc, C.K_S, smooth=5)
    Es_c, Es_o = boundary_split(Ls, dsrc, Ns, 20.0, 0.05, True)
    Es = (Es_c | Es_o).astype(np.uint8)
    T_A = arm_A(e)
    if T_A is None:
        return None
    cands = [('A', T_A)]
    for ax, i in (('x', 0), ('y', 1), ('z', 2)):
        for dr in (-3, 3):
            v = np.zeros(3); v[i] = np.radians(dr)
            cands.append((f'rot{ax}{dr:+d}', perturb6(T_A, v, np.zeros(3))))
    for ax, i in (('x', 0), ('y', 1), ('z', 2)):
        for dt in (-0.1, 0.1):
            v = np.zeros(3); v[i] = dt
            cands.append((f't{ax}{dt:+.1f}', perturb6(T_A, np.zeros(3), v)))
    # two coarse alternatives: PnP with tight/loose reprojection on the cache.
    # Proposal table matches p2_arms: source pixels [su, u0(conf>=0.1)] paired
    # with target 3D [tx, Xma(conf>=0.1)].  pnp_unified returns T_ts.
    conf = np.asarray(e['conf'], float)
    m = conf >= 0.1
    uv = np.vstack([np.asarray(e['su'], float),
                    np.asarray(e['u0'], float)[m]])
    X = np.vstack([np.asarray(e['tx'], float),
                   np.asarray(e['Xma'], float)[m]])
    for tag, th in (('alt5', 5.0), ('alt20', 20.0)):
        try:
            T_alt_ts = C.pnp_unified(uv, X, C.K_S, thresh=th, iters=3000, seed=0)
        except cv2.error:
            T_alt_ts = None
        if T_alt_ts is not None:
            cands.append((tag, np.linalg.inv(T_alt_ts)))
    rows = []
    t0 = time.time()
    for name, T in cands:
        sc = score_candidate(T, dsrc, Ls, Ns, Ns_px, Es, Es_c, Es_o,
                             A['Dt'], Lt, Nt, A['rgb'].shape[0], A['rgb'].shape[1])
        if sc is None:
            continue
        rre, rte = C.pose_err(e['gt'], T)
        sc.update(pair=idx, scene=scene, pose=name, rre=float(rre), rte=float(rte))
        rows.append(sc)
    dt = time.time() - t0
    for r in rows:
        r['pair_time'] = dt
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--out', default='p13_blind')
    args = ap.parse_args()
    data = pickle.load(open(CACHE, 'rb'))['scannet']
    inds = [i for i in range(len(data)) if i not in (0, 23)]
    t0 = time.time()
    ctx = mp.get_context('spawn')
    with ctx.Pool(args.workers) as p:
        for k, i in enumerate(p.imap_unordered(prepare_one, inds)):
            print('prepared', i, f'{k+1}/{len(inds)}', flush=True)
    print('prepare time', time.time() - t0, flush=True)
    rows = []
    with ctx.Pool(args.workers) as p:
        for k, r in enumerate(p.imap_unordered(eval_one, inds)):
            if r:
                rows += r
            print('evaluated', f'{k+1}/{len(inds)}', flush=True)
    json.dump(rows, open(OUT / f'{args.out}.json', 'w'), indent=1)
    print('saved', OUT / f'{args.out}.json')


if __name__ == '__main__':
    main()
