"""Precompute TF_GLOBAL structural clouds for unique frames of original FreeReg manifest."""
from __future__ import annotations
import os
os.environ.setdefault('OMP_NUM_THREADS','1'); os.environ.setdefault('OPENBLAS_NUM_THREADS','1'); os.environ.setdefault('MKL_NUM_THREADS','1')
import json, time, multiprocessing as mp
from pathlib import Path
import numpy as np
ROOT = Path('/home/data/return/paper_exam/FreeReg')
import sys; sys.path.insert(0, str(ROOT))
from experiments.freereg_arch.data_io import load_intrinsics_from_files
from experiments.freereg_edgepx import dense_points as DP
from experiments.freereg_coarsepose import continuous_global as CG
CACHE = ROOT / 'output/freereg_coarsepose/orig_cloud_cache'


def work(task):
    kind, scene, frame, depth_path, is_dense, calib = task
    out = CACHE / scene / f'{kind}_{frame}.npz'
    if out.exists():
        return str(out), 0.0, True
    t0 = time.time()
    if is_dense:
        D, vt = DP.load_dense_depth(Path(depth_path))
        H, W = D.shape
    else:
        D = np.load(depth_path).astype(np.float32)
        D[~np.isfinite(D) | (D <= 0)] = 0
        H, W = D.shape
    Ks, Kt = load_intrinsics_from_files((968, 1296, 3), (480, 640, 3),
        calib, str(ROOT / 'data/scannet' / scene / 'query' / 'dpt_intrinsic.txt'))
    K = Kt if is_dense else Ks
    P, NP, wP, tr = CG.build_structural_cloud(D, K, stride=4, maxpts=2500, seed=1)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, P=P, NP=NP, wP=wP)
    return str(out), time.time() - t0, False


def main():
    man = json.load(open(ROOT / 'output/freereg_coarsepose/manifests/scannet_original_overlap50.json'))
    tasks = {}
    for row in man['pairs']:
        sc = row['scene']
        tasks[(sc, 'src', row['src'])] = (sc, row['src'], row['source_depth_da3'], False, row['source_pix_calib'])
        tasks[(sc, 'tgt', row['tgt'])] = (sc, row['tgt'], row['target_dense_depth'], True, row['source_pix_calib'])
    jobs = [(kind, sc, fr, dp, dense, calib) for (sc, kind, fr), (sc2, fr2, dp, dense, calib) in tasks.items()]
    print('unique frames', len(jobs), flush=True)
    n = 0
    with mp.get_context('spawn').Pool(16) as pool:
        for path, dt, cached in pool.imap_unordered(work, jobs):
            n += 1
            if n % 10 == 0:
                print(n, '/', len(jobs), round(dt, 2), cached, flush=True)
    print('done', len(jobs))

if __name__ == '__main__': main()
