"""Threshold-free global continuous registration runner (D1-D5, no GT at inference)."""
from __future__ import annotations
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import argparse, json, time, multiprocessing as mp
from pathlib import Path
import numpy as np
ROOT = Path('/home/data/return/paper_exam/FreeReg')
import sys; sys.path.insert(0, str(ROOT))
from experiments.freereg_arch import data_io
from experiments.freereg_edgepx import dense_points as DP
from experiments.freereg_coarsepose import continuous_global as CG


def run_one(args):
    row, idx, free_w = args
    t0 = time.time(); pid = row['pair_id']
    try:
        assets = data_io.load_pair_assets(row, view_ns='coarse')
        scene = row['scene']; tgt = row['tgt']
        Ds = np.asarray(assets['Ds'], np.float32)
        Dt, vt = DP.load_dense_depth(ROOT / 'data/scannet' / scene / 'query' / f'{tgt}.dense.depth.png')
        P, NP, wP, _ = CG.build_structural_cloud(Ds, assets['Ks'], stride=4, maxpts=2500, seed=1)
        Q, NQ, wQ, _ = CG.build_structural_cloud(Dt, assets['Kt'], stride=4, maxpts=2500, seed=1)
        T, sc, cands = CG.solve_continuous(P, NP, wP, Q, NQ, wQ, seeds=(0, 1, 2, 3),
                                           Dt=Dt, Kt=assets['Kt'], Ds=Ds, Ks=assets['Ks'],
                                           free_w=free_w)
        return dict(pair_id=pid, scene=scene, idx=int(idx), T=np.asarray(T).tolist(),
                    score=float(sc), n_src=len(P), n_tgt=len(Q),
                    cands=[dict(score=float(s), T=np.asarray(t).tolist()) for s, t in cands],
                    time_s=float(time.time() - t0), error=None)
    except Exception:
        import traceback
        return dict(pair_id=pid, scene=row.get('scene'), idx=int(idx), T=None,
                    error=traceback.format_exc(), time_s=float(time.time() - t0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', default='dev24')
    ap.add_argument('--jobs', type=int, default=8)
    ap.add_argument('--indices', default=None)
    ap.add_argument('--out', default=None)
    ap.add_argument('--free_w', type=float, default=0.0)
    ap.add_argument('--tag', default='TF_GLOBAL')
    a = ap.parse_args()
    manifest = json.load(open(ROOT / f'output/freereg_arch/manifests/scannet_{a.split}.json'))
    pairs = manifest['pairs']
    idxs = [int(x) for x in a.indices.split(',')] if a.indices else list(range(len(pairs)))
    jobs = [(pairs[i], i, a.free_w) for i in idxs]
    t0 = time.time()
    out = ROOT / f'output/freereg_coarsepose/thresholdfree/{a.split}_{a.tag}.json'
    if a.out:
        out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context('spawn'); recs = {}
    with ctx.Pool(a.jobs, maxtasksperchild=1) as pool:
        for rec in pool.imap_unordered(run_one, jobs):
            recs[rec['pair_id']] = rec
            print(rec['pair_id'], 'err', rec.get('error') is not None,
                  'sc', round(rec.get('score', 0) or 0, 3),
                  't', round(rec['time_s'], 1), flush=True)
    sealed = dict(dataset='scannet', split=a.split, config='TF_GLOBAL',
                  n_pairs=len(pairs), n_jobs=len(idxs),
                  complete=len(recs) == len(idxs), wall_s=time.time() - t0,
                  records=[recs[p['pair_id']] for p in pairs if p['pair_id'] in recs])
    json.dump(sealed, open(out, 'w'))
    print('saved', out)


if __name__ == '__main__':
    main()
