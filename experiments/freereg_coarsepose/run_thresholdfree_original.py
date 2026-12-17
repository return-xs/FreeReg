"""Lightweight TF_GLOBAL evaluation on FreeReg original ScanNet pairs (overlap>=50%)."""
from __future__ import annotations
import os
os.environ.setdefault('OMP_NUM_THREADS','1'); os.environ.setdefault('OPENBLAS_NUM_THREADS','1'); os.environ.setdefault('MKL_NUM_THREADS','1')
import argparse, json, time, multiprocessing as mp
from pathlib import Path
import numpy as np
ROOT = Path('/home/data/return/paper_exam/FreeReg')
import sys; sys.path.insert(0, str(ROOT))
from experiments.freereg_arch.data_io import load_intrinsics_from_files
from experiments.freereg_edgepx import dense_points as DP
from experiments.freereg_coarsepose import continuous_global as CG


def run_one(args):
    row, idx, seeds, stage2_top = args
    t0 = time.time(); pid = row['pair_id']
    try:
        Ds = np.load(row['source_depth_da3']).astype(np.float32)
        Ds[~np.isfinite(Ds) | (Ds <= 0)] = 0
        Dt, vt = DP.load_dense_depth(Path(row['target_dense_depth']))
        Ks, Kt = load_intrinsics_from_files(
            (968, 1296, 3), Dt.shape,
            row['source_pix_calib'], row['target_pix_calib'])
        cache = ROOT / 'output/freereg_coarsepose/orig_cloud_cache' / row['scene']
        sp = cache / f"src_{row['src']}.npz"
        tp = cache / f"tgt_{row['tgt']}.npz"
        if sp.exists() and tp.exists():
            z = np.load(sp); P, NP, wP = z['P'], z['NP'], z['wP']
            z = np.load(tp); Q, NQ, wQ = z['P'], z['NP'], z['wP']
        else:
            P, NP, wP, _ = CG.build_structural_cloud(Ds, Ks, stride=4, maxpts=2500, seed=1)
            Q, NQ, wQ, _ = CG.build_structural_cloud(Dt, Kt, stride=4, maxpts=2500, seed=1)
        T, sc, cands = CG.solve_continuous(P, NP, wP, Q, NQ, wQ, seeds=seeds, stage2_top=stage2_top)
        return dict(pair_id=pid, scene=row['scene'], idx=int(idx),
                    T=np.asarray(T).tolist(), score=float(sc),
                    time_s=float(time.time() - t0), error=None)
    except Exception:
        import traceback
        return dict(pair_id=pid, scene=row.get('scene'), idx=int(idx), T=None,
                    error=traceback.format_exc(), time_s=float(time.time() - t0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', default='output/freereg_coarsepose/manifests/scannet_original_overlap50.json')
    ap.add_argument('--jobs', type=int, default=8)
    ap.add_argument('--indices', default=None)
    ap.add_argument('--out', default='output/freereg_coarsepose/thresholdfree/scannet_original_TF_GLOBAL.json')
    ap.add_argument('--seeds', default='0,1,2,3')
    ap.add_argument('--stage2_top', type=int, default=10)
    a = ap.parse_args()
    man = json.load(open(ROOT / a.manifest))
    pairs = man['pairs']
    idxs = [int(x) for x in a.indices.split(',')] if a.indices else list(range(len(pairs)))
    seeds = tuple(int(x) for x in a.seeds.split(','))
    jobs = [(pairs[i], i, seeds, a.stage2_top) for i in idxs]
    t0 = time.time(); out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    recs = {}
    with mp.get_context('spawn').Pool(a.jobs) as pool:
        for rec in pool.imap_unordered(run_one, jobs):
            recs[rec['pair_id']] = rec
            if len(recs) % 50 == 0 or rec.get('error'):
                print(len(recs), '/', len(jobs), rec['pair_id'], 'err', rec.get('error') is not None,
                      't', round(rec['time_s'], 1), flush=True)
            if len(recs) % 200 == 0:
                json.dump(dict(dataset='scannet_original', config='TF_GLOBAL', n_pairs=len(pairs),
                               n_jobs=len(idxs), complete=False, wall_s=time.time()-t0,
                               records=list(recs.values())), open(out, 'w'))
    sealed = dict(dataset='scannet_original', config='TF_GLOBAL',
                  n_pairs=len(pairs), n_jobs=len(idxs), complete=len(recs) == len(idxs),
                  wall_s=time.time() - t0,
                  records=[recs[p['pair_id']] for p in pairs if p['pair_id'] in recs])
    json.dump(sealed, open(out, 'w'))
    print('saved', out, 'wall', round(sealed['wall_s'], 1))


if __name__ == '__main__':
    main()
