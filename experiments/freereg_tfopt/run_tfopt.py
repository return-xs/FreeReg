"""Flexible TF_GLOBAL runner for optimization ablations."""
from __future__ import annotations
import os
os.environ.setdefault('OMP_NUM_THREADS','1'); os.environ.setdefault('OPENBLAS_NUM_THREADS','1'); os.environ.setdefault('MKL_NUM_THREADS','1')
import argparse, json, time, multiprocessing as mp, traceback
from pathlib import Path
import numpy as np
ROOT = Path('/home/data/return/paper_exam/FreeReg')
import sys; sys.path.insert(0, str(ROOT))
from experiments.freereg_coarsepose import continuous_global as CG
from experiments.freereg_tfopt import improved as IMP

def run_one(args):
    row, idx, cfg, base = args
    t0 = time.time(); pid = row['pair_id']
    try:
        sp = Path(base) / 'structural_cache/src' / row['image_file'].replace('.png', '.npz')
        z = np.load(sp); P, NP, wP = z['P'], z['NP'], z['wP']
        if cfg['target_mode'] == 'cloud_direct':
            C = np.load(row['target_cloud'])
            Q, NQ, wQ, trq = IMP.build_cloud_structural(C, maxpts=cfg['maxpts'], k=cfg['target_k'], seed=1)
        else:
            tp = Path(base) / 'structural_cache/tgt' / row['cloud_file'].replace('.npy', '.npz')
            z = np.load(tp); Q, NQ, wQ = z['P'], z['NP'], z['wP']
        kwargs = dict(seeds=tuple(cfg['seeds']), sigmas=tuple(cfg['sigmas']),
                      maxiter=int(cfg['maxiter']), popsize=int(cfg['popsize']),
                      n_eval=int(cfg['n_eval']), trans_bound=float(cfg['trans_bound']),
                      stage2_top=int(cfg['stage2_top']), n_cand_top=int(cfg['n_cand_top']),
                      search_scale=bool(cfg['search_scale']), scale_bound=float(cfg['scale_bound']),
                      combo_w=float(cfg['combo_w']))
        T, sc, cands = CG.solve_continuous(P, NP, wP, Q, NQ, wQ, **kwargs)
        # convert similarity output to rigid pose (R via polar/SVD, t) for eval
        A = np.asarray(T[:3, :3], float)
        U, S, Vt = np.linalg.svd(A)
        R = U @ Vt
        if np.linalg.det(R) < 0: R = U @ np.diag([1,1,-1]) @ Vt
        T_out = np.eye(4); T_out[:3, :3] = R; T_out[:3, 3] = T[:3, 3]
        return dict(pair_id=pid, scene=row['scene'], idx=int(idx),
                    T=np.asarray(T).tolist(), T_rigid=T_out.tolist(), score=float(sc),
                    time_s=float(time.time() - t0), error=None)
    except Exception:
        return dict(pair_id=pid, scene=row.get('scene'), idx=int(idx), T=None, T_rigid=None,
                    error=traceback.format_exc(), time_s=float(time.time() - t0))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', default='output/freereg_coarsepose/manifests/7scenes_val_subset300_overlap50.json')
    ap.add_argument('--base', default='output/freereg_coarsepose/tfopt_dev')
    ap.add_argument('--out', required=True)
    ap.add_argument('--jobs', type=int, default=32)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--seeds', default='0,1')
    ap.add_argument('--sigmas', default='0.20,0.12')
    ap.add_argument('--maxiter', type=int, default=35)
    ap.add_argument('--popsize', type=int, default=10)
    ap.add_argument('--n_eval', type=int, default=350)
    ap.add_argument('--trans_bound', type=float, default=2.0)
    ap.add_argument('--stage2_top', type=int, default=4)
    ap.add_argument('--n_cand_top', type=int, default=20)
    ap.add_argument('--search_scale', action='store_true')
    ap.add_argument('--scale_bound', type=float, default=0.25)
    ap.add_argument('--combo_w', type=float, default=0.05)
    ap.add_argument('--target_mode', choices=['rendered','cloud_direct'], default='rendered')
    ap.add_argument('--target_k', type=int, default=25)
    ap.add_argument('--maxpts', type=int, default=2500)
    a = ap.parse_args()
    cfg = dict(seeds=[int(x) for x in a.seeds.split(',')],
               sigmas=[float(x) for x in a.sigmas.split(',')],
               maxiter=a.maxiter, popsize=a.popsize, n_eval=a.n_eval,
               trans_bound=a.trans_bound, stage2_top=a.stage2_top, n_cand_top=a.n_cand_top,
               search_scale=a.search_scale, scale_bound=a.scale_bound, combo_w=a.combo_w,
               target_mode=a.target_mode, target_k=a.target_k, maxpts=a.maxpts)
    man = json.load(open(ROOT / a.manifest)); pairs = man['pairs']
    if a.limit: pairs = pairs[:a.limit]
    jobs = [(p, i, cfg, str(ROOT / a.base)) for i, p in enumerate(pairs)]
    out = ROOT / a.out; out.parent.mkdir(parents=True, exist_ok=True)
    recs = {}; t0 = time.time()
    with mp.get_context('spawn').Pool(a.jobs) as pool:
        for r in pool.imap_unordered(run_one, jobs):
            recs[r['pair_id']] = r
            if len(recs) % 50 == 0 or r.get('error'):
                print(len(recs), '/', len(jobs), r['pair_id'], 'err', r.get('error') is not None,
                      't', round(r['time_s'], 1), flush=True)
    sealed = dict(dataset=str(a.manifest), config=cfg, n_jobs=len(jobs),
                  complete=len(recs) == len(jobs), wall_s=time.time() - t0,
                  records=[recs[p['pair_id']] for p in pairs if p['pair_id'] in recs])
    json.dump(sealed, open(out, 'w'))
    print('saved', out, 'wall', round(sealed['wall_s'], 1), flush=True)

if __name__ == '__main__': main()
