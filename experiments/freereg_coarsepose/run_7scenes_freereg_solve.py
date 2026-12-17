"""Stage 2 (CPU): solve FreeReg raw and DA3+prune poses from stage-1 matches.

Uses the original FreeReg ransacor (se3, inlierd=0.2, iters=50000, scaling=True,
refinement=True), identical to idea-stage/pilots/strict_original_prune.py.
Raw uses the unpruned mutual-NN matches; DA3+prune uses tau=0.3 pruned matches.
"""
from __future__ import annotations
import os
os.environ.setdefault('OMP_NUM_THREADS','1'); os.environ.setdefault('OPENBLAS_NUM_THREADS','1'); os.environ.setdefault('MKL_NUM_THREADS','1')
import argparse, json, pickle, sys, time, traceback, multiprocessing as mp
from pathlib import Path
import numpy as np, torch
ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))

BASE = ROOT / 'output/freereg_coarsepose/7scenes'

def _load(path):
    it = torch.load(path, map_location='cpu')
    return it

def solve_one(args):
    p, idx, pps = args
    t0 = time.time()
    out = dict(pair_id=p['pair_id'], idx=int(idx), time_s=0.0,
               T_raw=None, T_da3=None, raw_error=None, da3_error=None,
               raw_status='missing', da3_status='missing')
    if pps is None:
        out['raw_error'] = out['da3_error'] = 'missing pps'
        return out
    out['n_pps_raw'] = int(len(pps['pps_raw'])); out['n_kept'] = int(len(pps['kept']))
    try:
        from tools.pose import ransacor
        from utils.utils import random_se3
        proc = ransacor(0.2, iters=50000)
        s_raw = _load(BASE / 'feat_raw' / p['image_file'].replace('.png', '.feat.pth'))
        s_da3 = _load(BASE / 'feat_da3' / p['image_file'].replace('.png', '.feat.pth'))
        titem = _load(BASE / 'feat_target' / p['cloud_file'].replace('.npy', '.feat.pth'))
        sk_raw, sk_da3, tk = s_raw['rgb_kpts_xyz'], s_da3['rgb_kpts_xyz'], titem['dpt_kpts_xyz']
    except Exception:
        err = traceback.format_exc()
        out['raw_error'] = out['da3_error'] = err
        out['raw_status'] = out['da3_status'] = 'feature_load_error'
        out['time_s'] = float(time.time() - t0)
        return out
    # raw: unpruned mutual NN, original ransacor
    try:
        pr = pps['pps_raw']
        np.random.seed(2929 + idx)
        if len(pr) < 5:
            T_raw = random_se3()
        else:
            _, T_raw = proc.run(sk_raw, tk, pr, True)
        out['T_raw'] = np.asarray(T_raw, float).tolist()
        out['raw_status'] = 'ok'
    except Exception:
        out['raw_error'] = traceback.format_exc(); out['raw_status'] = 'solve_error'
    # da3 + prune, original ransacor
    try:
        pk = pps['kept']
        np.random.seed(2929 + idx)
        if len(pk) < 5:
            T_da3 = random_se3()
        else:
            _, T_da3 = proc.run(sk_da3, tk, pk, True)
        out['T_da3'] = np.asarray(T_da3, float).tolist()
        out['da3_status'] = 'ok'
    except Exception:
        out['da3_error'] = traceback.format_exc(); out['da3_status'] = 'solve_error'
    out['time_s'] = float(time.time() - t0)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', default='output/freereg_coarsepose/manifests/7scenes_test_matchable_overlap50.json')
    ap.add_argument('--pps', default='output/freereg_coarsepose/7scenes/freereg_match_pps.pkl')
    ap.add_argument('--out', default='output/freereg_coarsepose/7scenes/FREEREG_RAW_DA3PRUNE_poses.json')
    ap.add_argument('--jobs', type=int, default=16)
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    man = json.load(open(ROOT / a.manifest)); pairs = man['pairs']
    pps = pickle.load(open(ROOT / a.pps, 'rb'))
    idxs = list(range(len(pairs)))
    if a.start: idxs = idxs[a.start:]
    if a.limit: idxs = idxs[:a.limit]
    jobs = [(pairs[i], i, pps.get(pairs[i]['pair_id'])) for i in idxs]
    out = ROOT / a.out; out.parent.mkdir(parents=True, exist_ok=True)
    recs = {}; t0 = time.time()
    with mp.get_context('spawn').Pool(a.jobs) as pool:
        for r in pool.imap_unordered(solve_one, jobs):
            recs[r['pair_id']] = r
            if len(recs) % 20 == 0 or r.get('raw_error') or r.get('da3_error'):
                print(len(recs), '/', len(jobs), r['pair_id'], 'raw', r.get('raw_status'),
                      'da3', r.get('da3_status'), 't', round(r['time_s'], 2), flush=True)
            if len(recs) % 200 == 0:
                json.dump(dict(dataset='7scenes_test_overlap50', complete=False,
                               wall_s=time.time()-t0,
                               records=[recs[p['pair_id']] for p in pairs if p['pair_id'] in recs]),
                          open(out, 'w'))
    sealed = dict(dataset='7scenes_test_overlap50', n_pairs=len(pairs), n_jobs=len(jobs),
                  complete=len(recs) == len(jobs), wall_s=time.time()-t0,
                  records=[recs[p['pair_id']] for p in pairs if p['pair_id'] in recs])
    json.dump(sealed, open(out, 'w'))
    print('saved', out, 'wall', round(sealed['wall_s'], 1))

if __name__ == '__main__': main()
