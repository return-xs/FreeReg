"""TF_GLOBAL evaluation on 7Scenes curated test pairs (overlap>=0.5)."""
from __future__ import annotations
import os
os.environ.setdefault('OMP_NUM_THREADS','1'); os.environ.setdefault('OPENBLAS_NUM_THREADS','1'); os.environ.setdefault('MKL_NUM_THREADS','1')
import argparse, json, time, multiprocessing as mp, traceback
from pathlib import Path
import numpy as np
ROOT = Path('/home/data/return/paper_exam/FreeReg')
import sys; sys.path.insert(0, str(ROOT))
from experiments.freereg_coarsepose import continuous_global as CG
from experiments.freereg_coarsepose import mixture_global as MG
from experiments.freereg_coarsepose import anchor_global as AG

BASE = ROOT / 'output/freereg_coarsepose/scannet_2d3d'

def _paths(row, target_dir='structural_cache/tgt_conf_adap_v2'):
    s = BASE / 'structural_cache/src' / row['image_file'].replace('.png', '.npz')
    t = BASE / target_dir / row['cloud_file'].replace('.npy', '.npz')
    return s, t

def run_one(args):
    row, idx, seeds, stage2_top, target_dir, solve_extra, solver = args
    t0 = time.time(); pid = row['pair_id']
    try:
        sp, tp = _paths(row, target_dir)
        z = np.load(sp); P, NP, wP = z['P'], z['NP'], z['wP']
        trP = z['tr'] if 'tr' in z.files else None
        z = np.load(tp); Q, NQ, wQ = z['P'], z['NP'], z['wP']
        trQ = z['tr'] if 'tr' in z.files else None
        kw = dict(solve_extra); kw.pop('seeds', None); kw.pop('stage2_top', None)
        if solver == 'anchor_select':
            kw2 = dict(kw); kw2.pop('seeds', None); kw2.pop('stage2_top', None)
            T, sc, cands = AG.solve_anchor_select(P, NP, wP, Q, NQ, wQ,
                                                  trP=trP, trQ=trQ,
                                                  seeds=seeds, stage2_top=stage2_top, **kw2)
        elif solver == 'anchor':
            T, sc, cands = AG.solve_anchor(P, NP, wP, Q, NQ, wQ,
                                           trP=trP, trQ=trQ,
                                           seeds=seeds, stage2_top=stage2_top, **kw)
        elif solver in ('mix', 'accept'):
            kw2 = dict(kw)
            kw2.setdefault('scoring', 'old' if solver == 'accept' else 'mix')
            T, sc, cands = MG.solve_mixture(P, NP, wP, Q, NQ, wQ,
                                            trP=trP, trQ=trQ,
                                            seeds=seeds, stage2_top=stage2_top, **kw2)
        else:
            T, sc, cands = CG.solve_continuous(P, NP, wP, Q, NQ, wQ,
                                               seeds=seeds, stage2_top=stage2_top, **kw)
        return dict(pair_id=pid, scene=row['scene'], idx=int(idx),
                    T=np.asarray(T).tolist(), score=float(sc),
                    time_s=float(time.time() - t0), error=None)
    except Exception:
        return dict(pair_id=pid, scene=row.get('scene'), idx=int(idx), T=None,
                    error=traceback.format_exc(), time_s=float(time.time() - t0))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', default='output/freereg_coarsepose/manifests/scannet_test_matchable_overlap50.json')
    ap.add_argument('--jobs', type=int, default=8)
    ap.add_argument('--indices', default=None)
    ap.add_argument('--out', default=None)
    ap.add_argument('--seeds', default=None)
    ap.add_argument('--stage2_top', type=int, default=None)
    ap.add_argument('--target-dir', default='structural_cache/tgt_conf_adap_v2')
    ap.add_argument('--solve-json', default='{}')
    ap.add_argument('--solver', choices=['base', 'mix', 'accept', 'anchor', 'anchor_select'], default='base')
    a = ap.parse_args()
    man = json.load(open(ROOT / a.manifest))
    pairs = man['pairs']
    idxs = [int(x) for x in a.indices.split(',')] if a.indices else list(range(len(pairs)))
    solve_extra = json.loads(a.solve_json)
    if a.seeds is not None:
        seeds = tuple(int(x) for x in a.seeds.split(','))
    elif 'seeds' in solve_extra:
        seeds = tuple(int(x) for x in solve_extra['seeds'])
    else:
        seeds = (0, 1)
    if a.stage2_top is not None:
        stage2_top = int(a.stage2_top)
    elif 'stage2_top' in solve_extra:
        stage2_top = int(solve_extra['stage2_top'])
    else:
        stage2_top = 4
    solve_extra = {k: v for k, v in solve_extra.items() if k not in ('seeds', 'stage2_top')}
    effective_cfg = dict(solve_extra, seeds=list(seeds), stage2_top=stage2_top)
    jobs = [(pairs[i], i, seeds, stage2_top, a.target_dir, solve_extra, a.solver) for i in idxs]
    if a.out is None:
        default_dir = 'output/freereg_coarsepose/7scenes' if 'scannet' == '7scenes' else 'output/freereg_coarsepose/scannet_2d3d'
        default_name = ('TF_GLOBAL_ANCHOR.json' if a.solver == 'anchor' else ('TF_GLOBAL_ANCHOR_SELECT.json' if a.solver == 'anchor_select' else ('TF_GLOBAL_MIX.json' if a.solver == 'mix' else ('TF_GLOBAL_MIX_ACCEPT.json' if a.solver == 'accept' else 'TF_GLOBAL.json'))))
        out = ROOT / default_dir / default_name
    else:
        out = ROOT / a.out
    t0 = time.time(); out.parent.mkdir(parents=True, exist_ok=True)
    recs = {}
    with mp.get_context('spawn').Pool(a.jobs) as pool:
        for rec in pool.imap_unordered(run_one, jobs):
            recs[rec['pair_id']] = rec
            if len(recs) % 50 == 0 or rec.get('error'):
                print(len(recs), '/', len(jobs), rec['pair_id'], 'err', rec.get('error') is not None,
                      't', round(rec['time_s'], 1), flush=True)
            if len(recs) % 200 == 0:
                json.dump(dict(dataset='scannet_test_overlap50', config=('TF_ANCHOR' if a.solver=='anchor' else ('TF_ANCHOR_SELECT' if a.solver=='anchor_select' else ('TF_MIX' if a.solver=='mix' else ('TF_MIX_ACCEPT' if a.solver=='accept' else 'TF_GLOBAL')))),
                               solver=a.solver, target_dir=a.target_dir, solve_config=effective_cfg,
                               n_pairs=len(pairs), n_jobs=len(idxs), complete=False,
                               wall_s=time.time()-t0, records=list(recs.values())), open(out, 'w'))
    sealed = dict(dataset='scannet_test_overlap50',
                  config=('TF_ANCHOR' if a.solver == 'anchor' else ('TF_ANCHOR_SELECT' if a.solver == 'anchor_select' else ('TF_MIX' if a.solver == 'mix' else ('TF_MIX_ACCEPT' if a.solver == 'accept' else 'TF_GLOBAL')))),
                  solve_config=effective_cfg, target_dir=a.target_dir, solver=a.solver,
                  n_pairs=len(pairs), n_jobs=len(idxs),
                  complete=len(recs) == len(idxs), wall_s=time.time() - t0,
                  seeds=list(seeds), stage2_top=int(stage2_top),
                  records=[recs[p['pair_id']] for p in pairs if p['pair_id'] in recs])
    json.dump(sealed, open(out, 'w'))
    print('saved', out, 'wall', round(sealed['wall_s'], 1))

if __name__ == '__main__': main()
