"""Export TF-Global v2 D4/D5 candidate pool with archived config for swap-view re-ranking."""
from __future__ import annotations
import argparse, json, sys, time, multiprocessing as mp, traceback, os
from pathlib import Path
import numpy as np
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1'); os.environ.setdefault('MKL_NUM_THREADS', '1')
ROOT = Path('/home/data/return/paper_exam/FreeReg'); sys.path.insert(0, str(ROOT))
from experiments.freereg_coarsepose import continuous_global as CG
from experiments.freereg_swapview.swapview_common import load_manifest, paths

K7 = None

def run_one(args):
    idx, row, seeds, stage2_top, n_cand_top, dataset = args
    pid = row['pair_id']
    try:
        base = paths(dataset, row)['base']
        sp = base / 'structural_cache/src' / row['image_file'].replace('.png', '.npz')
        tp = base / 'structural_cache/tgt_conf_adap_v2' / row['cloud_file'].replace('.npy', '.npz')
        z = np.load(sp); P, NP, wP = z['P'].astype(float), z['NP'].astype(float), z['wP'].astype(float)
        z = np.load(tp); Q, NQ, wQ = z['P'].astype(float), z['NP'].astype(float), z['wP'].astype(float)
        t0 = time.time()
        bestT, best_sc, uniq = CG.solve_continuous(P, NP, wP, Q, NQ, wQ,
                                                   seeds=seeds, stage2_top=stage2_top,
                                                   n_cand_top=n_cand_top)
        return dict(pair_id=pid, scene=row['scene'], error=None,
                    time_s=time.time() - t0,
                    best_T=np.asarray(bestT, float).tolist(), best_score=float(best_sc),
                    candidates=[dict(rank=i, score=float(sc), T=np.asarray(T, float).tolist())
                                for i, (sc, T) in enumerate(uniq)],
                    n_scored=len(uniq))
    except Exception:
        return dict(pair_id=pid, scene=row.get('scene'), error=traceback.format_exc(), candidates=[])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', default='named', help='comma pair ids or "named"')
    ap.add_argument('--pairs-file', default=None, help='json with pairs list (e.g. independent_pairs.json)')
    ap.add_argument('--jobs', type=int, default=6)
    ap.add_argument('--out', required=True)
    ap.add_argument('--dataset', default='7scenes', choices=['7scenes','scannet'])
    ap.add_argument('--seeds', default='0,1')
    a = ap.parse_args()
    man = load_manifest(a.dataset)
    named = ['pair_c91d4984432b707a10e2ba56', 'pair_55d58e2b3d7148e951dbb0a9',
             'pair_698034788292ca6efe14467b', 'pair_be727188231b449cb025af91',
             'pair_cf3b829139d15150eaf92128', 'pair_0b88beee9b95a9b70944da30']
    if a.pairs_file:
        ids = [r['pair_id'] for r in json.load(open(ROOT / a.pairs_file))['pairs']]
    else:
        ids = named if a.pairs == 'named' else [x.strip() for x in a.pairs.split(',') if x.strip()]
    seeds = tuple(int(x) for x in a.seeds.split(',') if x.strip())
    stage2_top = 4; n_cand_top = 20
    tasks = [(i, man[pid], seeds, stage2_top, n_cand_top, a.dataset) for i, pid in enumerate(ids)]
    t0 = time.time(); rows = []
    with mp.get_context('spawn').Pool(min(a.jobs, len(tasks))) as pool:
        for rec in pool.imap_unordered(run_one, tasks):
            rows.append(rec)
            print(rec['pair_id'], 'err', rec.get('error') is not None, 'n', len(rec.get('candidates', [])),
                  't', round(rec.get('time_s', 0), 1), flush=True)
    rows.sort(key=lambda r: ids.index(r['pair_id']))
    outp = ROOT / a.out; outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(dataset=a.dataset, seeds=list(seeds), stage2_top=stage2_top,
                   n_cand_top=n_cand_top, wall_s=time.time() - t0, rows=rows), open(outp, 'w'), indent=1)
    print('saved', outp, 'wall', round(time.time() - t0, 1))


if __name__ == '__main__':
    main()
