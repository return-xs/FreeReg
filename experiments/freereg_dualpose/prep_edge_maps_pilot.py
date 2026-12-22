"""Precompute D1-D3 structural edge maps (2D grid) for fixed 20-pair pilot
(used only as image inputs for the RoMa edge-map feasibility test)."""
from __future__ import annotations
import hashlib, json, sys, time, multiprocessing as mp
from pathlib import Path
import numpy as np
ROOT = Path('/home/data/return/paper_exam/FreeReg'); sys.path.insert(0, str(ROOT))
from experiments.freereg_coarsepose.thresholdfree_features import local_features, plane_mixture, continuous_edge_field
MAN = ROOT / 'output/freereg_coarsepose/manifests/7scenes_test_matchable_overlap50.json'
BASE = ROOT / 'output/freereg_coarsepose/7scenes'
OUT = ROOT / 'output/freereg_dualpose/edge_maps_pilot.npz'
K = np.array([[585., 0, 320.], [0, 585., 240.], [0, 0, 1.]], np.float32)
NAMED = ['pair_c91d4984432b707a10e2ba56', 'pair_55d58e2b3d7148e951dbb0a9',
         'pair_698034788292ca6efe14467b', 'pair_be727188231b449cb025af91',
         'pair_cf3b829139d15150eaf92128', 'pair_0b88beee9b95a9b70944da30']

def sample_pairs(man):
    by = {}
    for p in man.values(): by.setdefault(p['scene'], []).append(p['pair_id'])
    extra = []
    for sc in sorted(by):
        cand = sorted([x for x in by[sc] if x not in NAMED], key=lambda x: hashlib.md5(x.encode()).hexdigest())
        extra.extend(cand[:2])
    return NAMED + extra

def one(task):
    key, path = task
    D = np.load(path).astype(np.float32)
    ft = local_features(D, K, stride=2)
    mix = plane_mixture(ft)
    edge = continuous_edge_field(ft, mix)['edge_score'].astype(np.float32)
    return key, edge, int(mix['K']), np.asarray(mix['pi'], np.float32)

if __name__ == '__main__':
    man = {p['pair_id']: p for p in json.load(open(MAN))['pairs']}
    pids = sample_pairs(man)
    files = {}
    for pid in pids:
        p = man[pid]
        files['src__' + p['image_file']] = str(BASE / 'da3' / p['image_file'].replace('.png', '.npy'))
        files['tgt__' + p['cloud_file']] = str(BASE / 'target_depth' / p['cloud_file'].replace('.npy', '.depth.npy'))
    tasks = list(files.items())
    t0 = time.time()
    with mp.Pool(12) as pool:
        res = pool.map(one, tasks, chunksize=1)
    store = {}
    meta = {}
    for key, edge, k, pi in res:
        store[key] = edge
        meta[key] = dict(K=k, pi=[float(x) for x in pi], edge_mean=float(edge.mean()), edge_q90=float(np.quantile(edge, .9)))
    np.savez_compressed(OUT, **store)
    json.dump(dict(pids=pids, meta=meta), open(str(OUT).replace('.npz', '_meta.json'), 'w'), indent=1)
    print('saved', OUT, len(store), 'wall', round(time.time()-t0, 1), flush=True)
