"""Precompute D1-D3 2D edge maps for P5 fixed 90 pairs (both datasets)."""
from __future__ import annotations
import json, sys, time, multiprocessing as mp
from pathlib import Path
import numpy as np
ROOT = Path('/home/data/return/paper_exam/FreeReg'); sys.path.insert(0, str(ROOT))
from experiments.freereg_dualpose.p5_common import get_pairs90, get_K, paths, OUT
from experiments.freereg_coarsepose.thresholdfree_features import local_features, plane_mixture, continuous_edge_field

def one(task):
    key, dpath, K = task
    D = np.load(dpath).astype(np.float32)
    ft = local_features(D, K.astype(np.float32), stride=2)
    mix = plane_mixture(ft)
    edge = continuous_edge_field(ft, mix)['edge_score'].astype(np.float32)
    return key, edge, int(mix['K']), [float(x) for x in mix['pi']]

if __name__ == '__main__':
    pairs = get_pairs90(); tasks = {}
    for p in pairs:
        ds = p['dataset']; pp = paths(ds, p); K = get_K(ds, p)
        tasks[f"{ds}|src|{p['image_file']}"] = (str(pp['source_da3']), K)
        tasks[f"{ds}|tgt|{p['cloud_file']}"] = (str(pp['target_depth']), K)
    jobs = [(k, v[0], v[1]) for k, v in tasks.items()]
    t0 = time.time(); print('tasks', len(jobs), flush=True)
    with mp.get_context('spawn').Pool(12) as pool:
        res = pool.map(one, jobs, chunksize=1)
    store = {}; meta = {}
    for key, edge, K, pi in res:
        store[key] = edge; meta[key] = dict(K=K, pi=pi, edge_mean=float(edge.mean()), edge_q90=float(np.quantile(edge,.9)))
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT / 'p5_edge_maps.npz', **store)
    json.dump(meta, open(OUT / 'p5_edge_maps_meta.json', 'w'))
    print('saved', len(store), 'wall', round(time.time()-t0,1), flush=True)
