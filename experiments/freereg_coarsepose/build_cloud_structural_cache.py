"""Cache direct target-cloud structural fields (no depth rasterization) for 7Scenes/ScanNet curated test."""
from __future__ import annotations
import argparse, json, sys, time, multiprocessing as mp
from pathlib import Path
import numpy as np
ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_coarsepose.cloud_structure import build_cloud_structural_cloud

def one(task):
    cloud_path, out, k = task
    if out.is_file(): return out.name, 'skip'
    P, NP, wP, tr = build_cloud_structural_cloud(np.load(cloud_path), k=k, maxpts=2500, seed=1)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, P=P.astype(np.float32), NP=NP.astype(np.float32),
             wP=wP.astype(np.float32), tr=tr.astype(np.float32))
    return out.name, len(P)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--base', required=True)
    ap.add_argument('--jobs', type=int, default=16)
    ap.add_argument('--k', type=int, default=20)
    ap.add_argument('--out_subdir', default='cloud_tgt')
    a = ap.parse_args()
    man = json.load(open(ROOT / a.manifest)); base = ROOT / a.base
    clouds = {}
    for p in man['pairs']:
        clouds[p['cloud_file']] = p['target_cloud']
    tasks = []
    for rel, src in sorted(clouds.items()):
        tasks.append((src, base / 'structural_cache' / a.out_subdir / rel.replace('.npy', '.npz'), a.k))
    t0 = time.time(); done = 0
    with mp.get_context('spawn').Pool(a.jobs) as pool:
        for rel, st in pool.imap_unordered(one, tasks):
            done += 1
            if done % 100 == 0 or done == len(tasks): print(done, len(tasks), rel, st, f'{time.time()-t0:.1f}s', flush=True)
    print('DONE', len(tasks), f'{time.time()-t0:.1f}s')
if __name__ == '__main__': main()
