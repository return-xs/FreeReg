"""Cache D1-D3 structural clouds for 7Scenes curated test pairs (source DA3, target rendered cloud depth)."""
from __future__ import annotations
import json, sys, time, multiprocessing as mp
from pathlib import Path
import numpy as np
ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_coarsepose.continuous_global import build_structural_cloud

MAN = ROOT / 'output/freereg_coarsepose/manifests/7scenes_test_matchable_overlap50.json'
BASE = ROOT / 'output/freereg_coarsepose/7scenes'
K = np.array([[585.0, 0, 320.0], [0, 585.0, 240.0], [0, 0, 1.0]])

def _one(task):
    side, rel, depth_path, out_path = task
    if out_path.is_file():
        return side, rel, 'skip'
    D = np.load(depth_path).astype(np.float32)
    P, NP, wP, tr = build_structural_cloud(D, K, stride=4, maxpts=2500, seed=1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, P=P.astype(np.float32), NP=NP.astype(np.float32),
             wP=wP.astype(np.float32), tr=tr.astype(np.float32))
    return side, rel, len(P)

def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('--jobs', type=int, default=16); a = ap.parse_args()
    man = json.load(open(MAN))
    src = {}
    for p in man['pairs']:
        rel = p['image_file'].replace('.png', '.npy')
        src[rel] = (BASE / 'da3' / rel, BASE / 'structural_cache/src' / rel.replace('.npy', '.npz'))
    tgt = {}
    for p in man['pairs']:
        rel = p['cloud_file'].replace('.npy', '')
        tgt[rel] = (BASE / 'target_depth' / (rel + '.depth.npy'),
                    BASE / 'structural_cache/tgt' / (rel + '.npz'))
    tasks = []
    for rel, (dp, op) in sorted(src.items()):
        tasks.append(('src', rel, dp, op))
    for rel, (dp, op) in sorted(tgt.items()):
        tasks.append(('tgt', rel, dp, op))
    t0 = time.perf_counter(); done = 0
    with mp.get_context('spawn').Pool(a.jobs) as pool:
        for side, rel, n in pool.imap_unordered(_one, tasks):
            done += 1
            if done % 50 == 0 or done == len(tasks):
                print(done, len(tasks), side, rel, n, f'{time.perf_counter()-t0:.1f}s', flush=True)
    print('DONE', len(tasks), f'{time.perf_counter()-t0:.1f}s')

if __name__ == '__main__': main()
