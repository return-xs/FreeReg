"""Cache D1-D3 structural clouds for ScanNet 2d3d curated test pairs."""
from __future__ import annotations
import argparse, json, sys, time, multiprocessing as mp
from pathlib import Path
import numpy as np
ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_coarsepose.continuous_global import build_structural_cloud
MAN = ROOT / 'output/freereg_coarsepose/manifests/scannet_test_matchable_overlap50.json'
BASE = ROOT / 'output/freereg_coarsepose/scannet_2d3d'

def one(task):
    side, rel, depth_path, K_path, out_path = task
    if out_path.is_file(): return side, rel, 'skip'
    if not Path(depth_path).is_file(): return side, rel, 'missing'
    D = np.load(depth_path).astype(np.float32)
    K = np.loadtxt(K_path).reshape(3, 3)
    P, NP, wP, tr = build_structural_cloud(D, K, stride=4, maxpts=2500, seed=1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, P=P.astype(np.float32), NP=NP.astype(np.float32),
             wP=wP.astype(np.float32), tr=tr.astype(np.float32))
    return side, rel, len(P)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--jobs', type=int, default=8); a = ap.parse_args()
    man = json.load(open(MAN)); src = {}; tgt = {}
    for p in man['pairs']:
        rel_s = p['image_file'].replace('.png', '.npy')
        src[rel_s] = (BASE / 'da3' / rel_s, p['intrinsics'],
                      BASE / 'structural_cache/src' / rel_s.replace('.npy', '.npz'))
        rel_t = p['cloud_file']
        tgt[rel_t] = (BASE / 'target_depth' / rel_t.replace('.npy', '.depth.npy'), p['intrinsics'],
                      BASE / 'structural_cache/tgt' / rel_t.replace('.npy', '.npz'))
    tasks = [('src', r, dp, kp, op) for r, (dp, kp, op) in sorted(src.items())]
    tasks += [('tgt', r, dp, kp, op) for r, (dp, kp, op) in sorted(tgt.items())]
    t0 = time.time(); done = 0
    with mp.get_context('spawn').Pool(a.jobs) as pool:
        for side, rel, n in pool.imap_unordered(one, tasks):
            done += 1
            if done % 50 == 0 or done == len(tasks):
                print(done, len(tasks), side, rel, n, f'{time.time()-t0:.1f}s', flush=True)
    print('DONE', len(tasks), f'{time.time()-t0:.1f}s')
if __name__ == '__main__': main()
