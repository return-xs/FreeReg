"""Render ScanNet target clouds to 640x480 depth maps (z-buffer radius2 + nearest fill)."""
from __future__ import annotations
import json, argparse, time, multiprocessing as mp
from pathlib import Path
import numpy as np, cv2
from scipy import ndimage as ndi
ROOT = Path('/home/data/return/paper_exam/FreeReg')
MAN = ROOT / 'output/freereg_coarsepose/manifests/scannet_test_matchable_overlap50.json'
BASE = ROOT / 'output/freereg_coarsepose/scannet_2d3d'
H, W = 480, 640
OFFS = [(dy, dx) for dy in range(-2, 3) for dx in range(-2, 3) if dy*dy + dx*dx <= 4]

def render_cloud(C, K):
    C = np.asarray(C, np.float64)
    ok = np.isfinite(C).all(1) & (C[:, 2] > 0.01) & (C[:, 2] < 15.0)
    C = C[ok]; z = C[:, 2]
    u = np.round(K[0, 0] * C[:, 0] / z + K[0, 2]).astype(np.int32)
    v = np.round(K[1, 1] * C[:, 1] / z + K[1, 2]).astype(np.int32)
    zbuf = np.full((H, W), np.inf, np.float64)
    for dy, dx in OFFS:
        vv = v + dy; uu = u + dx
        m = (vv >= 0) & (vv < H) & (uu >= 0) & (uu < W)
        np.minimum.at(zbuf, (vv[m], uu[m]), z[m])
    valid = np.isfinite(zbuf)
    if not valid.any(): raise ValueError('no cloud point in view')
    inds = ndi.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    return zbuf[tuple(inds)].astype(np.float32)

def one(task):
    rel, cloud_path, K_path, npy_out, png_out = task
    if npy_out.is_file() and png_out.is_file(): return rel, 'skip'
    K = np.loadtxt(K_path).reshape(3, 3)
    D = render_cloud(np.load(cloud_path), K)
    npy_out.parent.mkdir(parents=True, exist_ok=True)
    np.save(npy_out, D)
    cv2.imwrite(str(png_out), np.clip(D * 1000.0, 1, 65535).astype(np.uint16))
    return rel, 'ok'

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--jobs', type=int, default=8); a = ap.parse_args()
    man = json.load(open(MAN)); clouds = {}
    for p in man['pairs']:
        clouds[p['cloud_file']] = (p['target_cloud'], p['intrinsics'])
    tasks = []
    for rel, (src, kp) in sorted(clouds.items()):
        npy = BASE / 'target_depth' / rel.replace('.npy', '.depth.npy')
        png = BASE / 'target_depth' / rel.replace('.npy', '.depth16.png')
        tasks.append((rel, src, kp, npy, png))
    t0 = time.time(); done = 0
    with mp.get_context('spawn').Pool(a.jobs) as pool:
        for rel, st in pool.imap_unordered(one, tasks):
            done += 1
            if done % 50 == 0 or done == len(tasks): print(done, len(tasks), rel, st, f'{time.time()-t0:.1f}s', flush=True)
    print('DONE', len(tasks), f'{time.time()-t0:.1f}s')
if __name__ == '__main__': main()
