"""Render each 7Scenes target cloud to a 640x480 camera depth map.

Point cloud is already in target camera frame.  z-buffer splat radius 2px then
nearest-valid fill for holes (standard rasterization; no GT involved).
Saves float32 npy (metres) and uint16 png (mm) for FreeReg target dpt_fn.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np, cv2
from scipy import ndimage as ndi

ROOT = Path('/home/data/return/paper_exam/FreeReg')
MAN = ROOT / 'output/freereg_coarsepose/manifests/7scenes_test_matchable_overlap50.json'
OUT = ROOT / 'output/freereg_coarsepose/7scenes/target_depth'
K = np.array([[585.0, 0, 320.0], [0, 585.0, 240.0], [0, 0, 1.0]])
H, W = 480, 640

def render_cloud(C, radius=2):
    C = np.asarray(C, np.float64)
    ok = np.isfinite(C).all(1) & (C[:, 2] > 0.01) & (C[:, 2] < 15.0)
    C = C[ok]
    z = C[:, 2]
    u = np.round(K[0, 0] * C[:, 0] / z + K[0, 2]).astype(np.int32)
    v = np.round(K[1, 1] * C[:, 1] / z + K[1, 2]).astype(np.int32)
    zbuf = np.full((H, W), np.inf, np.float64)
    offs = [(dy, dx) for dy in range(-radius, radius + 1) for dx in range(-radius, radius + 1)
            if dy * dy + dx * dx <= radius * radius]
    for dy, dx in offs:
        vv = v + dy; uu = u + dx
        m = (vv >= 0) & (vv < H) & (uu >= 0) & (uu < W)
        np.minimum.at(zbuf, (vv[m], uu[m]), z[m])
    valid = np.isfinite(zbuf)
    if not valid.any():
        raise ValueError('no cloud point in view')
    # nearest-valid fill
    inds = ndi.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    depth = zbuf[tuple(inds)].astype(np.float32)
    return depth, int(valid.sum()), int(ok.sum())

def main():
    man = json.load(open(MAN))
    clouds = {}
    for p in man['pairs']:
        clouds[p['cloud_file']] = p['target_cloud']
    OUT.mkdir(parents=True, exist_ok=True)
    for i, (rel, src) in enumerate(sorted(clouds.items())):
        npy = OUT / rel.replace('.npy', '.depth.npy')
        png = OUT / rel.replace('.npy', '.depth16.png')
        npy.parent.mkdir(parents=True, exist_ok=True)
        if npy.is_file() and png.is_file():
            continue
        C = np.load(src)
        depth, nvalid, nok = render_cloud(C)
        np.save(npy, depth)
        depth16 = np.clip(depth * 1000.0, 1, 65535).astype(np.uint16)
        cv2.imwrite(str(png), depth16)
        if i % 25 == 0:
            print(i, len(clouds), rel, depth.shape, float(depth.min()), float(depth.max()),
                  'splat_valid', nvalid, 'pts', nok, flush=True)
    print('done', len(clouds))

if __name__ == '__main__':
    main()
