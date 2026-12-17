"""Build FreeReg original ScanNet eval manifest filtered by source overlap.txt >=0.5."""
from __future__ import annotations
import glob, json, os
from pathlib import Path
import numpy as np
ROOT = Path('/home/data/return/paper_exam/FreeReg')
OUT = ROOT / 'output/freereg_coarsepose/manifests/scannet_original_overlap50.json'

def main():
    scenes = sorted(os.path.basename(d) for d in glob.glob(str(ROOT / 'data/scannet/scene*')))
    rows = []
    for sc in scenes:
        base = ROOT / 'data/scannet' / sc / 'query'
        arr = np.loadtxt(base / 'overlap.txt')
        if arr.ndim == 1: arr = arr[None, :]
        for z in arr:
            i = int(round(float(z[0]))); j = int(round(float(z[1]))); ov = float(z[2])
            if ov < 0.5: continue
            si, sj = str(i), str(j)
            rows.append(dict(
                pair_id=f'{sc}:{si}->{sj}', scene=sc, src=si, tgt=sj, overlap=ov,
                source_rgb=str(base / f'{si}.color.png'),
                source_depth_da3=str(ROOT / 'output/freereg_da3/strict-full-scannet' / sc / 'zoe' / f'{si}.depth.gen.npy'),
                target_raw_depth=str(base / f'{sj}.depth.png'),
                target_dense_depth=str(base / f'{sj}.dense.depth.png'),
                source_pix_calib=str(base / 'rgb_intrinsic.txt'),
                target_pix_calib=str(base / 'dpt_intrinsic.txt'),
                source_gtd=str(base / f'{si}.color.gtd.png'),
                target_gtd=str(base / f'{sj}.depth.gtd.png'),
                source_pose=str(base / f'{si}_pose.txt'),
                target_pose=str(base / f'{sj}_pose.txt'),
            ))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(name='scannet_original_overlap50', dataset='scannet',
                   overlap_source='data/scannet/<scene>/query/overlap.txt',
                   overlap_min=0.5, n_pairs=len(rows), pairs=rows),
              open(OUT, 'w'), indent=1)
    print('saved', OUT, 'n', len(rows))

if __name__ == '__main__': main()
