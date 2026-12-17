"""ScanNet test manifest: curated matchable_20261021 pairs + overlap>=0.5.
Source metadata: datasets/scannet_gen/metadata/test.pkl (UniCorrn build_scannet.py).
Fields: image_file/depth_file/cloud_file relative to datasets/scannet_gen/data.
GT for new AGENTS protocol: cloud_to_image = inv(image_pose) @ cloud_pose (cloud -> image camera).
"""
from __future__ import annotations
import json, pickle
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path('/home/data/return/paper_exam/FreeReg')
CUR = Path('/home/data/return/paper_exam/UniCorrn/research/curated_eval/metadata/matchable_20261021')
DS = Path('/home/data/return/paper_exam/datasets/scannet_gen')
OUT = ROOT / 'output/freereg_coarsepose/manifests/scannet_test_matchable_overlap50.json'

def main():
    df = pd.read_csv(CUR / 'matchable_pair_scannet_test.csv')
    df = df[df['overlap'] >= 0.5].copy().sort_values('pair_id').reset_index(drop=True)
    meta = pickle.load(open(DS / 'metadata/test.pkl', 'rb'))
    idx = {(e['scene_name'], e['image_file'], e['cloud_file']): e for e in meta}
    rows = []
    for _, r in df.iterrows():
        key = (r['scene_name'], r['image_file'], r['cloud_file'])
        if key not in idx:
            raise KeyError(key)
        e = idx[key]
        if abs(float(e['overlap']) - float(r['overlap'])) > 1e-9:
            raise ValueError(f'overlap mismatch {key}')
        img_pose = np.asarray(e['image_pose'], float)
        cld_pose = np.asarray(e['cloud_pose'], float)
        c2i = np.asarray(e['cloud_to_image'], float)
        if np.abs(c2i - np.linalg.inv(img_pose) @ cld_pose).max() > 1e-6:
            raise ValueError(f'cloud_to_image mismatch {key}')
        img = DS / 'data' / r['image_file']
        dep = DS / 'data' / r['depth_file']
        cloud = DS / 'data' / r['cloud_file']
        K = DS / 'data' / r['scene_name'] / 'camera-intrinsics.txt'
        for p in (img, dep, cloud, K):
            if not p.is_file():
                raise FileNotFoundError(p)
        rows.append(dict(
            pair_id=str(r['pair_id']), scene=str(r['scene_name']),
            image_file=str(r['image_file']), depth_file=str(r['depth_file']),
            cloud_file=str(r['cloud_file']),
            source_rgb=str(img), source_depth_gt=str(dep), target_cloud=str(cloud),
            intrinsics=str(K),
            overlap=float(e['overlap']), img_overlap=float(e['img_overlap']),
            pcd_overlap=float(e['pcd_overlap']),
            source_pose=img_pose.tolist(), target_pose=cld_pose.tolist(),
            cloud_to_image=c2i.tolist(),
        ))
    out = dict(name='scannet_test_matchable_overlap50', dataset='scannet',
               split='test', overlap_source='matchable pair_scannet_test.csv overlap>=0.5; source scannet_gen test.pkl overlap',
               n_pairs=len(rows), pairs=rows)
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps(dict(n=len(rows), scenes=pd.Series([x['scene'] for x in rows]).value_counts().to_dict(),
                          unique_images=df.image_file.nunique(), unique_clouds=df.cloud_file.nunique()), indent=1))
if __name__ == '__main__': main()
