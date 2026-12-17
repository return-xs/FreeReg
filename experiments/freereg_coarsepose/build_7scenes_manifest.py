"""Build 7Scenes test manifest: matchable_20261021 pairs with source overlap >= 0.5.

Coverage source: UniCorrn 7scenes/build_metadata.py formula (bidirectional 3D NN
r=0.0375, overlap=min(img_overlap,pcd_overlap)), values preserved from
datasets/7Scenes/metadata/test-full.pkl and filtered by
research/curated_eval/metadata/matchable_20261021/matchable_pair_7scenes_test.csv.
Pair keep-override is already reflected in the curated CSV.
"""
from __future__ import annotations
import json, pickle
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path('/home/data/return/paper_exam/FreeReg')
DS = Path('/home/data/return/paper_exam/datasets/7Scenes')
CUR = Path('/home/data/return/paper_exam/UniCorrn/research/curated_eval/metadata/matchable_20261021')
OUT = ROOT / 'output/freereg_coarsepose/manifests/7scenes_test_matchable_overlap50.json'

def main():
    df = pd.read_csv(CUR / 'matchable_pair_7scenes_test.csv')
    df = df[df['overlap'] >= 0.5].copy().sort_values('pair_id').reset_index(drop=True)
    pkl = pickle.load(open(DS / 'metadata/test-full.pkl', 'rb'))
    idx = {(e['scene_name'], e['image_file'], e['cloud_file']): e for e in pkl}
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
            raise ValueError(f'pose convention mismatch {key}')
        T_gt = np.linalg.inv(cld_pose) @ img_pose
        img_abs = DS / 'data' / r['image_file']
        dep_abs = DS / 'data' / r['depth_file']
        cloud_abs = DS / 'data' / r['cloud_file']
        for p in (img_abs, dep_abs, cloud_abs):
            if not p.is_file():
                raise FileNotFoundError(p)
        rows.append(dict(
            pair_id=str(r['pair_id']), scene=str(r['scene_name']),
            image_file=str(r['image_file']), depth_file=str(r['depth_file']),
            cloud_file=str(r['cloud_file']),
            source_rgb=str(img_abs), source_depth_gt=str(dep_abs),
            target_cloud=str(cloud_abs),
            overlap=float(e['overlap']), img_overlap=float(e['img_overlap']),
            pcd_overlap=float(e['pcd_overlap']),
            source_pose=img_pose.tolist(), target_pose=cld_pose.tolist(),
            T_gt=T_gt.tolist(),
        ))
    out = dict(name='7scenes_test_matchable_overlap50', dataset='7scenes',
               split='test', overlap_source='matchable pair_7scenes_test.csv overlap>=0.5; source test-full.pkl overlap (3D bidirectional NN r=0.0375)',
               n_pairs=len(rows), pairs=rows)
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps(dict(n=len(rows), scenes=pd.Series([x['scene'] for x in rows]).value_counts().to_dict(),
                          unique_images=df.image_file.nunique(), unique_clouds=df.cloud_file.nunique()), indent=1))
if __name__ == '__main__': main()
