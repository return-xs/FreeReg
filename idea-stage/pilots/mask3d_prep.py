"""Prepare one pseudo-ScanNet scene for Mask3D inference.

Mask3D expects a float32 array of N x 12 columns:
  coord(3) color(3) normal(3) segment(1) label+instance(2)
plus a database yaml, label_database.yaml and color_mean_std.yaml.

Our clouds are colourless .npy (N,3). We voxel-downsample at 2 cm, estimate
normals, and fill colour with 128 (grey). This is exactly the domain gap we
want to measure: geometry-only input to a ScanNet-trained segmenter.
"""
import json
import os

import numpy as np
import open3d as o3d
import yaml

ROOT = '/home/data/return/paper_exam/datasets'
OUT = '/home/data/return/paper_exam/Mask3D/data/processed/scannet'


def load_cloud(pair_idx=0):
    p = json.load(open('idea-stage/pilots/hard7_pairs.json'))[pair_idx]
    base = f'{ROOT}/{p["ds"]}/data/{p["scene"]}'
    cloud = np.load(f'{base}/{p["cloud"]}')
    name = f"{p['ds']}_{p['scene']}_{p['cloud'].replace('.npy', '')}"
    return cloud, name


def main():
    os.makedirs(OUT, exist_ok=True)
    cloud, name = load_cloud(0)
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(cloud)
    pc = pc.voxel_down_sample(0.02)
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30))
    pc.orient_normals_towards_camera_location(np.array([0.0, 0.0, 0.0]))
    P = np.asarray(pc.points)
    N = np.asarray(pc.normals)
    n = len(P)
    arr = np.zeros((n, 12), np.float32)
    arr[:, 0:3] = P
    arr[:, 3:6] = 128.0                       # colour is missing in our clouds
    arr[:, 6:9] = N
    arr[:, 9] = 0.0
    arr[:, 10] = 255.0                        # semantic ignore
    arr[:, 11] = -1.0                         # no instance label
    np.save(f'{OUT}/{name}.npy', arr)
    entry = dict(scene=name,
                 filepath=f'data/processed/scannet/{name}.npy',
                 instance_gt_filepath=f'data/processed/scannet/{name}.npy',
                 raw_filepath=f'data/processed/scannet/{name}.npy')
    for mode in ('train', 'validation'):
        with open(f'{OUT}/{mode}_database.yaml', 'w') as f:
            yaml.safe_dump([entry], f)
    # 20-class label database
    import sys
    sys.path.insert(0, '/home/data/return/paper_exam/Mask3D')
    from datasets.scannet200.scannet200_constants import (
        VALID_CLASS_IDS_20, CLASS_LABELS_20, SCANNET_COLOR_MAP_20)
    labels = {}
    for row_id, cid in enumerate(VALID_CLASS_IDS_20):
        labels[int(cid)] = dict(name=CLASS_LABELS_20[row_id],
                                validation=True,
                                color=list(SCANNET_COLOR_MAP_20[cid]))
    with open(f'{OUT}/label_database.yaml', 'w') as f:
        yaml.safe_dump(labels, f)
    with open(f'{OUT}/color_mean_std.yaml', 'w') as f:
        yaml.safe_dump(dict(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]), f)
    print(name, n, 'points')


if __name__ == '__main__':
    main()
