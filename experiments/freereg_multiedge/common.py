"""Common I/O for the multi-channel structural-edge study (E56).

Pairs are the 7 "hard" 2D-3D pairs already used by E50
(`idea-stage/pilots/hard7_pairs.json`).  For every pair we also load the
**sensor depth of the image frame** (`depth_<idx>.png`, uint16 millimetres).
That depth is not used anywhere in the registration method: it is the
independent reference against which edge evidence is scored.

Verified for pair 0: the cloud projected with the GT pose agrees with the
sensor depth (median |dz| = 2.3 cm, 79 % within 5 cm), so the pose/metadata
are consistent and the sensor depth is aligned with the colour image.
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path('/home/data/return/paper_exam/datasets')
PILOT = Path('idea-stage/pilots')


def pair_meta(pi):
    pairs = json.load(open(PILOT / 'hard7_pairs.json'))
    m = json.load(open(PILOT / 'hard7_meta.json'))
    p = pairs[pi]
    key = f'{p["ds"]}|{p["scene"]}|{p["image"]}|{p["cloud"]}'
    T = np.array(m[key], float)
    base = ROOT / p['ds'] / 'data' / p['scene']
    return p, base, T


def load_pair(pi):
    """Everything a channel / evaluator needs, in the colour camera frame."""
    p, base, T = pair_meta(pi)
    img = np.array(Image.open(base / p['image']).convert('RGB'))
    K = np.loadtxt(base / 'camera-intrinsics.txt')
    cloud = np.load(base / p['cloud'])
    di = p['image'].split('_')[-1]
    D = np.array(Image.open(base / f'depth_{di}')).astype(np.float32) / 1000.0
    D[~np.isfinite(D)] = 0.0
    D[D < 0.05] = 0.0
    da3 = np.load(PILOT / 'da3_depth' / f'{pi}.npy').astype(np.float32)
    da3[~np.isfinite(da3) | (da3 <= 0)] = 0.0
    return dict(pi=pi, tag=f'{p["ds"]}/{p["scene"]}/{p["image"]}',
                image=img, K=K, cloud=cloud, T=T, depth=D, da3=da3,
                cloud_name=p['cloud'])


def backproject(D, K):
    H, W = D.shape
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    u, v = np.meshgrid(np.arange(W, dtype=np.float32),
                       np.arange(H, dtype=np.float32))
    X = np.stack([(u - cx) / fx * D, (v - cy) / fy * D, D], -1)
    return X.astype(np.float32)


def project(X, K, T, W, H):
    Y = X @ T[:3, :3].T + T[:3, 3]
    z = Y[:, 2]
    u = K[0, 0] * Y[:, 0] / np.maximum(z, 1e-6) + K[0, 2]
    v = K[1, 1] * Y[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
    ok = (z > 0.1) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    return np.stack([u, v], 1), ok, z
