"""Feature-only UniCorrn entry: 256-d descriptors on both sides, no query decoder.

This module deliberately does NOT call ``forward_img_to_pcd``: that path runs the
query decoder and coordinate regression, and returns ``desc_tgt=None`` unless a
target position is supplied. We only keep the image encoder, point encoder,
unified feature encoder/upsampler, and the two 512->256 descriptor heads.

Run in the Py3.11 ``return-unicorrn`` environment. FreeReg's Py3.8 environment
is only used later for pruning/solving/evaluation.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
IMG_H, IMG_W = 384, 512


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load_model(unicorrn_root: str | Path, ckpt: str | Path, device='cuda'):
    import sys
    root = Path(unicorrn_root).resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from unicorrn.model import build_model
    from unicorrn.utils.config import read_yaml_config
    from unicorrn.utils import safe_load_weights

    cfg = read_yaml_config(str(root / 'configs/models/unicorrn_large_stage2.yml'))
    model = build_model(cfg.NAME, cfg=cfg)
    weights = torch.load(str(ckpt), map_location='cpu', weights_only=False)
    raw = {k.replace('module.', ''): v for k, v in weights['model'].items()}
    sd = model.state_dict()
    missing = [k for k in sd if k not in raw]
    unexpected = [k for k in raw if k not in sd]
    shape = [k for k in sd if k in raw and tuple(sd[k].shape) != tuple(raw[k].shape)]
    if missing or unexpected or shape:
        raise RuntimeError(f'strict load failed: missing={missing[:5]} '
                           f'unexpected={unexpected[:5]} shape={shape[:5]}')
    safe_load_weights(model, weights['model'])
    # verify the executed modules and the learned KNN sigma are present
    for key in ('decoder.descriptor_2d.weight', 'decoder.descriptor_3d.weight',
                'decoder.knn_sampler.sigma'):
        if key not in sd:
            raise RuntimeError(f'missing executed module: {key}')
    model.eval().to(device)
    return model, sha256(ckpt)


def preprocess_image(rgb_path: str | Path):
    with Image.open(rgb_path) as im:
        im = im.convert('RGB')
        W, H = im.size
        im = im.resize((IMG_W, IMG_H), Image.BILINEAR)
        arr = np.asarray(im, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(arr).permute(2, 0, 1)[None].float()
    return tensor, (W, H)


def build_target_cloud(depth_path: str | Path, K: np.ndarray, depth_scale: float,
                       dmin: float, dmax: float):
    with Image.open(depth_path) as im:
        d = np.asarray(im, dtype=np.float32) / float(depth_scale)
    h, w = d.shape
    ys, xs = np.mgrid[0:h, 0:w]
    valid = (d > dmin) & (d < dmax)
    z = d[valid]
    x = (xs[valid] - K[0, 2]) * z / K[0, 0]
    y = (ys[valid] - K[1, 2]) * z / K[1, 1]
    pts = np.stack([x, y, z], axis=1).astype(np.float32)
    return pts


def normalize_points(points: np.ndarray):
    centroid = points.mean(axis=0, dtype=np.float32)
    centered = points - centroid
    length = float(np.max(np.sqrt(np.sum(centered ** 2, axis=1))))
    norm = centered / (length + 1e-8)
    return norm.astype(np.float32), dict(centroid=centroid.astype(np.float32), length=length)


def grid_coord(points: np.ndarray, grid_size=0.02):
    sign = np.sign(points)
    abs_grid = np.floor(np.abs(points) / grid_size).astype(np.int64)
    gc = sign * abs_grid
    min_coord = gc.min(0)
    gc = gc - min_coord
    return gc.astype(np.int32)


def normalize_corr(points: np.ndarray, centroid: np.ndarray, length: float):
    return ((points - centroid) / (length + 1e-8)).astype(np.float32)


@torch.no_grad()
def extract_descriptors(model, rgb_path, depth_path, K, depth_scale,
                        dmin, dmax, src_uv, tgt_xyz, device='cuda',
                        max_points=30000, grid_size=0.02):
    """Return (src_desc [Ns,256], tgt_desc [Nt,256], meta)."""
    img, (W, H) = preprocess_image(rgb_path)
    img = img.to(device)

    pts = build_target_cloud(depth_path, K, depth_scale, dmin, dmax)
    if len(pts) > max_points:
        rng = np.random.default_rng(0)
        pts = pts[rng.choice(len(pts), max_points, replace=False)]
    # Native order: grid coords are built on metric coordinates (0.02 m),
    # then the network coordinates are centre/unit-sphere normalized.
    gc = grid_coord(pts, grid_size)
    norm_pts, meta = normalize_points(pts)

    sample = {
        'points': torch.from_numpy(norm_pts).to(device),
        'grid_coord': torch.from_numpy(gc).to(device),
        'lengths': torch.tensor([len(norm_pts)], device=device),
    }
    tgt_point = {
        'feat': sample['points'],
        'coord': sample['points'],
        'grid_coord': sample['grid_coord'].int(),
        'offset': torch.cumsum(sample['lengths'], dim=0).to(device),
    }

    src_feat = model._encode_img(img)
    tgt_point = model.pcd_encoder(tgt_point)
    src_feat, tgt_point, patch_shape, patch_coord_map = model.feat_encoder.forward_img_to_pcd(
        src_feat, tgt_point, img_H=IMG_H, img_W=IMG_W)

    # source query pixels -> resized image coordinates
    uv = np.asarray(src_uv, dtype=np.float32).copy()
    uv[:, 0] *= IMG_W / float(W)
    uv[:, 1] *= IMG_H / float(H)
    q2d = torch.from_numpy(uv)[None].to(device)

    src_desc = model.decoder._sample_2d_descriptors(
        model.decoder.descriptor_2d(src_feat), patch_shape, q2d)

    tgt_norm = normalize_corr(np.asarray(tgt_xyz, dtype=np.float32),
                              meta['centroid'], meta['length'])
    q3d = torch.from_numpy(tgt_norm)[None].to(device)
    mem = model.decoder.descriptor_3d(tgt_point.feat)
    tgt_desc = model.decoder._sample_3d_descriptors(mem, tgt_point, q3d)

    return (src_desc[0].float().cpu().numpy(),
            tgt_desc[0].float().cpu().numpy(),
            dict(centroid=meta['centroid'].tolist(), length=meta['length'],
                 image_size=[W, H], n_points=int(len(pts))))


def save_bundle(out_dir, model, ckpt_sha, extra=None):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(ckpt_sha256=ckpt_sha,
                entry='feature_only',
                image_size=[IMG_W, IMG_H],
                descriptors='256d both sides',
                note='no query decoder, no coordinate regression, frozen weights',
                extra=extra or {})
    (out / 'bundle.json').write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    return out
