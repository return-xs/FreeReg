"""Raw-file pair loading for inference (manifest only; NEVER reads GT/pickle)."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Dict

import numpy as np
from PIL import Image

from experiments.freereg_arch import acceptance as AC
from experiments.freereg_biedge.depth_plane_target import extract_target_structure_edges

ROOT = Path('/home/data/return/paper_exam/FreeReg')
MASK_ROOT = ROOT / 'output/freereg_arch/source_masks'


def load_intrinsics_from_files(rgb_shape, depth_shape, rgb_calib_path, dpt_calib_path):
    def _read(fn):
        return np.asarray(np.loadtxt(fn), float).reshape(3, 3)

    def _fit(K, shape, ref_hw):
        H, W = shape[:2]
        rh, rw = ref_hw
        K = K.copy()
        if (H, W) != (rh, rw):
            K[0, 0] *= W / rw; K[1, 1] *= H / rh
            K[0, 2] *= W / rw; K[1, 2] *= H / rh
        return K

    Ks = _fit(_read(rgb_calib_path), rgb_shape, (968, 1296))
    Kt = _fit(_read(dpt_calib_path), depth_shape, (480, 640))
    return Ks, Kt


def load_pair_assets(row: Dict, view_ns: str = 'arch_p0') -> Dict:
    t0 = time.time()
    scene, src, tgt = row['scene'], row['src'], row['tgt']
    source_rgb = np.array(Image.open(row['source_rgb']).convert('RGB'))
    Ds = np.load(row['source_depth_da3']).astype(np.float32)
    Ds[~np.isfinite(Ds) | (Ds <= 0)] = 0
    raw = np.array(Image.open(row['target_raw_depth'])).astype(np.float32) / 1000.0
    raw[raw < 0.05] = 0
    Ks, Kt = load_intrinsics_from_files(
        source_rgb.shape, raw.shape,
        row['source_pix_calib'], row['target_pix_calib'])
    raw_recon, raw_holdout, hold_mask = AC.split_raw_depth(raw, block=16)
    # guard: never silently read legacy Zoe/FreeReg depth cache
    sd_path = str(row['source_depth_da3'])
    if ('/data/scannet/' in sd_path and '/eval/query/' in sd_path and
            '/freereg_da3/' not in sd_path):
        raise ValueError(f'refusing legacy non-DA3 source depth: {sd_path}')
    if row.get('hashes', {}).get('source_depth_da3'):
        md5 = hashlib.md5(Path(sd_path).read_bytes()).hexdigest()
        if md5 != row['hashes']['source_depth_da3']:
            raise ValueError(f'source DA3 depth hash mismatch: {sd_path}')
    mask_dir = MASK_ROOT / scene / src
    meta = json.load(open(mask_dir / 'sam3_meta.json'))
    masks = np.load(mask_dir / 'sam3_masks.npz')['masks']
    t1 = time.time()
    base = extract_target_structure_edges(
        raw_recon, Kt, max_edges=160, view_ns=view_ns)
    t_base = time.time() - t1
    return dict(
        row=row, scene=scene, src=src, tgt=tgt,
        source_rgb=source_rgb, Ds=Ds, raw=raw,
        raw_recon=raw_recon, raw_holdout=raw_holdout, hold_mask=hold_mask,
        Ks=Ks, Kt=Kt, base=base, meta=meta, masks=masks,
        view_ns=view_ns,
        input_load_time_s=t1 - t0, base_time_s=t_base,
        raw_valid_frac=float((raw > 0).mean()),
        raw_recon_valid_frac=float((raw_recon > 0).mean()),
        raw_holdout_valid_frac=float((raw_holdout > 0).mean()),
    )
