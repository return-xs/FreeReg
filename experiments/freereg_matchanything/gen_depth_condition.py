"""Save the ControlNet depth condition image itself (no generation).

This is the strict control for the generated-target experiment: it applies the
exact same depth normalization (2nd-85th percentile, inverted), the same
512-short-side resize, and the same mapping back to the target grid, but skips
the diffusion decoder. Any difference from the generated-image arm is therefore
due to generation, not preprocessing.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from config import gen_config
from experiments.freereg_geometry_fusion.pilot import feature_path, select_pairs
from tools.controlnet.diff_feature.control_dpt import dpt_processor
from tools.controlnet.utils.util import HWC3, resize_image

ROOT = Path(__file__).resolve().parents[2]
STAGES = {
    ('3dmatch', 'development'): 'output/freereg_da3/dev-3dmatch',
    ('kitti', 'development'): 'output/freereg_da3/dev-kitti',
    ('scannet', 'development'): 'output/freereg_da3/dev-scannet',
    ('3dmatch', 'confirmation'): 'output/freereg_da3/confirmation-3dmatch',
    ('kitti', 'confirmation'): 'output/freereg_da3/confirmation-kitti',
    ('scannet', 'confirmation'): 'output/freereg_da3/confirmation-scannet',
    ('3dmatch', 'novel'): 'output/freereg_da3/strict-novel-3dmatch',
    ('kitti', 'novel'): 'output/freereg_da3/novel-kitti',
    ('scannet', 'novel'): 'output/freereg_da3/strict-novel-scannet',
    ('3dmatch', 'tune'): 'output/freereg_da3/tune-3dmatch',
    ('kitti', 'tune'): 'output/freereg_da3/tune-kitti',
    ('scannet', 'tune'): 'output/freereg_da3/strict-tune-scannet',
    ('3dmatch', 'holdout'): 'output/freereg_da3/holdout-3dmatch',
    ('kitti', 'holdout'): 'output/freereg_da3/holdout-kitti',
    ('scannet', 'holdout'): 'output/freereg_da3/strict-holdout-scannet',
}


def condition_image(dpt_fn, out_size):
    d = np.array(Image.open(dpt_fn))
    dn = dpt_processor.depth_normalize(None, d)
    dn = HWC3(dn)
    dn = np.array(resize_image(dn, 512))
    return cv2.resize(dn, out_size, interpolation=cv2.INTER_AREA)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--split', choices=['development', 'confirmation', 'novel', 'tune', 'holdout'], required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for ds in ('3dmatch', 'kitti', 'scannet'):
        cfg = gen_config(str(ROOT / 'config' / (ds + '.yaml')))
        stage = ROOT / STAGES[(ds, args.split)]
        Wt, Ht = cfg.meta.dpt_size
        for idx, pair in enumerate(select_pairs(cfg, args.split)):
            t = torch.load(feature_path(stage, None, pair, pair.target), map_location='cpu')
            img = condition_image(t['dpt_fn'], (Wt, Ht))
            Image.fromarray(img).save(args.out / f'{ds}-{idx:02d}.png')
            print(ds, pair.key, img.shape, flush=True)


if __name__ == '__main__':
    main()
