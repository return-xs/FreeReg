"""Generate a target image from the target depth via the frozen ControlNet.

This is the allowed way to obtain a target image without using the dataset's
target RGB: the image is produced from the target point-cloud depth by the
depth-conditioned diffusion model already used by FreeReg.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from config import gen_config
from experiments.freereg_da3.pose_fix import enable as enable_pose_fix
from experiments.freereg_geometry_fusion.pilot import feature_path, select_pairs
from tools.controlnet.cn_feat import control_extractor

ROOT = Path(__file__).resolve().parents[2]
STAGES = {
    ('3dmatch', 'development'): 'output/freereg_da3/dev-3dmatch',
    ('kitti', 'development'): 'output/freereg_da3/dev-kitti',
    ('scannet', 'development'): 'output/freereg_da3/dev-scannet',
    ('3dmatch', 'confirmation'): 'output/freereg_da3/confirmation-3dmatch',
    ('kitti', 'confirmation'): 'output/freereg_da3/confirmation-kitti',
    ('scannet', 'confirmation'): 'output/freereg_da3/confirmation-scannet',
}


@torch.no_grad()
def generate(ext, dpt_fn, out_size):
    depth, dpt = ext.dpt_processing.load_dpt(dpt_fn)
    hint = ext.dpt_processing.control_input(dpt)
    _, x_samples = ext.dpt_processing.control_process(hint, prompt=ext.prompt, final_output=True)
    x = x_samples[0].detach().cpu().float()
    x = ((x + 1.0) * 0.5).clamp(0, 1)
    img = (x.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    im = Image.fromarray(img).resize(out_size, resample=Image.BILINEAR)
    return np.array(im)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--split', choices=['development', 'confirmation'], required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    enable_pose_fix()
    cfg = gen_config(str(ROOT / 'config' / '3dmatch.yaml'))
    cn = cfg.feat.cn
    ext = control_extractor(load_model=True, seed=int(cn.seed), t=int(cn.step),
                            basic=cn.ckpts.basic, yaml=cn.ckpts.yaml,
                            sd_ckpt=cn.ckpts.sd_ckpt, cn_ckpt=cn.ckpts.cn_ckpt,
                            prompt=cn.prompt)
    for ds in ('3dmatch', 'kitti', 'scannet'):
        cfg = gen_config(str(ROOT / 'config' / (ds + '.yaml')))
        ext.prompt = str(cfg.feat.cn.prompt)
        stage = ROOT / STAGES[(ds, args.split)]
        Wt, Ht = cfg.meta.dpt_size
        for idx, pair in enumerate(select_pairs(cfg, args.split)):
            t = torch.load(feature_path(stage, None, pair, pair.target), map_location='cpu')
            img = generate(ext, t['dpt_fn'], (Wt, Ht))
            Image.fromarray(img).save(args.out / f'{ds}-{idx:02d}.png')
            print(ds, pair.key, img.shape, flush=True)
            if args.smoke:
                return


if __name__ == '__main__':
    main()
