"""Cheap feasibility check: target depth -> depth-conditioned SD pseudo-RGB.

No matching yet. Saves the input depth (visualized) and the generated RGB for a
few pool-missing pairs, so we can judge whether the pseudo-RGB is plausible
enough to be matched against the real source image.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from config import gen_config  # noqa: E402
from freereg_geometry_fusion.pilot import select_pairs  # noqa: E402

import types  # noqa: E402
import importlib.machinery  # noqa: E402
if 'wandb' not in sys.modules:
    _w = types.ModuleType('wandb')
    for _n in ('init', 'log', 'finish', 'watch', 'config'):
        setattr(_w, _n, lambda *a, **k: None)
    _w.__spec__ = importlib.machinery.ModuleSpec('wandb', None)
    sys.modules['wandb'] = _w

from tools.controlnet.diff_feature.basic import capture  # noqa: E402
from tools.controlnet.diff_feature.control_dpt import dpt_processor  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--datasets', default='3dmatch,scannet')
    ap.add_argument('--per-dataset', type=int, default=1)
    ap.add_argument('--prompt', default='a photo of a room, furniture, household items')
    ap.add_argument('--out', default='output/pseudo_rgb')
    args = ap.parse_args()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    cap = capture(seed=12345, t=150, cn_ckpt='control_v11f1p_sd15_depth_ft.pth')
    dp = dpt_processor(cap)
    for ds in args.datasets.split(','):
        cfg = gen_config(str(ROOT / 'config' / (ds + '.yaml')))
        pairs = select_pairs(cfg, 'full')
        for p in pairs[:args.per_dataset]:
            suffix = '.dense.depth.png' if cfg.meta.densify else '.depth.png'
            dpt_fn = p.path(p.target, suffix)
            if not Path(dpt_fn).is_file():
                dpt_fn = p.path(p.target, '.depth.png')
            key = f'{ds}_{p.scene.name}_{p.query}_{p.target}'.replace('/', '_')
            try:
                depth, dpt = dp.load_dpt(str(dpt_fn))
                dpt_t = dp.control_input(dpt)
                _, x = dp.control_process(dpt_t, prompt=args.prompt, final_output=True)
                img = ((x[0].permute(1, 2, 0).detach().cpu().numpy() + 1.0) * 127.5)
                img = np.clip(img, 0, 255).astype(np.uint8)
                Image.fromarray(img).save(out / f'{key}_pseudo_rgb.png')
                # save the depth visualization returned by the loader
                dv = depth.astype(np.float32)
                dv = (dv - dv.min()) / (dv.max() - dv.min() + 1e-6) * 255
                Image.fromarray(dv.astype(np.uint8)).save(out / f'{key}_depth.png')
                # copy the real source RGB for side-by-side inspection
                src = p.path(p.query, '.color.png')
                if Path(src).is_file():
                    Image.open(src).save(out / f'{key}_source_rgb.png')
                print(key, 'ok', img.shape, flush=True)
            except Exception as e:
                print(key, 'ERR', repr(e)[:160], flush=True)


if __name__ == '__main__':
    main()
