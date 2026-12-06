"""Export one real FreeReg target point cloud for the Utonia smoke test."""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from config import gen_config  # noqa: E402
from freereg_geometry_fusion.pilot import select_pairs  # noqa: E402


def main():
    ds = '3dmatch'
    cfg = gen_config(str(ROOT / 'config' / (ds + '.yaml')))
    p = select_pairs(cfg, 'full')[0]
    suffix = '.dense.depth.png' if cfg.meta.densify else '.depth.png'
    fn = p.path(p.target, suffix)
    if not Path(fn).is_file():
        fn = p.path(p.target, '.depth.png')
    d = np.array(Image.open(fn)).astype(np.float64) / cfg.meta.dpt_scale
    K = np.asarray(cfg.meta.dpt_intrinsic, np.float64)
    v, u = np.nonzero(d > 0)
    z = d[v, u]
    x = (u - K[0, 2]) / K[0, 0] * z
    y = (v - K[1, 2]) / K[1, 1] * z
    coord = np.stack([x, y, z], 1).astype(np.float32)
    color = np.full_like(coord, 0.5)
    normal = np.zeros_like(coord)
    out = Path('/home/data/return/paper_exam/Utonia/ckpt/sample_target.npz')
    np.savez_compressed(out, coord=coord, color=color, normal=normal)
    print(out, coord.shape, 'depth', float(z.min()), float(z.max()))


if __name__ == '__main__':
    main()
