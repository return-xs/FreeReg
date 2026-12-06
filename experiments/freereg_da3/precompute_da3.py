"""Precompute metric depth with frozen DA3METRIC-LARGE (run in the DA3 env).

Input manifest: JSON list of {"rgb": path, "intrinsics": 3x3, "out": path}.
Output: float32 .npy at the original RGB grid, metres.

Official conversion: z_m = focal_on_processed_grid * raw / 300. Do not use
DA3's predicted camera pose or intrinsics, and never calibrate with sensor
depth or target point clouds here.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from depth_anything_3.api import DepthAnything3


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--manifest', type=Path, required=True)
    ap.add_argument('--model', default='depth-anything/DA3METRIC-LARGE')
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()
    jobs = json.loads(args.manifest.read_text())
    model = DepthAnything3.from_pretrained(args.model).to(args.device)
    model.eval()
    for job in jobs:
        rgb = Path(job['rgb'])
        out = Path(job['out'])
        out.parent.mkdir(parents=True, exist_ok=True)
        K = np.asarray(job['intrinsics'], dtype=np.float32)
        with Image.open(rgb) as im:
            width, height = im.size
        pred = model.inference([str(rgb)], intrinsics=K[None])
        raw = np.asarray(pred.depth[0], dtype=np.float32)
        hp, wp = raw.shape
        fx, fy = float(K[0, 0]), float(K[1, 1])
        focal = 0.5 * (fx * wp / width + fy * hp / height)
        metric = raw * focal / 300.0
        metric = np.asarray(Image.fromarray(metric).resize((width, height), Image.BILINEAR),
                            dtype=np.float32)
        np.save(out, metric)
        print(json.dumps(dict(out=str(out), shape=list(metric.shape),
                              median=float(np.median(metric)),
                              p05=float(np.percentile(metric, 5)),
                              p95=float(np.percentile(metric, 95)),
                              processed=[hp, wp], focal=focal)), flush=True)


if __name__ == '__main__':
    main()
