"""Bias vs dispersion of the render residual at the true pose.

For sampled pairs, render the target cloud into the source camera using the
benchmark ground-truth pose, and bin the signed log residual
    r = log(z_source_mono) - log(z_render)
by rendered depth. Per bin report the median (bias) and MAD (dispersion), both
raw and after removing each pair's global median scale.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from config import gen_config
from freereg_anchor import benchmark
from freereg_geometry_fusion.pilot import select_pairs
from freereg_renderverify.render_score import load_cloud, project_render, zbuffer

ROOT = Path(__file__).resolve().parents[2]
BINS = [0, 5, 10, 20, 40, 80]
GROUPS = {
    'kitti': ['kitti'],
    'odom': ['kitti_odom00', 'kitti_odom05', 'kitti_odom07'],
    'scannet': ['scannet'],
    '3d': ['3dmatch'],
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--group', choices=list(GROUPS), required=True)
    ap.add_argument('--limit', type=int, default=60)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    dss = GROUPS[args.group]
    pairs = []
    cfgs = {}
    for ds in dss:
        cfg = gen_config(str(ROOT / 'config' / (ds + '.yaml')))
        cfgs[ds] = cfg
        ps = list(select_pairs(cfg, 'full'))
        step = max(1, len(ps) // max(1, args.limit // len(dss)))
        pairs += [(ds, p) for p in ps[::step][:args.limit // len(dss)]]
    raw = {i: [] for i in range(len(BINS) - 1)}
    centered = {i: [] for i in range(len(BINS) - 1)}
    for ds, p in pairs:
        cfg = cfgs[ds]
        stage = ROOT / f'output/freereg_da3/strict-full-{ds}'
        s = torch.load(stage / p.scene.name / 'feat' / (p.query + '.feat.pth'), map_location='cpu')
        t = torch.load(stage / p.scene.name / 'feat' / (p.target + '.feat.pth'), map_location='cpu')
        zs = np.load(s['zoe_fn']).astype(np.float64)
        K = np.asarray(cfg.meta.rgb_intrinsic, np.float64)
        cloud = load_cloud(t['dpt_fn'].replace('.dense.depth.png', '.depth.png'),
                           np.asarray(cfg.meta.dpt_intrinsic), cfg.meta.dpt_scale)
        T = benchmark.ground_truth(p, cfg)
        g = 2
        Ks = np.array([[K[0, 0] / g, 0, K[0, 2] / g],
                       [0, K[1, 1] / g, K[1, 2] / g], [0, 0, 1.0]])
        u, zz = project_render(T, cloud, Ks)
        rend, _ = zbuffer(u, zz, Ks, zs[::g, ::g].shape)
        z = zs[::g, ::g]
        both = np.isfinite(rend) & (z > 0) & (rend > 0)
        if both.sum() < 50:
            continue
        r = np.log(z[both]) - np.log(rend[both])
        dep = rend[both]
        center = float(np.median(r))
        for i in range(len(BINS) - 1):
            m = (dep >= BINS[i]) & (dep < BINS[i + 1])
            if m.sum() >= 20:
                raw[i].append(float(np.median(r[m])))
                centered[i].append(float(np.median(r[m] - center)))
    out = {}
    for i in range(len(BINS) - 1):
        v = raw[i]
        c = centered[i]
        if not v:
            continue
        out[f'{BINS[i]}-{BINS[i+1]}'] = dict(
            n=len(v),
            bias=float(np.median(v)),
            bias_mad=float(np.median(np.abs(np.array(v) - np.median(v)))),
            centered_bias=float(np.median(c)),
            centered_mad=float(np.median(np.abs(np.array(c) - np.median(c)))))
    (ROOT / args.out).write_text(json.dumps(dict(group=args.group, pairs=len(pairs), bins=out),
                                            indent=1) + '\n')
    print(json.dumps(out))


if __name__ == '__main__':
    main()
