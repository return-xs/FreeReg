"""Export 24 pool-missing pairs (clouds, keypoints, GT) for the Utonia pilot."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from config import gen_config  # noqa: E402
from experiments.freereg_anchor import benchmark  # noqa: E402
from experiments.freereg_geometry_fusion.pilot import feature_path, select_pairs  # noqa: E402

ROWS = ['output/matchanything/three_expert_rows_disp.json',
        'output/matchanything/three_expert_rows_3d_disp.json']
STAGE = {'3dmatch': 'output/freereg_da3/strict-full-3dmatch',
         'scannet': 'output/freereg_da3/strict-full-scannet'}


def cloud_from_depth(depth, K, color=None):
    v, u = np.nonzero(depth > 0)
    z = depth[v, u]
    x = (u - K[0, 2]) / K[0, 0] * z
    y = (v - K[1, 2]) / K[1, 1] * z
    coord = np.stack([x, y, z], 1).astype(np.float32)
    if color is None:
        col = np.full_like(coord, 0.5)
    else:
        col = color[v, u].astype(np.float32) / 255.0
    # normals from depth-neighbour cross product, oriented toward the camera (-z)
    P = np.zeros((*depth.shape, 3), np.float64)
    P[v, u] = coord
    tu = np.zeros_like(P)
    tv = np.zeros_like(P)
    tu[:, :-1] = P[:, 1:] - P[:, :-1]
    tv[:-1, :] = P[1:, :] - P[:-1, :]
    n = np.cross(tu, tv)
    ln = np.linalg.norm(n, axis=2, keepdims=True)
    n = np.divide(n, ln, out=np.zeros_like(n), where=ln > 1e-8)
    n[n[..., 2] > 0] *= -1
    normal = n[v, u].astype(np.float32)
    lookup = -np.ones(depth.shape, np.int64)
    lookup[v, u] = np.arange(len(z))
    return coord, col, normal, lookup


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--datasets', default='3dmatch,scannet')
    ap.add_argument('--per-dataset', type=int, default=12)
    ap.add_argument('--mix-success', action='store_true',
                    help='half original-success, half pool-missing pairs')
    ap.add_argument('--exclude-dir', default='',
                    help='directory of npz pairs whose keys are excluded')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='output/freereg_utonia/pairs')
    args = ap.parse_args()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    excluded = set()
    if args.exclude_dir:
        for f in Path(args.exclude_dir).glob('*.npz'):
            excluded.add(str(np.load(f, allow_pickle=True)['key']))

    rows = []
    for f in ROWS:
        rows += json.loads((ROOT / f).read_text())
    for ds in args.datasets.split(','):
        cfg = gen_config(str(ROOT / 'config' / (ds + '.yaml')))
        pairs = {f'{ds}|{p.scene.name}|{p.query}|{p.target}': p for p in select_pairs(cfg, 'full')}
        fails = [r for r in rows if r['ds'] == ds and not any(r['ok'])
                 and r['key'] not in excluded]
        oks = [r for r in rows if r['ds'] == ds and any(r['ok'])
               and r['key'] not in excluded]
        rng = np.random.default_rng(args.seed)
        if args.mix_success:
            n_ok = args.per_dataset // 2
            n_fail = args.per_dataset - n_ok
            take = ([oks[i] for i in rng.choice(len(oks), min(n_ok, len(oks)), replace=False)]
                    + [fails[i] for i in rng.choice(len(fails), min(n_fail, len(fails)), replace=False)])
        else:
            take = fails if len(fails) <= args.per_dataset else \
                [fails[i] for i in rng.choice(len(fails), args.per_dataset, replace=False)]
        for idx, r in enumerate(take):
            key = r['key']
            if key not in pairs:
                continue
            p = pairs[key]
            stage = ROOT / STAGE[ds]
            s = torch.load(feature_path(stage, None, p, p.query), map_location='cpu')
            t = torch.load(feature_path(stage, None, p, p.target), map_location='cpu')
            zs = np.load(s['zoe_fn']).astype(np.float64)
            rgb = None
            if 'rgb_fn' in s:
                rgb = np.array(Image.open(s['rgb_fn']).convert('RGB'))
            coord_s, col_s, nor_s, look_s = cloud_from_depth(
                zs, np.asarray(cfg.meta.rgb_intrinsic, np.float64), rgb)
            suffix = '.dense.depth.png' if cfg.meta.densify else '.depth.png'
            dfn = p.path(p.target, suffix)
            if not Path(dfn).is_file():
                dfn = p.path(p.target, '.depth.png')
            dt = np.array(Image.open(dfn)).astype(np.float64) / cfg.meta.dpt_scale
            coord_t, col_t, nor_t, look_t = cloud_from_depth(
                dt, np.asarray(cfg.meta.dpt_intrinsic, np.float64), None)
            uv_s = np.asarray(s['rgb_kpts_uv'], np.int64)
            uv_t = np.asarray(t['dpt_kpts_uv'], np.int64)
            ok_s = ((uv_s[:, 0] >= 0) & (uv_s[:, 0] < zs.shape[1]) &
                    (uv_s[:, 1] >= 0) & (uv_s[:, 1] < zs.shape[0]))
            ok_t = ((uv_t[:, 0] >= 0) & (uv_t[:, 0] < dt.shape[1]) &
                    (uv_t[:, 1] >= 0) & (uv_t[:, 1] < dt.shape[0]))
            si = np.full(len(uv_s), -1, np.int64)
            ti = np.full(len(uv_t), -1, np.int64)
            si[ok_s] = look_s[uv_s[ok_s, 1], uv_s[ok_s, 0]]
            ti[ok_t] = look_t[uv_t[ok_t, 1], uv_t[ok_t, 0]]
            gt = benchmark.ground_truth(p, cfg)
            fn = out / f'{ds}-{idx:02d}.npz'
            np.savez_compressed(
                fn, coord_s=coord_s, col_s=col_s, nor_s=nor_s, si=si,
                coord_t=coord_t, col_t=col_t, nor_t=nor_t, ti=ti,
                gt=gt, key=np.array(key))
            print(fn, len(coord_s), len(coord_t), len(si), len(ti), flush=True)


if __name__ == '__main__':
    main()
