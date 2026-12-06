"""Direct registration and benchmark CLI. Run from the FreeReg repository root."""
import argparse
import json
import os
from dataclasses import fields
from itertools import islice
from pathlib import Path

import numpy as np
from PIL import Image

from config import gen_config
from . import benchmark
from .features import DEFAULT_MIDAS, FeatureConfig
from .matching import MatchConfig
from .fine_match import FineConfig
from .guard import GuardConfig
from .model import FreeRegAnchor
from .pose import PoseConfig


def _options(p, classes):
    for cls in classes:
        for f in fields(cls):
            name = '--' + f.name.replace('_', '-')
            if f.type is bool:
                p.add_argument(name, action='store_true')
            else:
                p.add_argument(name, type=f.type, default=f.default)


def _settings(args, cls):
    return cls(**{f.name: getattr(args, f.name) for f in fields(cls)})


def _model(args, cfg):
    os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    return FreeRegAnchor(cfg, _settings(args, FeatureConfig), _settings(args, MatchConfig),
                         _settings(args, PoseConfig), args.device, args.midas_dir, args.clip_dir,
                         fine=_settings(args, FineConfig), guard=_settings(args, GuardConfig))


def _read_cloud(path):
    if path.suffix == '.npy':
        return np.load(path, allow_pickle=False)
    if path.suffix == '.ply':
        import open3d
        return np.asarray(open3d.io.read_point_cloud(str(path)).points)
    raise ValueError('Supported cloud files: metric Nx3 .npy or .ply')


def _json(target, obj):
    target.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=['3dmatch', 'kitti', 'scannet', 'demo'], default='3dmatch')
    p.add_argument('--device', default='cuda')
    p.add_argument('--midas-dir', type=lambda x: Path(x).resolve(), default=DEFAULT_MIDAS)
    p.add_argument('--clip-dir', type=lambda x: Path(x).resolve())
    _options(p, [FeatureConfig, MatchConfig, PoseConfig, FineConfig, GuardConfig])
    sub = p.add_subparsers(dest='action', required=True)
    s = sub.add_parser('register', help='RGB + point cloud or sensor depth, no target extrinsics')
    s.add_argument('--rgb', type=Path, required=True)
    source = s.add_mutually_exclusive_group(required=True)
    source.add_argument('--cloud', type=Path, help='Unorganized metric Nx3 .npy or .ply')
    source.add_argument('--native-depth', type=Path, help='Observed depth PNG from the target sensor')
    s.add_argument('--intrinsics', type=Path, help='3x3 RGB calibration; defaults to selected config')
    s.add_argument('--depth-intrinsics', type=Path, help='3x3 native depth calibration; defaults to selected config')
    s.add_argument('--depth-scale', type=float, help='Raw depth units per meter; defaults to selected config')
    s.add_argument('--out', type=Path, required=True)
    for name in ('benchmark', 'score'):
        s = sub.add_parser(name)
        s.add_argument('--out', type=Path, required=True, help='New run directory for benchmark; existing run for score')
        if name == 'benchmark':
            s.add_argument('--start', type=int, default=0)
            s.add_argument('--limit', type=int)
            s.add_argument('--warmup', type=int, default=1)
    a = p.parse_args()
    cfg = gen_config(f'config/{a.dataset}.yaml')
    if a.action == 'register':
        if a.out.exists() or a.out.suffix != '.npz':
            p.error('--out must be an unused .npz path')
        with Image.open(a.rgb) as im:
            rgb = np.asarray(im.convert('RGB'))
        K = np.loadtxt(a.intrinsics) if a.intrinsics else np.array(cfg.meta.rgb_intrinsic)
        native = native_ids = None
        if a.native_depth:
            scale = a.depth_scale if a.depth_scale is not None else cfg.meta.dpt_scale
            if not np.isfinite(scale) or scale <= 0:
                p.error('--depth-scale must be positive and finite')
            Kd = np.loadtxt(a.depth_intrinsics) if a.depth_intrinsics else np.array(cfg.meta.dpt_intrinsic)
            native = benchmark.read_depth(a.native_depth, scale)
            xyz, native_ids = benchmark.depth_cloud(native, Kd)
        else:
            if a.depth_intrinsics is not None or a.depth_scale is not None:
                p.error('Depth calibration inputs require --native-depth')
            xyz = _read_cloud(a.cloud)
        result = _model(a, cfg).infer(rgb, K, xyz, native, native_ids)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        result.save(a.out)
        print(json.dumps({'branch': result.branch, 'diagnostics': result.diagnostics,
                          'matches': len(result.uv), 'seconds': result.seconds,
                          'point_to_camera': result.transform.tolist() if result.transform is not None else None}))
        return
    if a.dataset == 'demo':
        p.error('The demo is not one of the three benchmark splits')
    if a.action == 'score':
        manifest = json.loads((a.out / 'manifest.json').read_text())
        if manifest['dataset'] != a.dataset:
            p.error('Dataset differs from saved manifest')
        by_key = {pair.key: pair for pair in benchmark.pairs(cfg)}
        rows = []
        for row in manifest['predictions']:
            pair = by_key[tuple(row['pair'])]
            rows.append({**row, **benchmark.score_saved(pair, cfg, a.out / row['file'], manifest['guard']['min_local_gain'],
                                                             manifest['matching']['min_margin'])})
        summary = benchmark.aggregate(rows)
        for phase in ('features', 'matching', 'pose', 'total'):
            values = [r['seconds'][phase] for r in rows]
            summary[phase + '_median_s'] = float(np.median(values))
            summary[phase + '_p90_s'] = float(np.percentile(values, 90))
        summary['branch'] = sorted({r['branch'] for r in rows})
        summary['timing_scope'] = 'Raw in-memory RGB and observed XYZ; includes model processing; excludes loading and scoring'
        _json(a.out / 'metrics.json', {'dataset': a.dataset, 'summary': summary, 'pairs': rows})
        print(json.dumps(summary))
        return
    if a.start < 0 or (a.limit is not None and a.limit < 1) or a.warmup < 0:
        p.error('Invalid benchmark slice or warmup')
    chosen = list(islice(benchmark.pairs(cfg), a.start, None if a.limit is None else a.start + a.limit))
    if not chosen:
        p.error('The requested benchmark slice is empty')
    a.out.mkdir(parents=True, exist_ok=False)
    model = _model(a, cfg)
    for _ in range(a.warmup):
        model.infer(*benchmark.load_inputs(chosen[0], cfg))
    rows = []
    for i, pair in enumerate(chosen):
        result = model.infer(*benchmark.load_inputs(pair, cfg))
        file = f'{i:06d}.npz'
        result.save(a.out / file)
        row = {'pair': pair.key, 'file': file, 'branch': result.branch, 'matches': len(result.uv),
               'seconds': result.seconds, 'diagnostics': result.diagnostics}
        rows.append(row)
        print(json.dumps(row), flush=True)
    _json(a.out / 'manifest.json', {'dataset': a.dataset, 'start': a.start, 'limit': a.limit,
                                    'warmup': a.warmup, 'device': a.device,
                                    'features': vars(_settings(a, FeatureConfig)),
                                    'matching': vars(_settings(a, MatchConfig)),
                                    'fine': vars(_settings(a, FineConfig)),
                                    'guard': vars(_settings(a, GuardConfig)),
                                    'pose': vars(_settings(a, PoseConfig)), 'predictions': rows})


if __name__ == '__main__':
    main()
