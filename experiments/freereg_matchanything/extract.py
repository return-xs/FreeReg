"""Extract MatchAnything correspondences for the FreeReg evaluation pairs.

Run with the `return-unicorrn` Python 3.11 environment:
  PYTHONPATH=<deps>:<MatchAnything>:$PWD python freereg_matchanything/extract.py ...

Source image: the original RGB image.
Target image: the target depth map rendered as a normalized 8-bit grayscale
image (2nd-98th percentile of valid depths, replicated to 3 channels).

Outputs one `.npz` per pair with uv0, uv1, confidence and inference seconds.
"""
import argparse
import contextlib
import json
import sys
import time
import types
from pathlib import Path
from types import MethodType

import cv2
import numpy as np
import torch
from PIL import Image

# --- compatibility shims for MatchAnything's old Lightning/PL and torch.load ---
import pytorch_lightning as pl

if not hasattr(pl, 'profiler'):
    _m = types.ModuleType('pytorch_lightning.profiler')

    class SimpleProfiler:
        def start(self, *a, **k):
            pass

        def stop(self, *a, **k):
            pass

        def summary(self, *a, **k):
            return ''

    class PassThroughProfiler(SimpleProfiler):
        def profile(self, name):
            return contextlib.nullcontext()

    class PyTorchProfiler(PassThroughProfiler):
        pass

    _m.SimpleProfiler = SimpleProfiler
    _m.PassThroughProfiler = PassThroughProfiler
    _m.PyTorchProfiler = PyTorchProfiler
    sys.modules['pytorch_lightning.profiler'] = _m
    pl.profiler = _m

_orig_load = torch.load


def _load(*a, **k):
    k.setdefault('weights_only', False)
    return _orig_load(*a, **k)


torch.load = _load

from experiments.freereg_geometry_fusion.pilot import feature_path, select_pairs  # noqa: E402
from config import gen_config  # noqa: E402
from imcui.hloc.matchers.matchanything import MatchAnything  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
STAGES = {
    ('3dmatch', 'development'): 'output/freereg_da3/dev-3dmatch',
    ('kitti', 'development'): 'output/freereg_da3/dev-kitti',
    ('scannet', 'development'): 'output/freereg_da3/dev-scannet',
    ('3dmatch', 'confirmation'): 'output/freereg_da3/confirmation-3dmatch',
    ('kitti', 'confirmation'): 'output/freereg_da3/confirmation-kitti',
    ('scannet', 'confirmation'): 'output/freereg_da3/confirmation-scannet',
    ('3dmatch', 'novel'): 'output/freereg_da3/novel-3dmatch',
    ('kitti', 'novel'): 'output/freereg_da3/novel-kitti',
    ('scannet', 'novel'): 'output/freereg_da3/novel-scannet',
    ('3dmatch', 'tune'): 'output/freereg_da3/tune-3dmatch',
    ('kitti', 'tune'): 'output/freereg_da3/tune-kitti',
    ('scannet', 'tune'): 'output/freereg_da3/tune-scannet',
    ('3dmatch', 'holdout'): 'output/freereg_da3/holdout-3dmatch',
    ('kitti', 'holdout'): 'output/freereg_da3/holdout-kitti',
    ('scannet', 'holdout'): 'output/freereg_da3/holdout-scannet',
    ('scannet', 'full'): 'output/freereg_da3/strict-full-scannet',
    ('kitti', 'full'): 'output/freereg_da3/strict-full-kitti',
    ('3dmatch', 'full'): 'output/freereg_da3/strict-full-3dmatch',
    ('kitti_odom00', 'full'): 'output/freereg_da3/strict-full-kitti_odom00',
    ('kitti_odom05', 'full'): 'output/freereg_da3/strict-full-kitti_odom05',
    ('kitti_odom07', 'full'): 'output/freereg_da3/strict-full-kitti_odom07',
}


def load_rgb(path):
    return np.array(Image.open(path).convert('RGB'))


def render_depth(path=None, arr=None, mode='depth'):
    d = np.array(Image.open(path)).astype(np.float64) if arr is None else np.asarray(arr, np.float64)
    valid = d[d > 0]
    if valid.size == 0:
        raise ValueError('empty depth')
    if mode == 'inv':
        d = np.where(d > 0, 1.0 / np.maximum(d, 1e-6), 0.0)
        valid = d[d > 0]
    elif mode == 'log':
        d = np.where(d > 0, np.log(np.maximum(d, 1e-6)), 0.0)
        valid = d[d > 0]
    lo, hi = np.percentile(valid, [2, 98])
    dn = np.clip((d - lo) / (hi - lo + 1e-6), 0, 1) * 255
    return np.stack([dn] * 3, -1).astype(np.uint8)


def as_tensor(img):
    return torch.from_numpy(img).permute(2, 0, 1).float()[None] / 255.


def _raw_roma_sample(self, matches, certainty, num=10000):
    """ROMA sampling without the certainty>threshold -> 1 rewrite.

    The upstream threshold mode collapses every score above 0.05 to 1, which
    destroys confidence ranking for downstream fusion. This version keeps the
    raw certainty and only uses it as the sampling probability.
    """
    if 'balanced' in self.sample_mode:
        from roma.utils.kde import kde
    matches = matches.reshape(-1, 4)
    certainty = certainty.reshape(-1)
    if certainty.sum() == 0:
        certainty[0] = 1
    expansion = 4 if 'balanced' in self.sample_mode else 1
    try:
        good = torch.multinomial(certainty,
                                 num_samples=min(expansion * num, len(certainty)),
                                 replacement=False)
    except RuntimeError:
        return matches[[0]], certainty[[0]]
    good_matches, good_certainty = matches[good], certainty[good]
    if 'balanced' not in self.sample_mode:
        return good_matches, good_certainty
    density = kde(good_matches, std=0.1)
    p = 1 / (density + 1)
    p[density < 10] = 1e-7
    balanced = torch.multinomial(p, num_samples=min(num, len(good_certainty)),
                                 replacement=False)
    return good_matches[balanced], good_certainty[balanced]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--split', choices=['development', 'confirmation', 'novel', 'tune',
                                        'holdout', 'full'], required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--model', default='matchanything_eloftr',
                    choices=['matchanything_eloftr', 'matchanything_roma'])
    ap.add_argument('--img-resize', type=int, default=832)
    ap.add_argument('--match-threshold', type=float, default=0.001)
    ap.add_argument('--depth-source', choices=['sensor', 'da3'], default='sensor')
    ap.add_argument('--render', choices=['depth', 'inv', 'log'], default='depth')
    ap.add_argument('--target-image', type=Path, default=None,
                    help='directory of ControlNet-generated target images named <ds>-<idx>.png')
    ap.add_argument('--datasets', default='3dmatch,kitti,scannet')
    ap.add_argument('--limit', type=int, default=0, help='stop after N pairs (debug)')
    ap.add_argument('--no-raw-conf', action='store_true',
                    help='keep ROMA raw certainty instead of the 0/1 rewritten score')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    model = MatchAnything(dict(model_name=args.model, img_resize=args.img_resize,
                               match_threshold=args.match_threshold))
    if args.model == 'matchanything_roma' and not args.no_raw_conf:
        mm = model.net.model
        mm.sample = MethodType(_raw_roma_sample, mm)
        print('ROMA raw confidence enabled; sample_mode=%s' % mm.sample_mode, flush=True)
    rows = []
    for ds in args.datasets.split(','):
        cfg = gen_config(str(ROOT / 'config' / (ds + '.yaml')))
        if (ds, args.split) not in STAGES:
            continue
        stage = ROOT / STAGES[(ds, args.split)]
        for idx, pair in enumerate(select_pairs(cfg, args.split)):
            s = torch.load(feature_path(stage, None, pair, pair.query), map_location='cpu')
            t = torch.load(feature_path(stage, None, pair, pair.target), map_location='cpu')
            src = load_rgb(s['rgb_fn'])
            if args.target_image is not None:
                tgt = load_rgb(args.target_image / f'{ds}-{idx:02d}.png')
                Wt, Ht = cfg.meta.dpt_size
                if tgt.shape[:2] != (Ht, Wt):
                    tgt = cv2.resize(tgt, (Wt, Ht), interpolation=cv2.INTER_AREA)
            elif args.depth_source == 'da3':
                d = np.load(t['zoe_fn']).astype(np.float64)
                Wt, Ht = cfg.meta.dpt_size
                if d.shape[:2] != (Ht, Wt):
                    d = cv2.resize(d, (Wt, Ht), interpolation=cv2.INTER_LINEAR)
                tgt = render_depth(arr=d, mode=args.render)
            else:
                tgt = render_depth(t['dpt_fn'], mode=args.render)
            # MatchAnything requires both inputs to have the same padded size.
            # Keep the target depth frame; resize the source RGB to it and map
            # source matches back to the original RGB pixels afterwards.
            sx = sy = 1.0
            if src.shape[:2] != tgt.shape[:2]:
                h, w = tgt.shape[:2]
                sy, sx = src.shape[0] / h, src.shape[1] / w
                src = cv2.resize(src, (w, h), interpolation=cv2.INTER_AREA)
            t0 = time.perf_counter()
            with torch.no_grad():
                out = model({'image0': as_tensor(src), 'image1': as_tensor(tgt)})
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            uv0 = out['keypoints0'].numpy().astype(np.float32) * np.array([sx, sy], np.float32)
            uv1 = out['keypoints1'].numpy().astype(np.float32)
            conf = out['mconf'].numpy().astype(np.float32)
            fn = args.out / f'{ds}-{idx:02d}.npz'
            np.savez_compressed(fn, uv0=uv0, uv1=uv1, conf=conf, depth_source=np.array(args.depth_source), render=np.array(args.render),
                                seconds=np.array([dt]), pair=np.array(pair.key, dtype='<U128'),
                                rgb_size=np.array(src.shape[:2]), dpt_size=np.array(tgt.shape[:2]))
            rows.append(dict(pair=list(pair.key), dataset=ds, n=len(conf), seconds=dt))
            if args.limit and len(rows) >= args.limit:
                (args.out / 'run.json').write_text(json.dumps(dict(
                    split=args.split, model=args.model, img_resize=args.img_resize,
                    match_threshold=args.match_threshold, rows=rows), indent=1) + '\n')
                return
            print('%-8s %-28s n %5d %.2fs' % (ds, str(pair.key), len(conf), dt), flush=True)
    (args.out / 'run.json').write_text(json.dumps(dict(
        split=args.split, model=args.model, img_resize=args.img_resize,
        match_threshold=args.match_threshold, rows=rows), indent=1) + '\n')


if __name__ == '__main__':
    main()
