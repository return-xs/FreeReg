"""Run frozen Utonia on exported pilot pairs and save keypoint features.

Py3.11 / return-unicorrn environment. One model load, all pairs.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

UTONIA_ROOT = Path('/home/data/return/paper_exam/Utonia')
sys.path.insert(0, str(UTONIA_ROOT))
import utonia  # noqa: E402


def build_transform(scale, grid_size):
    return utonia.transform.Compose([
        dict(type='RandomScale', scale=[scale, scale]),
        dict(type='CenterShift', apply_z=True),
        dict(type='GridSample', grid_size=grid_size, hash_type='fnv',
             mode='train', return_grid_coord=True, return_inverse=True),
        dict(type='NormalizeColor'),
        dict(type='ToTensor'),
        dict(type='Collect', keys=('coord', 'grid_coord', 'color', 'inverse'),
             feat_keys=('coord', 'color', 'normal')),
    ])


def upcast(point):
    # official quantitative protocol: concatenate all four encoder levels (486 dims for tiny)
    for _ in range(4):
        if 'pooling_parent' not in point.keys():
            break
        parent = point.pop('pooling_parent')
        inv = point.pop('pooling_inverse')
        parent.feat = torch.cat([parent.feat, point.feat[inv]], dim=-1)
        point = parent
    while 'pooling_parent' in point.keys():
        parent = point.pop('pooling_parent')
        inv = point.pop('pooling_inverse')
        parent.feat = point.feat[inv]
        point = parent
    return point


@torch.inference_mode()
def cloud_feat(model, transform, coord, color, normal, device, const_color=False):
    d = dict(coord=coord.astype(np.float32),
             color=((np.zeros_like(coord) if const_color else color) * 255.0).astype(np.float32),
             normal=normal.astype(np.float32))
    np.random.seed(12345)
    torch.manual_seed(12345)
    d = transform(d)
    point = utonia.data.collate_fn([d])
    for k in list(point.keys()):
        if isinstance(point[k], torch.Tensor):
            point[k] = point[k].to(device, non_blocking=True)
    point = model(point)
    point = upcast(point)
    feat = point.feat.float().cpu().numpy()
    inv = point.inverse.long().cpu().numpy()
    return feat, inv


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--pairs-dir', default='output/freereg_utonia/pairs')
    ap.add_argument('--out', default='output/freereg_utonia/utonia_tiny')
    ap.add_argument('--ckpt', default=str(UTONIA_ROOT / 'ckpt' / 'utonia_tiny.pth'))
    ap.add_argument('--scale', type=float, default=0.5)
    ap.add_argument('--grid-size', type=float, default=0.01)
    ap.add_argument('--device', default='cuda:2')
    ap.add_argument('--random-init', action='store_true')
    ap.add_argument('--const-color', action='store_true')
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    model = utonia.load(args.ckpt).to(device).eval()
    if args.random_init:
        torch.manual_seed(12345)
        model.apply(lambda m: m.reset_parameters() if hasattr(m, 'reset_parameters') else None)
        out = out.parent / (out.name + '_random')
        out.mkdir(parents=True, exist_ok=True)
    if args.const_color:
        out = out.parent / (out.name + '_nocolor')
        out.mkdir(parents=True, exist_ok=True)
    transform = build_transform(args.scale, args.grid_size)

    files = sorted(Path(args.pairs_dir).glob('*.npz'))
    if args.limit:
        files = files[:args.limit]
    for fn in files:
        d = np.load(fn, allow_pickle=True)
        rec = {}
        for side in ('s', 't'):
            coord = d[f'coord_{side}']
            col = d[f'col_{side}']
            nor = d[f'nor_{side}']
            feat, inv = cloud_feat(model, transform, coord, col, nor, device, args.const_color)
            kp = d['si' if side == 's' else 'ti']
            valid = kp >= 0
            row = np.zeros((len(kp), feat.shape[1]), np.float32)
            row[valid] = feat[inv[kp[valid]]]
            rec[f'f{side}'] = row
            rec[f'valid_{side}'] = valid
            print(fn.name, side, 'cloud', len(coord), 'grid', len(feat),
                  'feat', feat.shape, 'valid kp', int(valid.sum()), flush=True)
        np.savez_compressed(out / fn.name, fs=rec['fs'], ft=rec['ft'],
                            valid_s=rec['valid_s'], valid_t=rec['valid_t'],
                            key=d['key'], gt=d['gt'])
    print('done', len(files), '->', out)


if __name__ == '__main__':
    main()
