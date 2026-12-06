"""Same-frame monocular vs measured depth ratio.

No rendering and no pose: for sampled frames, divide the monocular depth map by
the measured sparse depth at valid pixels and report the median ratio per depth
bin. A flat ratio means only a global scale offset; a declining ratio means a
depth-dependent bias.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from config import gen_config

ROOT = Path(__file__).resolve().parents[2]
BINS = [0, 5, 10, 20, 40, 80]
GROUPS = {
    'kitti': ('output/matchanything/three_expert_rows_disp.json', ['kitti']),
    'odom': ('output/matchanything/three_expert_rows_kitti_odom2_disp.json',
             ['kitti_odom00', 'kitti_odom05', 'kitti_odom07']),
    'scannet': ('output/matchanything/three_expert_rows_disp.json', ['scannet']),
    '3d': ('output/matchanything/three_expert_rows_3d_disp.json', ['3dmatch']),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--group', choices=list(GROUPS), required=True)
    ap.add_argument('--limit', type=int, default=60)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    rows_path, dss = GROUPS[args.group]
    rows = [r for r in json.load(open(ROOT / rows_path)) if r['ds'] in dss]
    scales = {ds: gen_config(str(ROOT / 'config' / (ds + '.yaml'))).meta.dpt_scale
              for ds in dss}
    acc = {i: [] for i in range(len(BINS) - 1)}
    seen = set()
    for r in rows:
        ds, scene, q, t = r['key'].split('|')
        if scene in seen:
            continue
        seen.add(scene)
        feat = ROOT / f'output/freereg_da3/strict-full-{ds}' / scene / 'feat' / (q + '.feat.pth')
        if not feat.is_file():
            continue
        it = torch.load(feat, map_location='cpu')
        zs = np.load(it['zoe_fn']).astype(np.float64)
        d = np.array(Image.open(it['dpt_fn'].replace('.dense.depth.png', '.depth.png')),
                     dtype=np.float64) / scales[ds]
        h, w = d.shape
        if zs.shape != d.shape:
            zs = np.array(Image.fromarray(zs.astype(np.float32)).resize((w, h), Image.BILINEAR),
                          dtype=np.float64)
        m = (d > 0.5) & (d < 80) & (zs > 0)
        if m.sum() < 100:
            continue
        ratio, dep = zs[m] / d[m], d[m]
        for i in range(len(BINS) - 1):
            mm = (dep >= BINS[i]) & (dep < BINS[i + 1])
            if mm.sum() >= 20:
                acc[i].append(float(np.median(ratio[mm])))
        if len(seen) >= args.limit:
            break
    out = {f'{BINS[i]}-{BINS[i+1]}': dict(
        n=len(acc[i]), med=float(np.median(acc[i])) if acc[i] else None)
        for i in range(len(BINS) - 1)}
    (ROOT / args.out).write_text(json.dumps(dict(group=args.group, frames=len(seen), bins=out),
                                            indent=1) + '\n')
    print(json.dumps(out))


if __name__ == '__main__':
    main()
