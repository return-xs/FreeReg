"""Depth-bin scale diagnostic for the render expert.

For sampled pairs, render the target cloud under the chosen pose and measure
median(z_source / z_render) in rendered-depth bins. A global-scale-only error
gives a flat ratio across bins; depth-dependent monocular bias gives a slope.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from config import gen_config
from freereg_da3.pose_fix import enable as enable_pose_fix, valid_pose
from freereg_geometry_fusion.pilot import select_pairs
from freereg_renderverify.render_score import load_cloud, project_render, zbuffer

ROOT = Path(__file__).resolve().parents[2]
BINS = [0, 5, 10, 20, 40, 80]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--group', choices=['kitti', 'odom', 'scannet', '3d'], required=True)
    ap.add_argument('--limit', type=int, default=80)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    enable_pose_fix()
    if args.group == 'kitti':
        dss = ['kitti']
        rows = [r for r in json.load(open(ROOT / 'output/matchanything/three_expert_rows_disp.json'))
                if r['ds'] == 'kitti']
        cand = json.loads((ROOT / 'output/matchanything/full_cand.json').read_text())
    elif args.group == 'odom':
        dss = ['kitti_odom00', 'kitti_odom05', 'kitti_odom07']
        rows = json.load(open(ROOT / 'output/matchanything/three_expert_rows_kitti_odom2_disp.json'))
        cand = json.loads((ROOT / 'output/matchanything/full_cand_kitti_odom2.json').read_text())
    elif args.group == '3d':
        dss = ['3dmatch']
        rows = json.load(open(ROOT / 'output/matchanything/three_expert_rows_3d_disp.json'))
        cand = json.loads((ROOT / 'output/matchanything/full_cand_3dmatch.json').read_text())
    else:
        dss = ['scannet']
        rows = [r for r in json.load(open(ROOT / 'output/matchanything/three_expert_rows_disp.json'))
                if r['ds'] == 'scannet']
        cand = json.loads((ROOT / 'output/matchanything/full_cand.json').read_text())
    cfgs, pairs = {}, {}
    for dsname in dss:
        cfg = gen_config(str(ROOT / 'config' / (dsname + '.yaml')))
        cfgs[dsname] = cfg
        for p in select_pairs(cfg, 'full'):
            pairs[f'{dsname}|{p.scene.name}|{p.query}|{p.target}'] = p
    sel = rows[::max(1, len(rows) // args.limit)][:args.limit]
    acc = {b: [] for b in range(len(BINS) - 1)}
    for r in sel:
        key = r['key']
        rec = cand.get(key)
        if not rec or not rec['candidates']:
            continue
        valid = [c for c in rec['candidates'] if valid_pose(np.asarray(c['T'], float))]
        ok = [i for i, c in enumerate(valid) if r['ok'][i]] if len(valid) == len(r['ok']) else []
        i = ok[0] if ok else 0
        if i >= len(valid):
            continue
        T = np.asarray(valid[i]['T'], float)
        p = pairs[key]
        ds = key.split('|')[0]
        cfg = cfgs[ds]
        stage = ROOT / f'output/freereg_da3/strict-full-{ds}'
        s = torch.load(stage / p.scene.name / 'feat' / (p.query + '.feat.pth'), map_location='cpu')
        t = torch.load(stage / p.scene.name / 'feat' / (p.target + '.feat.pth'), map_location='cpu')
        zs = np.load(s['zoe_fn']).astype(np.float64)
        K = np.asarray(cfg.meta.rgb_intrinsic, np.float64)
        cloud = load_cloud(t['dpt_fn'].replace('.dense.depth.png', '.depth.png'),
                           np.asarray(cfg.meta.dpt_intrinsic), cfg.meta.dpt_scale)
        g = 2
        Ks = np.array([[K[0, 0] / g, 0, K[0, 2] / g],
                       [0, K[1, 1] / g, K[1, 2] / g], [0, 0, 1.0]])
        u, zz = project_render(T, cloud, Ks)
        rend, _ = zbuffer(u, zz, Ks, zs[::g, ::g].shape)
        z = zs[::g, ::g]
        both = np.isfinite(rend) & (z > 0) & (rend > 0)
        if both.sum() < 50:
            continue
        ratio = z[both] / rend[both]
        dep = rend[both]
        for bi in range(len(BINS) - 1):
            m = (dep >= BINS[bi]) & (dep < BINS[bi + 1])
            if m.sum() >= 20:
                acc[bi].append(float(np.median(ratio[m])))
    out = {}
    for bi in range(len(BINS) - 1):
        v = acc[bi]
        out[f'{BINS[bi]}-{BINS[bi+1]}'] = dict(n=len(v),
                                              med=float(np.median(v)) if v else None,
                                              q25=float(np.percentile(v, 25)) if v else None,
                                              q75=float(np.percentile(v, 75)) if v else None)
    (ROOT / args.out).write_text(json.dumps(dict(group=args.group, pairs=len(sel), bins=out), indent=1) + '\n')
    print(json.dumps(out))


if __name__ == '__main__':
    main()
