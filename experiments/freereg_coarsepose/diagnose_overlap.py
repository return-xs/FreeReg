"""Offline GT-only overlap diagnostic (NEVER imported by inference code).

Projects source frame depth (DA3 and, separately, source GT depth) into the
target dense depth using GT pose, reporting the fraction of valid source pixels
whose projected depth agrees with target dense depth within 0.2 m.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image
ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_arch import data_io
from experiments.freereg_edgepx import dense_points as DP
from experiments.freereg_coarsepose.eval_coarsepose import load_gt


def project_overlap(D, Ks, Dt, Kt, T, stride=2, max_diff=0.2):
    ys, xs = np.nonzero((D[::stride, ::stride] > 0.05) & (D[::stride, ::stride] < 12))
    ys = ys * stride; xs = xs * stride
    if len(ys) == 0:
        return 0.0, 0
    z = D[ys, xs].astype(float)
    Ps = np.stack([(xs - Ks[0, 2]) / Ks[0, 0] * z,
                   (ys - Ks[1, 2]) / Ks[1, 1] * z, z], 1)
    Pt = Ps @ T[:3, :3].T + T[:3, 3]
    u = Pt[:, 0] / np.maximum(Pt[:, 2], 1e-6) * Kt[0, 0] + Kt[0, 2]
    v = Pt[:, 1] / np.maximum(Pt[:, 2], 1e-6) * Kt[1, 1] + Kt[1, 2]
    H, W = Dt.shape
    ok = (Pt[:, 2] > 0.05) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    ui = np.clip(u.astype(int), 0, W - 1); vi = np.clip(v.astype(int), 0, H - 1)
    zt = Dt[vi, ui]
    inl = ok & (zt > 0.05) & (np.abs(zt - Pt[:, 2]) < max_diff)
    return float(inl.mean()), int(len(z))


def main():
    out = {}
    for split in ('dev24', 'test24'):
        man = json.load(open(ROOT / f'output/freereg_arch/manifests/scannet_{split}.json'))
        rows = []
        for row in man['pairs']:
            assets = data_io.load_pair_assets(row, view_ns='coarse')
            T_gt, gs, gt_, Ks, Kt = load_gt(row)
            Dt, vt = DP.load_dense_depth(ROOT / 'data/scannet' / row['scene'] / 'query' / f"{row['tgt']}.dense.depth.png")
            Ds = assets['Ds']
            ov_da3, _ = project_overlap(Ds, assets['Ks'], Dt, Kt, T_gt)
            ov_sgt, _ = project_overlap(gs, Ks, Dt, Kt, T_gt)
            rows.append(dict(pair_id=row['pair_id'], overlap_da3=ov_da3, overlap_source_gt=ov_sgt))
            print(f"{split} {row['pair_id']:24s} DA3 {ov_da3:.3f} sourceGT {ov_sgt:.3f}")
        out[split] = rows
    p = ROOT / 'output/freereg_coarsepose/thresholdfree/overlap_diag.json'
    p.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(p, 'w'), indent=1)
    print('saved', p)


if __name__ == '__main__':
    main()
