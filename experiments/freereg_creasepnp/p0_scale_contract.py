"""P0: source monocular-depth scale contract.

Checks whether the SOURCE structural-edge path used by the C arm is invariant
to D -> cD:
  - proto_planes.segment_planes uses a relative threshold (thr_rel * median z),
    so planes / labels should be invariant up to permutation.
  - structedge.structural_edges also passes absolute planarity/dz thresholds;
    this script reports whether that path changes, which is why the C arm uses
    only the label-boundary path for creases.

No GT, no annotations.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
import proto_planes as PP  # noqa: E402
from experiments.freereg_multiedge import structedge as SE  # noqa: E402

OUT = Path('output/freereg_creasepnp')
OUT.mkdir(parents=True, exist_ok=True)


def labels_and_boundary(D, K):
    planes, fl = PP.segment_planes(D, K, iters=800, min_frac=0.008, max_planes=10)
    H, W = D.shape
    L = np.full((H, W), -1, np.int32)
    valid = (D > 0) & np.isfinite(D)
    pix = np.argwhere(valid)
    for j, p in enumerate(planes):
        sel = pix[p['inl']]
        L[sel[:, 0], sel[:, 1]] = j
    bd = 0
    for dy, dx in ((0, 1), (1, 0)):
        a = L[:H - dy, :W - dx]
        b = L[dy:, dx:]
        bd += int(((a >= 0) & (b >= 0) & (a != b)).sum())
    return dict(n_planes=len(planes), n_labeled=int((L >= 0).sum()), boundary_px=bd)


def run_pair(zp, K, name):
    D = np.load(zp).astype(np.float32)
    D[~np.isfinite(D) | (D <= 0)] = 0
    out = dict(pair=name)
    for c in (1.0, 0.5, 2.0):
        Dc = D * c
        out[f'labels_c{c}'] = labels_and_boundary(Dc, K)
        try:
            E = SE.structural_edges(dict(da3=Dc, K=K), ang_thr=15.0,
                                    planarity_max=0.02, max_dz=0.10, win=25, step=10)
            out[f'structedge_c{c}'] = dict(skeleton_px=int(E['skeleton'].sum()))
        except Exception as e:  # noqa: BLE001
            out[f'structedge_c{c}'] = dict(error=repr(e))
    # invariance under permutation: plane count, labeled pixels, boundary count
    l1 = out['labels_c1.0']
    out['label_invariant'] = bool(
        out['labels_c0.5']['n_planes'] == l1['n_planes'] == out['labels_c2.0']['n_planes'] and
        abs(out['labels_c0.5']['boundary_px'] - l1['boundary_px']) / max(l1['boundary_px'], 1) < 0.05 and
        abs(out['labels_c2.0']['boundary_px'] - l1['boundary_px']) / max(l1['boundary_px'], 1) < 0.05)
    return out


def main():
    jobs = [
        ('data/scannet/scene0578_01/eval/query/0.depth.gen.npy',
         np.array([[1163.45, 0, 635.626], [0, 1164.79, 481.600], [0, 0, 1]]), 'scannet/0578_01/0'),
        ('data/3dmatch/7-scenes-redkitchen/eval/query/0.depth.gen.npy',
         np.array([[585, 0, 320], [0, 585, 240], [0, 0, 1]]), '3dmatch/redkitchen/0'),
        ('data/kitti_dc/2011_09_26_drive_0005_sync/eval/query/0.depth.gen.npy',
         np.array([[721.5377, 0, 609.5593], [0, 721.5377, 22.8540], [0, 0, 1]]), 'kitti/0005/0'),
    ]
    rows = []
    for zp, K, name in jobs:
        if not Path(zp).exists():
            print('missing', zp, flush=True)
            continue
        r = run_pair(zp, K.astype(float), name)
        rows.append(r)
        print(json.dumps(r), flush=True)
    json.dump(rows, open(OUT / 'p0_scale_contract.json', 'w'), indent=1)
    print('saved', OUT / 'p0_scale_contract.json')


if __name__ == '__main__':
    main()
