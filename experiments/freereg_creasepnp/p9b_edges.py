"""P9b prep: cache source/target structural edges as 2D masks + target 3D points.

Source : mono depth (DA3 cache or Zoe) -> plane labels -> boundary mask.
Target : metric depth -> plane labels -> boundary mask -> backproject to 3D.
The cache is pose-independent; P9b projects the target 3D edge points at each
candidate pose and measures the distance to the source edge mask.

Run: python experiments/freereg_creasepnp/p9b_edges.py --indices 0,23 --src-depth da3
"""
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, '.')
from experiments.freereg_creasepnp import common as C  # noqa: E402

ROOT = Path('.').resolve()
OUT = ROOT / 'output/freereg_creasepnp/edges'
CACHE = ROOT / 'output/matchanything/strict_holdout_cache_roma.pkl'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--indices', default='0,23')
    ap.add_argument('--src-depth', choices=['zoe', 'da3'], default='da3')
    args = ap.parse_args()
    data = pickle.load(open(CACHE, 'rb'))['scannet']
    inds = [int(x) for x in args.indices.split(',') if x.strip()]
    OUT.mkdir(parents=True, exist_ok=True)
    for idx in inds:
        e = data[idx]
        scene, src, tgt = e['pair']
        A = C.load_assets(scene, src, tgt)
        if args.src_depth == 'da3':
            dsrc = np.load(ROOT / 'output/freereg_da3/strict-full-scannet' / scene /
                           'zoe' / f'{src}.depth.gen.npy').astype(np.float32)
            dsrc[~np.isfinite(dsrc) | (dsrc <= 0)] = 0
        else:
            dsrc = A['zoe']
        em_s, _, _, _ = C.source_edge_mask(dsrc, C.K_S, min_angle=20.0)
        Dt = A['Dt']
        em_t, _, _, _ = C.source_edge_mask(Dt, C.K_T, min_angle=20.0)
        ys, xs = np.nonzero(em_t)
        z = Dt[ys, xs]
        ok = z > 0.05
        ys, xs, z = ys[ok], xs[ok], z[ok]
        X = np.stack([(xs - C.K_T[0, 2]) / C.K_T[0, 0] * z,
                      (ys - C.K_T[1, 2]) / C.K_T[1, 1] * z, z], 1).astype(np.float32)
        p = OUT / f'{scene}_{src}_{tgt}_{args.src_depth}.npz'
        np.savez_compressed(p, em_s=em_s.astype(np.uint8), em_t=em_t.astype(np.uint8),
                            X_t=X, uv_t=np.stack([xs, ys], 1).astype(np.int32))
        print(f'{idx} {scene} {src}->{tgt}: src_edges {int(em_s.sum())}, '
              f'tgt_edges {int(em_t.sum())}, 3D {len(X)} -> {p}', flush=True)


if __name__ == '__main__':
    main()
