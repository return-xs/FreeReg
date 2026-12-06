"""Keep MatchAnything correspondences that agree across two target images.

The two target images are both derived from the same target point cloud:
  A: the measured depth rendered as grayscale (no target RGB)
  B: a ControlNet image generated from that measured depth
A match is kept only if the other target image produces a match with the same
source pixel and the same target pixel (within a small radius).  Hallucinated
textures tend to disagree; geometrically supported matches survive.
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def agree(za, zb, r_src=3.0, r_tgt=3.0):
    ua0, ua1, ca = za['uv0'].astype(np.float64), za['uv1'].astype(np.float64), za['conf']
    ub0, ub1, cb = zb['uv0'].astype(np.float64), zb['uv1'].astype(np.float64), zb['conf']
    if len(ua0) == 0 or len(ub0) == 0:
        k = np.zeros(0, int)
        return ua0[k], ua1[k], ca[k]
    tree = cKDTree(ub0)
    dist, idx = tree.query(ua0, k=1)
    ok = dist <= r_src
    ok &= np.linalg.norm(ua1 - ub1[idx], axis=1) <= r_tgt
    keep = np.where(ok)[0]
    conf = np.minimum(ca[keep], cb[idx[keep]])
    # average the target pixel over the two agreeing views
    uv1 = 0.5 * (ua1[keep] + ub1[idx[keep]])
    return ua0[keep], uv1, conf


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--a', type=Path, required=True)
    ap.add_argument('--b', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--r-src', type=float, default=3.0)
    ap.add_argument('--r-tgt', type=float, default=3.0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    files = sorted(args.a.glob('*.npz'))
    for f in files:
        g = args.b / f.name
        if not g.is_file():
            raise FileNotFoundError(g)
        za, zb = np.load(f), np.load(g)
        uv0, uv1, conf = agree(za, zb, args.r_src, args.r_tgt)
        np.savez_compressed(args.out / f.name, uv0=uv0.astype(np.float32),
                            uv1=uv1.astype(np.float32), conf=conf.astype(np.float32),
                            pair=za['pair'], source=np.array(['consensus']))
        print(f.name, len(za['conf']), len(zb['conf']), '->', len(conf), flush=True)


if __name__ == '__main__':
    main()
