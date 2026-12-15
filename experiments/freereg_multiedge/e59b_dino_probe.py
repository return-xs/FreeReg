"""DINOv2 feature-boundary probe (reviewer's zero-download gate before DIFT).

Compares, at matched pixel budgets and TOL=4:
  d3d            DA3 depth discontinuity (the strongest single image channel)
  featd          DINOv2 patch-token boundary
  mean(d3d,featd)
Gate (reviewer): mean must beat d3d by >= 0.03 recall at 1 % in >= 3/5 scenes.
"""
import sys

import cv2
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, '.')
from experiments.freereg_multiedge.channels import _grad_mag, _norm  # noqa: E402
from experiments.freereg_multiedge.common import load_pair  # noqa: E402
from experiments.freereg_multiedge.e56_pr import ref_mask, top_n_mask  # noqa: E402
from experiments.freereg_multiedge.reference import build_reference  # noqa: E402

B = [0.005, 0.01, 0.02]
TOL = 4


def d3d_map(P):
    ld = np.log(np.maximum(P['da3'], 1e-3))
    return _norm(_grad_mag(cv2.GaussianBlur(ld, (0, 0), 1.5)))


def featd_map(pi):
    a = np.load('experiments/freereg_multiedge/featgrad_dino/%d.npy' % pi)
    return _norm(cv2.GaussianBlur(a, (0, 0), 1.5))


def recall(M, m, H, W, b):
    D = top_n_mask(M, int(b * H * W))
    den = ndi.distance_transform_edt(~D)
    return float((den[m] <= TOL).mean())


def z(m):
    s = max(float(np.percentile(m, 95)), 1e-6)
    return m / s


rows = []
for pi in range(7):
    P = load_pair(pi)
    H, W = P['image'].shape[:2]
    ref = build_reference(P)
    m = ref_mask(ref, H, W)
    if m.sum() < 20:
        continue
    d3 = d3d_map(P)
    fd = featd_map(pi)
    fu = 0.5 * z(d3) + 0.5 * z(fd)
    r = dict(pair=pi,
             d3d=[recall(d3, m, H, W, b) for b in B],
             featd=[recall(fd, m, H, W, b) for b in B],
             fuse=[recall(fu, m, H, W, b) for b in B])
    rows.append(r)
    print('pair %d  d3d %s | featd %s | mean %s' % (
        pi, ' '.join('%.3f' % v for v in r['d3d']),
        ' '.join('%.3f' % v for v in r['featd']),
        ' '.join('%.3f' % v for v in r['fuse'])), flush=True)

if rows:
    import numpy as np
    for k in ('d3d', 'featd', 'fuse'):
        print('mean %-5s %s' % (k, ' '.join('%.3f' % v for v in
                                           np.mean([r[k] for r in rows], 0))))
    gains = [r['fuse'][1] - r['d3d'][1] for r in rows]
    print('1%% gain of mean over d3d per pair:', ' '.join('%+.3f' % g for g in gains))
    print('>=0.03 in %d/%d scenes' % (sum(g >= 0.03 for g in gains), len(gains)))
