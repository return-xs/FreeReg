"""Quick probe: does a frozen-feature boundary map add structural edges?

Evaluates only the channels that matter, on 2 pairs, at matched budgets.
"""
import sys

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, '.')
from experiments.freereg_multiedge.channels import channel_maps  # noqa: E402
from experiments.freereg_multiedge.common import load_pair  # noqa: E402
from experiments.freereg_multiedge.e56_pr import ref_mask, top_n_mask  # noqa: E402
from experiments.freereg_multiedge.reference import build_reference  # noqa: E402

CH = ['rgb', 'd3d', 'd3n', 'feat', 'cldn', 'cld2']
B = [0.005, 0.01, 0.02]

for pi in (0, 5):
    P = load_pair(pi)
    H, W = P['image'].shape[:2]
    ref = build_reference(P)
    m = ref_mask(ref, H, W)
    M = channel_maps(P)
    print('pair', pi, flush=True)
    for c in CH:
        row = []
        for b in B:
            D = top_n_mask(M[c], int(b * H * W))
            den = ndi.distance_transform_edt(~D)
            row.append(float((den[m] <= 4).mean()))
        print('  %-5s recall@0.5/1/2%% (TOL=4): %s' % (c, ' '.join('%.3f' % v for v in row)),
              flush=True)
