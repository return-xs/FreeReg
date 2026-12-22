"""Single D1-D3 structural field core used by all SwapView representations.

Training-free; no GT; no thresholds.  D1 local continuous features ->
D2 probabilistic plane mixture -> D3 continuous edge score.  Downstream
representations decide point sampling, coordinate source, hole filling,
normalization and weights; this module only defines the shared D1-D3 meaning.
"""
from __future__ import annotations
import numpy as np
from experiments.freereg_coarsepose import thresholdfree_features as TF

D1D3_IMPL = 'd1d3_core.local_features+plane_mixture+continuous_edge_field_v1'


def compute_d1_d3_fields(D, K, stride=4):
    """Return (feat, raw_edge_score) from the single frozen D1-D3 implementation.

    D : depth map (holes = 0/invalid), float32 CAS-compatible.
    feat : TF.local_features output on coarse grid stride.
    raw_edge_score : continuous D3 edge score on the same coarse grid (no conf,
        no max normalization, no fill).
    """
    D = np.asarray(D, np.float32)
    feat = TF.local_features(D, K, stride=int(stride))
    mix = TF.plane_mixture(feat, k_max=6)
    edge = np.asarray(TF.continuous_edge_field(feat, mix)['edge_score'], np.float64)
    return feat, edge
