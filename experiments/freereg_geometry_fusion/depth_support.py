"""Read FreeReg's existing depth-window criterion at the query keypoints."""
import numpy as np
import torch


def rgb_geometry_valid(item, projection, rule):
    """Return a boolean support mask, or a fractional weight for soft_edge."""
    original = item['rgb_gf_valid']
    if rule == 'distance' or not projection.filter_edge:
        return original
    if rule not in ('edge', 'soft_edge'):
        raise ValueError(f'Unknown geometry support rule: {rule}')
    depth = np.load(item['zoe_fn'], allow_pickle=False)
    keypoints = item['rgb_kpts_uv']
    radius = projection.win_length
    span = np.full(len(keypoints), np.inf, dtype=np.float32)
    # Match proj_depth: asymmetric [-radius, radius) window, clipped at
    # bottom/right; top/left before radius were not visited by the original.
    for i, (u, v) in enumerate(keypoints):
        if u >= radius and v >= radius:
            window = depth[v-radius:v+radius, u-radius:u+radius]
            span[i] = window.max() - window.min()
    threshold = projection.max_range_inwin
    if rule == 'edge':
        return original & torch.from_numpy(span < threshold)
    factor = threshold / np.maximum(span, threshold)
    factor[~np.isfinite(factor)] = 0
    return original * torch.from_numpy(factor)
