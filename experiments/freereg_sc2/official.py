"""Wrapper around the official SC2-PCR implementation.

The official repository is expected at /home/data/return/paper_exam/SC2-PCR.
It consumes 3D-3D correspondences and returns a source->target transform.
We also return the residual of each correspondence under that transform so the
same candidate set can be re-ranked at a matched budget.
"""
import sys
from pathlib import Path

import importlib.util
import numpy as np
import torch

SC2_ROOT = Path('/home/data/return/paper_exam/SC2-PCR')
if not (SC2_ROOT / 'SC2_PCR.py').is_file():
    raise FileNotFoundError(SC2_ROOT / 'SC2_PCR.py')

# The official repo imports `utils.SE3`, but this project already has a
# different top-level `utils` package. Register the official SE3 module under
# that name before importing SC2_PCR so the shared package name does not shadow it.
if 'utils.SE3' not in sys.modules:
    spec = importlib.util.spec_from_file_location('utils.SE3', SC2_ROOT / 'utils' / 'SE3.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sys.modules['utils.SE3'] = mod
if str(SC2_ROOT) not in sys.path:
    sys.path.insert(0, str(SC2_ROOT))

from SC2_PCR import Matcher  # noqa: E402


def run_official(src_xyz, tgt_xyz, scale=1.0, inlier_threshold=0.1,
                 d_thre=0.1, ratio=0.2, iters=10):
    s = torch.from_numpy((np.asarray(src_xyz, np.float32) * float(scale)))[None]
    t = torch.from_numpy(np.asarray(tgt_xyz, np.float32))[None]
    matcher = Matcher(inlier_threshold=float(inlier_threshold), num_node='all',
                      use_mutual=True, d_thre=float(d_thre),
                      num_iterations=int(iters), ratio=float(ratio),
                      nms_radius=0.1, max_points=8000, k1=30, k2=20)
    T = matcher.SC2_PCR(s, t)[0].detach().cpu().numpy()
    with torch.no_grad():
        warped = torch.einsum('ij,nj->ni', torch.from_numpy(T[:3, :3]),
                              s[0]) + torch.from_numpy(T[:3, 3])
        dist = torch.norm(warped - t[0], dim=-1).numpy()
    return T, dist
