"""The complete inference graph: frozen features -> associations -> one metric pose."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch

from .features import DEFAULT_MIDAS, FeatureConfig, FrozenFeatures
from .matching import MatchConfig
from .fine_match import FineConfig
from .guard import GuardConfig, match
from .pose import PoseConfig, solve_pose


@dataclass
class Result:
    transform: object
    uv: np.ndarray
    point_ids: np.ndarray
    cosine: np.ndarray
    margin: np.ndarray
    region_score: np.ndarray
    branch: str
    diagnostics: dict
    seconds: dict
    geometry_score: np.ndarray
    diffusion_score: np.ndarray
    evidence: np.ndarray
    provenance: dict

    def save(self, path):
        np.savez_compressed(path, transform=self.transform if self.transform is not None else np.empty((0, 4, 4)),
                            uv=self.uv, point_ids=self.point_ids, cosine=self.cosine, margin=self.margin,
                            region_score=self.region_score, branch=self.branch, reason=self.diagnostics['reason'],
                            geometry_score=self.geometry_score, diffusion_score=self.diffusion_score,
                            evidence=self.evidence, **self.provenance)


class FreeRegAnchor:
    def __init__(self, cfg, features=FeatureConfig(), matching=MatchConfig(), pose=PoseConfig(),
                 device='cuda', midas_path=DEFAULT_MIDAS, clip_dir=None, fine=FineConfig(), guard=GuardConfig()):
        self.encoder = FrozenFeatures(cfg, features, device, midas_path, clip_dir)
        self.matching, self.pose, self.device = matching, pose, torch.device(device)
        self.fine, self.guard, self.dataset_cfg = fine, guard, cfg

    def _time(self):
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        return perf_counter()

    @torch.no_grad()
    def infer(self, rgb, K, xyz, native_depth=None, native_ids=None):
        rgb, K, xyz = np.asarray(rgb), np.asarray(K, dtype=np.float64), np.asarray(xyz, dtype=np.float32)
        if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8 or min(rgb.shape[:2]) < 2:
            raise ValueError('RGB must be a nonempty HxWx3 uint8 array')
        if K.shape != (3, 3) or not np.isfinite(K).all() or abs(np.linalg.det(K)) < 1e-9:
            raise ValueError('Camera intrinsics must be a finite invertible 3x3 matrix')
        if xyz.ndim != 2 or xyz.shape[1] != 3:
            raise ValueError('Point cloud must be an Nx3 metric array')
        if (native_depth is None) != (native_ids is None):
            raise ValueError('Native depth and index map must be supplied together')
        if native_depth is not None and (native_depth.ndim != 2 or native_ids.shape != native_depth.shape
                                         or native_ids.dtype.kind not in 'iu'):
            raise ValueError('Native depth and integer index map must have the same HxW shape')
        start = self._time()
        if native_ids is not None:
            if (native_ids < -1).any() or (native_ids >= len(xyz)).any():
                raise ValueError('Invalid native point ID')
            active = native_ids[native_ids >= 0]
            if len(active) != len(np.unique(active)):
                raise ValueError('Native pixels must map one-to-one to the original input point IDs')
        ext = self.encoder.extract(rgb, K, xyz, native_depth, native_ids)
        feat = self._time()
        matches = match(ext, native_depth, native_ids, self.matching, self.fine, self.guard,
                        self.dataset_cfg, self.device)
        matched = self._time()
        # Group-specific margins are not calibrated across evidence groups.
        # Give the solver fixed weights by evidence class, not raw score or margin.
        edges = matches.edges
        w = np.where(edges.evidence == 3, 1.0, 0.5)
        T, diagnostics = solve_pose(matches.uv, xyz[matches.ids], K, w, self.pose)
        done = self._time()
        return Result(T, matches.uv, matches.ids, edges.score, matches.margin, edges.region, ext.branch,
                      {**diagnostics, 'matching': matches.diagnostics},
                      {'features': feat-start, 'matching': matched-feat, 'pose': done-matched, 'total': done-start},
                      edges.geo, edges.diffusion, edges.evidence, matches.provenance)
