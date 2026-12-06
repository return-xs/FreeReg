"""Frozen BUFFER-X Mini-SpinNet descriptor extraction for the FreeReg diagnostic.

Design notes
------------
- The official BUFFER-X model code is vendored under ``bufferx_src/`` (commit
  07dd9be5a58c9c02213584535592766c9023cebc). We do not re-implement the network.
- Only the CUDA extensions (``pointnet2_ops``, ``knn_cuda``) and
  ``torch_batch_svd``/``kornia`` are replaced with torch equivalents.
- The official ``select_patches`` shuffles points with ``np.random.choice``.
  We replace it with a deterministic local RNG so the same input gives the
  same descriptor. This is a documented adaptation, not an algorithmic change.
- Voxel size and radius are estimated once from the denser cloud and shared by
  source and target, matching ``utils/tools.py`` and ``models/BUFFERX.py``.

This module is inference-only: no training, no parameter updates.
"""
from __future__ import annotations

import hashlib
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "bufferx_src"
WEIGHTS = {
    "3dmatch": Path("/home/data/return/paper_exam/BUFFER-X/snapshot/threedmatch/Desc/best.pth"),
    "kitti": Path("/home/data/return/paper_exam/BUFFER-X/snapshot/kitti/Desc/best.pth"),
}
EXPECTED_SHA256 = {
    "3dmatch": "daf910b6e2a79c4346a6ef8eeb18b56ffc15b552cc82af091b8b6c0a18116eef",
    "kitti": "663e3c607a65632514a8c32c1752202a4dc92f6da48105721fc6014b5b1087d7",
}

PATCH_CFG = SimpleNamespace(patch=SimpleNamespace(
    num_points_per_patch=512,
    rad_n=3,
    azi_n=20,
    ele_n=7,
    delta=0.8,
    voxel_sample=10,
    # official indoor/outdoor configs share these thresholds
    num_scales=3,
    search_radius_thresholds=[5, 2, 0.5],
    num_points_radius_estimate=2000,
))


# ---------------------------------------------------------------------------
# CUDA-extension shims (torch equivalents, memory-order semantics)
# ---------------------------------------------------------------------------
def _ball_query(radius, nsample, xyz, new_xyz):
    """PointNet2 ball_query semantics.

    Strict ``dist^2 < radius^2``; first ``nsample`` points in memory order.
    When a query has at least one neighbor, the unused slots repeat its first
    valid index. Only a query with zero neighbors keeps index 0.
    """
    d2 = torch.cdist(new_xyz, xyz) ** 2
    b, s, n = d2.shape
    mask = d2 < radius * radius
    ar = torch.arange(n, device=xyz.device)[None, None, :].expand(b, s, n)
    idx = torch.where(mask, ar, torch.full_like(ar, n))
    idx = torch.sort(idx, dim=2).values[:, :, :nsample]
    if idx.shape[2] < nsample:
        pad = torch.zeros(b, s, nsample - idx.shape[2], dtype=idx.dtype, device=idx.device)
        idx = torch.cat([idx, pad], dim=2)
    idx = torch.where(idx >= n, torch.zeros_like(idx), idx)
    first = idx[:, :, 0:1]
    pos = torch.arange(nsample, device=xyz.device)[None, None, :]
    count = mask.sum(dim=2)
    idx = torch.where(pos < count[:, :, None], idx, first)
    return idx.long()


def _grouping(features, idx):
    b, c, n = features.shape
    s, k = idx.shape[1], idx.shape[2]
    flat = idx.reshape(b, -1)
    out = torch.gather(features, 2, flat[:, None, :].expand(b, c, s * k))
    return out.reshape(b, c, s, k)


def _gather(features, idx):
    b, c, _ = features.shape
    return torch.gather(features, 2, idx[:, None, :].expand(b, c, idx.shape[1]))


def _fps(xyz, npoint):
    b, n, _ = xyz.shape
    device = xyz.device
    idx = torch.zeros(b, npoint, dtype=torch.long, device=device)
    dist = torch.full((b, n), 1e10, device=device)
    farthest = torch.zeros(b, dtype=torch.long, device=device)
    batch = torch.arange(b, device=device)
    for i in range(npoint):
        idx[:, i] = farthest
        centroid = xyz[batch, farthest].unsqueeze(1)
        d = ((xyz - centroid) ** 2).sum(2)
        dist = torch.minimum(dist, d)
        farthest = dist.argmax(1)
    return idx


def _install_shims():
    if "pointnet2_ops" not in sys.modules:
        p2 = types.ModuleType("pointnet2_ops")
        p2u = types.ModuleType("pointnet2_ops.pointnet2_utils")
        p2u.ball_query = _ball_query
        p2u.grouping_operation = _grouping
        p2u.gather_operation = _gather
        p2u.furthest_point_sample = _fps
        p2.pointnet2_utils = p2u
        sys.modules["pointnet2_ops"] = p2
        sys.modules["pointnet2_ops.pointnet2_utils"] = p2u

    if "knn_cuda" not in sys.modules:
        kn = types.ModuleType("knn_cuda")

        class KNN:  # unused in the descriptor-only path
            def __init__(self, *a, **k):
                pass

        kn.KNN = KNN
        sys.modules["knn_cuda"] = kn

    if "torch_batch_svd" not in sys.modules:
        tbs = types.ModuleType("torch_batch_svd")
        tbs.svd = lambda a: torch.linalg.svd(a)
        sys.modules["torch_batch_svd"] = tbs

    if "kornia" not in sys.modules:
        kor = types.ModuleType("kornia")
        geo = types.ModuleType("kornia.geometry")
        conv = types.ModuleType("kornia.geometry.conversions")

        def axis_angle_to_rotation_matrix(angles):
            theta = torch.linalg.norm(angles, dim=-1, keepdim=True).clamp(min=1e-8)
            axis = angles / theta
            x, y, z = axis.unbind(-1)
            zero = torch.zeros_like(x)
            K = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], dim=-1).reshape(
                *axis.shape[:-1], 3, 3)
            eye = torch.eye(3, device=angles.device).expand_as(K)
            return eye + torch.sin(theta)[..., None] * K + (
                1 - torch.cos(theta))[..., None] * (K @ K)

        conv.axis_angle_to_rotation_matrix = axis_angle_to_rotation_matrix
        geo.conversions = conv
        kor.geometry = geo
        sys.modules["kornia"] = kor
        sys.modules["kornia.geometry"] = geo
        sys.modules["kornia.geometry.conversions"] = conv


def _deterministic_select_patches(self, pts, refer_pts, vicinity, patch_sample=1024):
    """Official select_patches with a fixed local RNG instead of np.random.choice."""
    b, n, c = pts.shape
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))
    from pointnet2_ops import pointnet2_utils as pnt2

    rng = np.random.default_rng(0)
    index = torch.from_numpy(rng.permutation(n)).to(pts.device)
    pts = pts[:, index]
    group_idx = pnt2.ball_query(vicinity, patch_sample, pts, refer_pts)
    pts_trans = pts.transpose(1, 2).contiguous()
    new_points = pnt2.grouping_operation(pts_trans, group_idx).permute([0, 2, 3, 1])
    mask = group_idx[:, :, 0].unsqueeze(2).repeat(1, 1, patch_sample)
    mask = (group_idx == mask).float()
    mask[:, :, 0] = 0
    mask[:, :, patch_sample - 1] = 1
    mask = mask.unsqueeze(3).repeat([1, 1, 1, c])
    center = refer_pts.unsqueeze(2).repeat([1, 1, patch_sample, 1])
    return new_points * (1 - mask) + center * mask


# ---------------------------------------------------------------------------
# Geometry helpers (official formulas)
# ---------------------------------------------------------------------------
def _pca(pts):
    sample = pts
    if len(pts) > 10:
        rng = np.random.default_rng(0)
        sample = pts[rng.choice(len(pts), size=max(1, len(pts) // 10), replace=False)]
    cov = np.cov(sample.T)
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]
    return evals, evecs


def estimate_shared_voxel(src_pts: np.ndarray, tgt_pts: np.ndarray) -> float:
    """Sphericity-based voxel size from the denser cloud (official formula)."""
    ref = src_pts if len(src_pts) > len(tgt_pts) else tgt_pts
    evals, evecs = _pca(ref)
    sphericity = float(evals[2] / evals[0])  # lambda_min / lambda_max
    z = ref @ evecs[:, 2]
    z_range = float(z.max() - z.min())
    alpha = 1.0 if sphericity < 0.05 else 1.5
    return max(float(np.sqrt(max(z_range, 0.0)) / 100.0 * alpha), 0.001)


def voxel_downsample(pts: np.ndarray, voxel: float) -> np.ndarray:
    import open3d as o3d

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.asarray(pts, np.float64))
    down = pcd.voxel_down_sample(float(voxel))
    return np.asarray(down.points, np.float32)


def estimate_shared_radius(src_pts: np.ndarray, tgt_pts: np.ndarray,
                           source_is_denser: bool | None = None,
                           threshold: float = 2.0, device: str = "cuda") -> dict:
    """Density-aware radius, shared by source and target (official search)."""
    if source_is_denser is None:
        source_is_denser = len(src_pts) >= len(tgt_pts)
    pts = src_pts if source_is_denser else tgt_pts
    key_idx = _fps(torch.from_numpy(pts[None].astype(np.float32)).to(device),
                   min(PATCH_CFG.patch.num_points_radius_estimate, len(pts)))
    kpts = pts[key_idx[0].cpu().numpy()]
    p = torch.from_numpy(pts.astype(np.float32)).to(device)
    k = torch.from_numpy(kpts.astype(np.float32)).to(device)
    d2 = torch.cdist(k, p) ** 2
    d2 = d2[d2 <= 25.0]  # max_r = 5.0 m, official
    total = float(len(pts) * len(kpts))
    lo, hi = 0.0, 5.0
    r = 0.0
    while hi - lo > 1e-3:
        r = (lo + hi) / 2.0
        pct = float((d2 < r * r).sum().item()) / total * 100.0
        if pct < threshold - 0.01:
            lo = r
        elif pct > threshold + 0.01:
            hi = r
        else:
            break
    return {"radius": round(float(r), 2), "threshold": threshold,
            "n_ref": int(len(pts)), "n_kpts": int(len(kpts)),
            "capped": bool(r >= 4.999)}


# ---------------------------------------------------------------------------
# Descriptor model
# ---------------------------------------------------------------------------
class BufferXDescriptor:
    def __init__(self, weight: str = "3dmatch", device: str = "cuda"):
        _install_shims()
        if str(SRC) not in sys.path:
            sys.path.insert(0, str(SRC))
        from experiments.freereg_bufferx.bufferx_src.models.patch_embedder import MiniSpinNet

        path = WEIGHTS[weight]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != EXPECTED_SHA256[weight]:
            raise ValueError(f"weight hash mismatch for {weight}: {digest}")
        self.weight = weight
        self.path = path
        self.sha256 = digest
        self.device = device
        self.model = MiniSpinNet(PATCH_CFG)
        state = torch.load(path, map_location="cpu")
        desc = {k[len("Desc."):]: v for k, v in state.items() if k.startswith("Desc.")}
        missing, unexpected = self.model.load_state_dict(desc, strict=False)
        if missing or unexpected:
            raise ValueError(f"state_dict mismatch: missing={missing} unexpected={unexpected}")
        self.model.select_patches = types.MethodType(_deterministic_select_patches, self.model)
        self.model = self.model.to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def describe(self, pts: np.ndarray, kpts: np.ndarray, radius: float) -> np.ndarray:
        p = torch.from_numpy(np.asarray(pts, np.float32)[None]).to(self.device)
        k = torch.from_numpy(np.asarray(kpts, np.float32)[None]).to(self.device)
        out = self.model(p, k, float(radius), False)
        desc = out["desc"]
        if not torch.isfinite(desc).all():
            raise ValueError("non-finite BUFFER-X descriptor")
        return desc.detach().cpu().numpy().astype(np.float32)
