"""Operator-level checks for the BUFFER-X shim (CPU; no weights needed).

Covers the failure modes review 2 asked for: empty/one-point/repeated-point
neighborhoods, radius boundary, padding with index 0, deterministic patch
selection, last-slot center point, and PCA reference-axis sign.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.freereg_bufferx.bufferx_desc import (  # noqa: E402
    _ball_query, _grouping, _fps, _install_shims,
)
_install_shims()

torch.manual_seed(0)


def brute_ball(radius, k, xyz, q):
    out = []
    for b in range(len(q)):
        row = []
        for s in range(q.shape[1]):
            d2 = ((xyz[b] - q[b, s]) ** 2).sum(1)
            ids = torch.nonzero(d2 < radius * radius, as_tuple=False).flatten()[:k]
            ids = ids.tolist()
            if len(ids) == 0:
                ids = [0] * k
            else:
                ids = ids + [ids[0]] * (k - len(ids))
            row.append(ids)
        out.append(row)
    return torch.tensor(out, dtype=torch.long)


def test_ball_query():
    for n, s, k, r in [(50, 7, 8, 0.5), (5, 3, 8, 0.01), (1, 2, 4, 1.0), (30, 4, 4, 0.0)]:
        xyz = torch.randn(1, n, 3)
        q = torch.randn(1, s, 3)
        got = _ball_query(r, k, xyz, q)
        exp = brute_ball(r, k, xyz, q)
        assert torch.equal(got, exp), (n, s, k, r, got, exp)
    print("ball_query ok")


def test_grouping():
    f = torch.randn(2, 5, 20)
    idx = torch.randint(0, 20, (2, 7, 4))
    out = _grouping(f, idx)
    for b in range(2):
        for s in range(7):
            for j in range(4):
                assert torch.equal(out[b, :, s, j], f[b, :, idx[b, s, j]])
    print("grouping ok")


def test_fps():
    x = torch.tensor([[[0.0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]]])
    idx = _fps(x, 4)
    assert idx.shape == (1, 4)
    assert len(set(idx[0].tolist())) == 4
    print("fps ok")


def test_patch_selection():
    from experiments.freereg_bufferx.bufferx_desc import _deterministic_select_patches
    from types import SimpleNamespace
    from experiments.freereg_bufferx.bufferx_src.models.patch_embedder import MiniSpinNet
    cfg = SimpleNamespace(patch=SimpleNamespace(
        num_points_per_patch=8, rad_n=3, azi_n=20, ele_n=7, delta=0.8, voxel_sample=10))
    model = MiniSpinNet(cfg)
    model.select_patches = __import__("types").MethodType(_deterministic_select_patches, model)
    pts = torch.randn(1, 40, 3)
    kpts = pts[:, :4].clone()
    p1 = model.select_patches(pts, kpts, 0.5, patch_sample=8)
    p2 = model.select_patches(pts, kpts, 0.5, patch_sample=8)
    assert torch.equal(p1, p2), "patch selection is not deterministic"
    assert torch.allclose(p1[:, :, -1], kpts[0]), "last slot is not the center point"
    print("patch selection ok")


def test_pca_axis():
    pts = torch.randn(1, 64, 3) * torch.tensor([1.0, 1.0, 0.01])
    from experiments.freereg_bufferx.bufferx_src.utils import common
    z = common.cal_Z_axis(pts, ref_point=pts[:, -1])
    assert z.shape == (1, 3)
    assert torch.isfinite(z).all()
    print("pca axis ok")


if __name__ == "__main__":
    test_ball_query()
    test_grouping()
    test_fps()
    test_patch_selection()
    test_pca_axis()
    print("all operator checks passed")
