"""Runtime deterministic replacement for spconv SubMConv3d.

No source files are modified: the class is installed by monkeypatching
``spconv.SubMConv3d`` before the UniCorrn model is constructed.

Semantics: submanifold 3D convolution. For each input site p and kernel offset
o, add W[:, o]^T @ feat[p + o - padding] when that neighbor site exists.
Coordinates follow spconv's [batch, z, y, x] convention.

Input contract: indices must be unique (one point per voxel), as spconv requires
for submanifold conv. With duplicates, spconv's center tap maps row i to itself
while a key lookup cannot distinguish duplicates; callers must deduplicate.

Not implemented: kernel_size=1 (spconv's conv1x1 path differs from a plain 1x1
linear map), even kernels, stride/groups/dilation != 1. ``indice_key`` and
``fp32_accum`` are accepted for constructor compatibility but not used.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import spconv.pytorch as spconv


def _encode(indices, shape):
    b, z, y, x = indices.unbind(1)
    D, H, W = shape
    return (((b * D + z) * H + y) * W + x).long()


class DeterministicSubMConv3d(spconv.SparseModule):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1,
                 padding=0, dilation=1, groups=1, bias=True, subm=True,
                 output_padding=0, transposed=False, inverse=False,
                 indice_key=None, algo=None, fp32_accum=None, **kwargs):
        super().__init__()
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size,) * 3
        if isinstance(padding, int):
            padding = (padding,) * 3
        if any(k <= 1 or k % 2 == 0 for k in (kernel_size if isinstance(kernel_size, (tuple, list)) else (kernel_size,) * 3)):
            raise NotImplementedError(
                "only odd kernels >= 3 are supported (spconv's kernel_size=1 "
                "conv1x1 path does not match a plain 1x1 linear map)")
        if any(s != 1 for s in (stride if isinstance(stride, (tuple, list)) else (stride,) * 3)):
            raise NotImplementedError("stride != 1")
        if groups != 1:
            raise NotImplementedError("groups != 1")
        if any(d != 1 for d in (dilation if isinstance(dilation, (tuple, list)) else (dilation,) * 3)):
            raise NotImplementedError("dilation != 1")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = tuple(kernel_size)
        self.padding = tuple(padding)
        self.indice_key = indice_key
        shape = (out_channels, *self.kernel_size, in_channels)
        self.weight = nn.Parameter(torch.empty(shape))
        nn.init.kaiming_uniform_(self.weight.reshape(out_channels, -1), a=5 ** 0.5)
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None

    def forward(self, x: spconv.SparseConvTensor):
        feat = x.features
        idx = x.indices.long()
        shape = [int(v) for v in x.spatial_shape]
        n = feat.shape[0]
        keys = _encode(idx, shape)
        order = torch.argsort(keys, stable=True)
        sorted_keys = keys[order]
        out = torch.zeros(n, self.out_channels, dtype=feat.dtype, device=feat.device)
        kd, kh, kw = self.kernel_size
        # spconv's SubMConv3d always centers the kernel; ``padding`` is ignored
        # for submanifold conv (verified empirically: k=5,p=1 taps map to
        # offsets -2..2, not -1..3).
        cd, ch, cw = kd // 2, kh // 2, kw // 2
        for i in range(kd):
            dz = i - cd
            for j in range(kh):
                dy = j - ch
                for k in range(kw):
                    dx = k - cw
                    nb = idx.clone()
                    nb[:, 1] += dz
                    nb[:, 2] += dy
                    nb[:, 3] += dx
                    valid = ((nb[:, 1] >= 0) & (nb[:, 1] < shape[0]) &
                             (nb[:, 2] >= 0) & (nb[:, 2] < shape[1]) &
                             (nb[:, 3] >= 0) & (nb[:, 3] < shape[2]))
                    nk = _encode(nb, shape)
                    pos = torch.searchsorted(sorted_keys, nk).clamp(max=n - 1)
                    found = valid & (sorted_keys[pos] == nk)
                    if found.any():
                        rows = order[pos[found]]
                        w = self.weight[:, i, j, k, :]  # (out, in)
                        out[found] += feat[rows] @ w.t()
        if self.bias is not None:
            out = out + self.bias
        return x.replace_feature(out)


def install():
    """Install the deterministic class into the spconv module used by PTv3."""
    if getattr(spconv, "_deterministic_subm_installed", False):
        return
    spconv.SubMConv3d = DeterministicSubMConv3d
    spconv._deterministic_subm_installed = True
