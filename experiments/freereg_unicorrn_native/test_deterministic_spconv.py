"""Compare deterministic SubMConv3d against spconv on a small sparse tensor."""
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")

import torch
import spconv.pytorch as sp
from deterministic_spconv import DeterministicSubMConv3d

torch.manual_seed(0)


def make_tensor(n, shape, batch_size, channels, device):
    D, H, W = shape
    flat = torch.randperm(D * H * W)[:n]
    z = flat // (H * W)
    y = (flat % (H * W)) // W
    x = flat % W
    b = torch.zeros_like(z)
    indices = torch.stack([b, z, y, x], dim=1).int().to(device)
    feats = torch.randn(n, channels, device=device)
    return sp.SparseConvTensor(feats, indices, shape, batch_size)


def run(k, padding, bias):
    dev = "cuda"
    shape = (7, 8, 9)
    in_c, out_c = 6, 10
    x = make_tensor(120, shape, 1, in_c, dev)
    ref = sp.SubMConv3d(in_c, out_c, k, padding=padding, bias=bias,
                        indice_key=f"cmp{k}{padding}").to(dev)
    ours = DeterministicSubMConv3d(in_c, out_c, k, padding=padding, bias=bias).to(dev)
    ours.load_state_dict(ref.state_dict(), strict=True)
    with torch.no_grad():
        y_ref = ref(x)
        y_ours1 = ours(x)
        y_ours2 = ours(x.replace_feature(x.features.clone()))
    d1 = (y_ref.features - y_ours1.features).abs().max().item()
    d2 = (y_ours1.features - y_ours2.features).abs().max().item()
    print(f"k={k} pad={padding} bias={bias}: ref_vs_ours={d1:.3e} repeat={d2:.3e} "
          f"ref_absmax={y_ref.features.abs().max().item():.3f}")


# PTv3 uses k=5 (stem) and k=3 (CPE). spconv's own kernel_size=1 "conv1x1"
# path does not match a plain 1x1 linear map in our probe, so it is excluded;
# UniCorrn never instantiates it.
def run_batch2():
    dev = "cuda"
    shape = (6, 7, 8)
    in_c, out_c = 4, 6
    rows = []
    for b in range(2):
        flat = torch.randperm(shape[0] * shape[1] * shape[2])[:90]
        z = flat // 56
        y = (flat % 56) // 8
        x = flat % 8
        rows.append(torch.stack([torch.full_like(z, b), z, y, x], 1))
    idx = torch.cat(rows).int().to(dev)
    feats = torch.randn(idx.shape[0], in_c, device=dev)
    st = sp.SparseConvTensor(feats, idx, shape, 2)
    ref = sp.SubMConv3d(in_c, out_c, 3, padding=1, bias=True, indice_key="b2").to(dev)
    ours = DeterministicSubMConv3d(in_c, out_c, 3, padding=1, bias=True).to(dev)
    ours.load_state_dict(ref.state_dict(), strict=True)
    with torch.no_grad():
        d = (ref(st).features - ours(st).features).abs().max().item()
    print(f"batch=2 k=3: ref_vs_ours={d:.3e}")


for k, p, b in [(3, 1, True), (3, 1, False), (5, 1, False), (5, 2, False)]:
    run(k, p, b)
run_batch2()
