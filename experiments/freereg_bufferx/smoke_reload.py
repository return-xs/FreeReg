"""Two-process reload smoke for the frozen BUFFER-X descriptor.

Process 1: build the model, run one real pair, save descriptors + metadata.
Process 2: build a new model in a fresh process, rerun the same input, compare.

Tolerance: abs 1e-5, rel 1e-4 (review 2). A failure is reported as failure; the
tolerance is not widened to hide it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.freereg_bufferx.bufferx_desc import BufferXDescriptor  # noqa: E402

CACHE = ROOT / "output/freereg_da3/strict-full-3dmatch"
SCENE = "sun3d-hotel_umd-maryland_hotel1"
Q, T = "0", "9"


def build_input():
    s = torch.load(CACHE / SCENE / "feat" / f"{Q}.feat.pth", map_location="cpu")
    zoe = np.load(s["zoe_fn"])
    h, w = zoe.shape
    yy, xx = np.mgrid[0:h, 0:w]
    uv = np.stack([xx.ravel(), yy.ravel()], 1)
    z = zoe.reshape(-1)
    valid = z > 0.01
    uv, z = uv[valid], z[valid]
    from utils.utils import dpt_3d_convert
    conv = dpt_3d_convert()
    K = np.array([[585, 0, 320], [0, 585, 240], [0, 0, 1]], float)
    pc = conv.proj_2to3(uv.astype(np.float64), z.astype(np.float64), K, np.eye(4), depth_unit=1.0)
    kpts = np.asarray(s["rgb_kpts_xyz"], np.float32)
    return pc.astype(np.float32), kpts


def run(weight, out):
    np.random.seed(0)
    torch.manual_seed(0)
    pc, kpts = build_input()
    model = BufferXDescriptor(weight, "cuda" if torch.cuda.is_available() else "cpu")
    desc = model.describe(pc, kpts, 0.3)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, desc=desc, pc_sha=hashlib.sha256(pc.tobytes()).hexdigest(),
                        kpts_sha=hashlib.sha256(kpts.tobytes()).hexdigest(),
                        weight=np.array(weight), sha=np.array(model.sha256))
    print("saved", out, desc.shape)


def check(a, b):
    x = np.load(a)
    y = np.load(b)
    if str(x["sha"]) != str(y["sha"]):
        raise SystemExit("weight hash mismatch")
    if str(x["pc_sha"]) != str(y["pc_sha"]) or str(x["kpts_sha"]) != str(y["kpts_sha"]):
        raise SystemExit("input hash mismatch")
    d = float(np.abs(x["desc"] - y["desc"]).max())
    denom = float(np.abs(x["desc"]).max()) + 1e-12
    rel = d / denom
    ok = d <= 1e-5 and rel <= 1e-4
    print(json.dumps(dict(max_abs=d, max_rel=rel, abs_tol=1e-5, rel_tol=1e-4, pass_=bool(ok))))
    if not ok:
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["save", "check"])
    ap.add_argument("--weight", default="3dmatch")
    ap.add_argument("--out", default=str(ROOT / "output/freereg_bufferx/smoke_reload/desc.npz"))
    ap.add_argument("--out2", default=str(ROOT / "output/freereg_bufferx/smoke_reload/desc2.npz"))
    args = ap.parse_args()
    if args.mode == "save":
        run(args.weight, Path(args.out))
    else:
        run(args.weight, Path(args.out2))
        check(args.out, args.out2)


if __name__ == "__main__":
    main()
