"""Locate the first nondeterministic PTv3 sub-stage (serialization/embed/enc/dec)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from config import gen_config  # noqa: E402
from experiments.freereg_unicorrn.feature_only import (  # noqa: E402
    build_target_cloud, grid_coord, load_model, normalize_points, sha256,
)
from experiments.freereg_unicorrn_native.native_infer import (  # noqa: E402
    CKPT, CKPT_SHA, STAGE, UNICORRN_ROOT, dedup_grid, load_cached, set_deterministic,
)
from unicorrn.model.blocks.point_transformer_v3 import Point  # noqa: E402


def stats(a, b):
    a, b = a.float().cpu(), b.float().cpu()
    d = (a - b).abs()
    return dict(shape=list(a.shape), max_abs=float(d.max()) if d.numel() else 0.0,
                n_diff=int((d > 0).sum()))


@torch.no_grad()
def run(model, sample):
    point = Point(sample)
    point.serialization(order=model.order, shuffle_orders=False)
    point.sparsify()
    out = {"serialized_order": point.serialized_order.float(),
           "serialized_inverse": point.serialized_inverse.float(),
           "grid_coord": point.grid_coord.float(),
           "offset": point.offset.float()}
    point = model.embedding(point)
    out["embedding"] = point.feat
    point = model.enc(point)
    out["enc"] = point.feat
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", default="3dmatch|sun3d-hotel_umd-maryland_hotel3|3|5")
    ap.add_argument("--out", default=str(ROOT / "output/freereg_unicorrn_native/ptv3_diag.json"))
    ap.add_argument("--dump", default="", help="optional npz path for stage tensors")
    args = ap.parse_args()
    if sha256(CKPT) != CKPT_SHA:
        raise SystemExit("weight hash mismatch")
    ds, scene, q, t = args.pair.split("|")
    cfg = gen_config(str(ROOT / "config" / (ds + ".yaml")))
    tt = load_cached(STAGE[ds], scene, t)
    pts = build_target_cloud(tt["dpt_fn"], np.asarray(cfg.meta.dpt_intrinsic),
                             cfg.meta.dpt_scale, cfg.eval.mask.min, cfg.eval.mask.max)
    gc = grid_coord(pts, grid_size=0.02)
    pts, gc = dedup_grid(pts, gc)
    if len(pts) > 30000:
        rng = np.random.default_rng(0)
        keep = rng.choice(len(pts), 30000, replace=False)
        pts, gc = pts[keep], gc[keep]
    norm_pts, _ = normalize_points(pts)
    p = torch.from_numpy(norm_pts).cuda()
    sample = {"feat": p, "coord": p,
              "grid_coord": torch.from_numpy(gc).int().cuda(),
              "offset": torch.tensor([len(norm_pts)], device="cuda").cumsum(0)}

    model, _ = load_model(UNICORRN_ROOT, CKPT, device="cuda")
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    set_deterministic(model)
    enc = model.pcd_encoder

    torch.manual_seed(0); np.random.seed(0)
    a = run(enc, sample)
    torch.manual_seed(0); np.random.seed(0)
    b = run(enc, sample)
    rows = []
    first = None
    for k in a:
        st = stats(a[k], b[k]); st["stage"] = k; rows.append(st)
        if first is None and st["max_abs"] > 0:
            first = k
    out = dict(pair=args.pair, n_points=int(len(pts)), stages=rows, first_divergence=first)
    Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(out, indent=1))
    if args.dump:
        np.savez_compressed(args.dump, **{k: v.detach().cpu().numpy() for k, v in a.items()})


if __name__ == "__main__":
    main()
