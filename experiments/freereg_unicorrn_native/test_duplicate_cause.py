"""A/B: duplicate grid_coord causes the PTv3 embedding nondeterminism.

Same points, one copy with 9,074 duplicated rows appended. Runs the embedding
twice per copy with the same seeds. Requires return-unicorrn.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from config import gen_config  # noqa: E402
from experiments.freereg_unicorrn.feature_only import (  # noqa: E402
    build_target_cloud, grid_coord, normalize_points,
)
from experiments.freereg_unicorrn_native.native_infer import (  # noqa: E402
    CKPT, STAGE, UNICORRN_ROOT, dedup_grid, load_cached, load_model,
    set_deterministic,
)
from unicorrn.model.blocks.point_transformer_v3 import Point  # noqa: E402


def main():
    ds, scene, q, t = "3dmatch", "sun3d-hotel_umd-maryland_hotel3", "3", "5"
    cfg = gen_config(str(ROOT / "config" / (ds + ".yaml")))
    tt = load_cached(STAGE[ds], scene, t)
    pts = build_target_cloud(tt["dpt_fn"], np.asarray(cfg.meta.dpt_intrinsic),
                             cfg.meta.dpt_scale, cfg.eval.mask.min, cfg.eval.mask.max)
    gc = grid_coord(pts, grid_size=0.02)
    pts, gc = dedup_grid(pts, gc)
    rng = np.random.default_rng(0)
    extra = rng.choice(len(pts), 9074, replace=False)
    pts_dup = np.concatenate([pts, pts[extra]])
    gc_dup = np.concatenate([gc, gc[extra]])

    model, _ = load_model(UNICORRN_ROOT, CKPT, device="cuda")
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    set_deterministic(model)
    enc = model.pcd_encoder

    def embed(points, grid):
        norm, _ = normalize_points(points)
        sample = {
            "feat": torch.from_numpy(norm).cuda(),
            "coord": torch.from_numpy(norm).cuda(),
            "grid_coord": torch.from_numpy(grid).int().cuda(),
            "offset": torch.tensor([len(norm)], device="cuda").cumsum(0),
        }
        point = Point(sample)
        point.serialization(order=enc.order, shuffle_orders=False)
        point.sparsify()
        return enc.embedding(point).feat.detach()

    for name, p, g in (("dedup", pts, gc), ("duplicated", pts_dup, gc_dup)):
        torch.manual_seed(0)
        np.random.seed(0)
        a = embed(p, g)
        torch.manual_seed(0)
        np.random.seed(0)
        b = embed(p, g)
        print(f"{name:10s} n={len(p):6d} repeat_max_abs={float((a - b).abs().max()):.6f}")


if __name__ == "__main__":
    main()
