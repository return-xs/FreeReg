"""Layer-by-layer nondeterminism diagnosis for the native UniCorrn path.

Runs one fixed pair twice with the same seeds and deterministic settings, and
compares the output of each stage to locate the first divergence:
image encoder -> point encoder -> joint encoder -> query decoder.
"""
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
    IMG_H, IMG_W, build_target_cloud, grid_coord, load_model, normalize_points,
    preprocess_image, sha256,
)
from experiments.freereg_unicorrn_native.native_infer import (  # noqa: E402
    CKPT, CKPT_SHA, STAGE, UNICORRN_ROOT, dedup_grid, fixed_grid, load_cached,
    set_deterministic,
)


def stats(a, b):
    a = a.detach().float().cpu()
    b = b.detach().float().cpu()
    d = (a - b).abs()
    return dict(shape=list(a.shape), max_abs=float(d.max()) if d.numel() else 0.0,
                mean_abs=float(d.mean()) if d.numel() else 0.0,
                n_diff=int((d > 0).sum()))


@torch.no_grad()
def one_pass(model, img, sample, q2d):
    stages = {}
    src_img_feat = model._encode_img(img)
    stages["image_encoder"] = src_img_feat
    tgt_point = {
        "feat": sample["points"], "coord": sample["points"],
        "grid_coord": sample["grid_coord"].int(),
        "offset": torch.cumsum(sample["lengths"], dim=0).to(sample["points"].device),
    }
    tgt_point = model.pcd_encoder(tgt_point)
    stages["point_encoder"] = tgt_point.feat
    src_feat, tgt_point2, patch_shape, patch_map = model.feat_encoder.forward_img_to_pcd(
        src_img_feat, tgt_point, img_H=IMG_H, img_W=IMG_W)
    stages["joint_src"] = src_feat
    stages["joint_tgt"] = tgt_point2.feat
    out = model.decoder.forward_img_to_pcd(
        src_feat, tgt_point2.feat, tgt_point2, q2d, patch_shape=patch_shape)
    corr, info, qfeat, desc_s, desc_t, gm = out
    stages["query_decoder_q"] = qfeat
    stages["corr_predictions"] = corr
    stages["info_predictions"] = info
    stages["desc_src"] = desc_s
    return stages


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", default="3dmatch|sun3d-hotel_umd-maryland_hotel3|3|5")
    ap.add_argument("--out", default=str(ROOT / "output/freereg_unicorrn_native/layer_diag.json"))
    args = ap.parse_args()
    if sha256(CKPT) != CKPT_SHA:
        raise SystemExit("weight hash mismatch")
    ds, scene, q, t = args.pair.split("|")
    cfg = gen_config(str(ROOT / "config" / (ds + ".yaml")))
    s = load_cached(STAGE[ds], scene, q)
    tt = load_cached(STAGE[ds], scene, t)
    img, (W, H) = preprocess_image(s["rgb_fn"])
    img = img.cuda()
    pts = build_target_cloud(tt["dpt_fn"], np.asarray(cfg.meta.dpt_intrinsic),
                             cfg.meta.dpt_scale, cfg.eval.mask.min, cfg.eval.mask.max)
    gc = grid_coord(pts, grid_size=0.02)
    pts, gc = dedup_grid(pts, gc)
    if len(pts) > 30000:
        rng = np.random.default_rng(0)
        keep = rng.choice(len(pts), 30000, replace=False)
        pts, gc = pts[keep], gc[keep]
    norm_pts, meta = normalize_points(pts)
    sample = {"points": torch.from_numpy(norm_pts).cuda(),
              "grid_coord": torch.from_numpy(gc).int().cuda(),
              "lengths": torch.tensor([len(norm_pts)], device="cuda")}
    q2d = torch.from_numpy(fixed_grid(IMG_W, IMG_H).astype(np.float32))[None].cuda()

    model, _ = load_model(UNICORRN_ROOT, CKPT, device="cuda")
    for p in model.parameters():
        p.requires_grad_(False)
    model.bidirectional = False
    model.d1_meta_enabled = False
    model.eval()
    set_deterministic(model)

    torch.manual_seed(0); np.random.seed(0)
    a = one_pass(model, img, sample, q2d)
    torch.manual_seed(0); np.random.seed(0)
    b = one_pass(model, img, sample, q2d)

    rows = []
    first = None
    for k in a:
        st = stats(a[k], b[k])
        st["stage"] = k
        rows.append(st)
        if first is None and st["max_abs"] > 0:
            first = k
    out = dict(pair=args.pair, stages=rows, first_divergence=first,
               note="same process, same seeds, deterministic settings; first stage with max_abs>0")
    Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
