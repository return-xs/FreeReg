"""UniCorrn native query-decoder / coordinate-regression entry (inference only).

Allowed inputs only:
- source RGB image;
- target observed depth/point cloud + target intrinsics;
- query pixels from FreeReg's diffusion-grid keypoints.

The native dataset's queries/targets/transform are GT-derived and are NOT used.
No training, no parameter updates, no target_pos.
"""
from __future__ import annotations

import os
# Must be set before the first cuBLAS handle is created; otherwise strict
# deterministic mode warns that cuBLAS GEMMs are not reproducible.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
UNICORRN_ROOT = Path("/home/data/return/paper_exam/UniCorrn")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(UNICORRN_ROOT))

from config import gen_config  # noqa: E402
from experiments.freereg_unicorrn.feature_only import (  # noqa: E402
    IMG_H, IMG_W, build_target_cloud, grid_coord, load_model, normalize_points,
    preprocess_image, sha256,
)
from unicorrn.utils.vision3d.array_ops.normalization import denormalize_points_meta  # noqa: E402
from unicorrn.utils.vision3d.utils.opencv import registration_with_pnp_ransac  # noqa: E402

# Opt-in: replace spconv's SubMConv3d with our deterministic pure-torch
# implementation before any model is constructed. No source file is modified.
if __import__("os").environ.get("FREEREG_DET_SPCONV") == "1":
    from experiments.freereg_unicorrn_native.deterministic_spconv import install as _install_det
    _install_det()

CKPT = UNICORRN_ROOT / "pretrained_models/UniCorrn_Large_Stage2.pth"
CKPT_SHA = "d7e264a76d4629633a282d5bd8202f6d25a7102aa52e02894e5d2fa9b63fde75"
STAGE = {
    "3dmatch": ROOT / "output/freereg_da3/strict-full-3dmatch",
    "scannet": ROOT / "output/freereg_da3/strict-full-scannet",
    "kitti": ROOT / "output/freereg_da3/strict-full-kitti",
}


def _sdpa_mem_eff(q, k, v, p=0.0, scale=None, **kwargs):
    """xFormers memory_efficient_attention -> deterministic math SDPA."""
    import torch.nn.functional as F
    if p:
        raise ValueError("dropout in eval path is unexpected")
    # xFormers layout: (B, N, H, D); SDPA layout: (B, H, N, D)
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), scale=scale)
    return out.transpose(1, 2)


def patch_xformers_attention():
    import importlib
    mods = [
        "unicorrn.model.blocks.blocks",
        "unicorrn.model.blocks.kernel_attention",
        "unicorrn.model.blocks.unified_decoder_blocks",
        "unicorrn.model.blocks.point_transformer_v3",
    ]
    for name in mods:
        m = importlib.import_module(name)
        if hasattr(m, "memory_efficient_attention"):
            m.memory_efficient_attention = _sdpa_mem_eff


def set_deterministic(model):
    """Control the known random point-order shuffle and GPU attention backends."""
    torch.manual_seed(0)
    np.random.seed(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        torch.set_float32_matmul_precision("highest")
    except Exception:
        pass
    for fn in ("enable_flash_sdp", "enable_mem_efficient_sdp", "enable_math_sdp"):
        f = getattr(torch.backends.cuda, fn, None)
        if f is not None:
            f(False)
    if hasattr(torch.backends.cuda, "enable_math_sdp"):
        torch.backends.cuda.enable_math_sdp(True)
    try:
        strict = __import__("os").environ.get("FREEREG_STRICT_DET") == "1"
        torch.use_deterministic_algorithms(True, warn_only=not strict)
    except Exception:
        pass
    for name in ("pcd_encoder", "feat_encoder"):
        obj = getattr(model, name, None)
        if obj is None:
            continue
        for m in obj.modules():
            if hasattr(m, "shuffle_orders"):
                m.shuffle_orders = False
    patch_xformers_attention()
    # PTv3 serialization uses argsort over grid codes; make tie order stable.
    if not getattr(torch, "_stable_argsort_patched", False):
        _orig_argsort = torch.argsort

        def _stable_argsort(input, dim=-1, descending=False, **kw):
            return _orig_argsort(input, dim=dim, descending=descending, stable=True)

        torch.argsort = _stable_argsort
        torch._stable_argsort_patched = True


def load_cached(stage, scene, frame):
    return torch.load(stage / scene / "feat" / f"{frame}.feat.pth", map_location="cpu",
                      weights_only=False)


def scale_intrinsics(K, w, h):
    K = np.asarray(K, np.float64).copy()
    K[0, 0] *= IMG_W / w
    K[0, 2] *= IMG_W / w
    K[1, 1] *= IMG_H / h
    K[1, 2] *= IMG_H / h
    return K


def fixed_grid(w, h, cols=44, rows=32):
    """Fixed query grid depending only on image size (no cache, no GT)."""
    xs = np.linspace(0, w - 1, cols)
    ys = np.linspace(0, h - 1, rows)
    u, v = np.meshgrid(xs, ys)
    return np.stack([u.ravel(), v.ravel()], 1).astype(np.float64)


def pnp_with_status(points, pixels, K):
    import cv2
    cv2.setRNGSeed(0)
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        points.astype(np.float32), pixels.astype(np.float32), K.astype(np.float32),
        None, iterationsCount=50000, reprojectionError=8.0, flags=cv2.SOLVEPNP_P3P)
    if not ok or inliers is None or len(inliers) < 4:
        return None, 0, np.zeros((0,), np.int64)
    R, _ = cv2.Rodrigues(rvec)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, tvec.ravel()
    return T, int(len(inliers)), inliers.ravel().astype(np.int64)


def code_hashes():
    files = [
        "unicorrn/model/unicorrn.py",
        "unicorrn/model/modules/unified_query_decoder.py",
        "unicorrn/model/blocks/unified_query_decoder_blocks.py",
        "unicorrn/model/blocks/unified_decoder_blocks.py",
        "unicorrn/model/blocks/point_transformer_v3.py",
        "configs/models/unicorrn_large_stage2.yml",
    ]
    return {f: sha256(UNICORRN_ROOT / f) for f in files}


def dedup_grid(points, gc):
    """Keep one point per voxel.

    spconv submanifold conv requires unique indices; UniCorrn's dataset also
    builds each sample by taking one point per voxel (test-mode ``GridSample``
    split). Keeping duplicates here would feed undefined input to spconv and
    make a deterministic replacement pick the first duplicate row, which is a
    different computation rather than a different summation order.
    """
    _, idx = np.unique(gc, axis=0, return_index=True)
    idx = np.sort(idx)  # keep original point order among the kept voxels
    return points[idx], gc[idx]


@torch.no_grad()
def run_pair(model, ds, scene, q, t, max_points=30000, poison=None):
    cfg = gen_config(str(ROOT / "config" / (ds + ".yaml")))
    s = load_cached(STAGE[ds], scene, q)
    tt = load_cached(STAGE[ds], scene, t)
    img, (W, H) = preprocess_image(s["rgb_fn"])
    img = img.cuda()

    pts = build_target_cloud(tt["dpt_fn"], np.asarray(cfg.meta.dpt_intrinsic),
                             cfg.meta.dpt_scale, cfg.eval.mask.min, cfg.eval.mask.max)
    gc = grid_coord(pts, grid_size=0.02)
    pts, gc = dedup_grid(pts, gc)
    if len(pts) > max_points:
        rng = np.random.default_rng(0)
        keep = rng.choice(len(pts), max_points, replace=False)
        pts, gc = pts[keep], gc[keep]
    norm_pts, meta = normalize_points(pts)
    sample = {
        "points": torch.from_numpy(norm_pts).cuda(),
        "grid_coord": torch.from_numpy(gc).int().cuda(),
        "lengths": torch.tensor([len(norm_pts)], device="cuda"),
    }
    uv = fixed_grid(IMG_W, IMG_H)
    if poison is not None:
        # Deliberately inject fake GT-like fields; forward_img_to_pcd must ignore them.
        rng = np.random.default_rng(123)
        sample["targets"] = torch.from_numpy(rng.normal(size=(len(uv), 3)).astype(np.float32)).cuda()
        sample["transform"] = torch.from_numpy(rng.normal(size=(4, 4)).astype(np.float32)).cuda()
        sample["target_pos"] = sample["targets"].clone()
    q2d = torch.from_numpy(uv.astype(np.float32))[None].cuda()
    with torch.no_grad():
        out = model.forward_img_to_pcd(src_img=img, sample=sample, query_pos_2d=q2d)
    pred = out["img2pcd"]["corr_predictions"][0].float().cpu().numpy()
    info = out["img2pcd"]["info_predictions"][0].float().cpu().numpy()
    desc_s = out["desc_src"][0].float().cpu().numpy() if out.get("desc_src") is not None else np.zeros((0,))
    desc_t = out["desc_tgt"][0].float().cpu().numpy() if out.get("desc_tgt") is not None else np.zeros((0,))

    pred_xyz = denormalize_points_meta(pred, meta)
    K = scale_intrinsics(cfg.meta.rgb_intrinsic, W, H)
    T, n_inliers, inliers = pnp_with_status(pred_xyz, uv, K)
    return dict(corr=pred, info=info, desc_s=desc_s, desc_t=desc_t,
                pred_xyz=pred_xyz, uv=uv, K=K, T=T, n_points=int(len(pts)),
                pnp_ok=T is not None, n_inliers=n_inliers, inliers=inliers,
                desc_t_is_none=out.get("desc_tgt") is None,
                meta=dict(centroid=meta["centroid"].tolist(), length=float(meta["length"]),
                          n_points=int(len(pts)), image=[W, H]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default=str(ROOT / "experiments/freereg_unicorrn_native/pairs_smoke.json"))
    ap.add_argument("--out", default=str(ROOT / "output/freereg_unicorrn_native/smoke"))
    ap.add_argument("--limit", type=int, default=-1)
    args = ap.parse_args()
    pairs = json.loads(Path(args.pairs).read_text())
    if args.limit > 0:
        pairs = pairs[:args.limit]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if sha256(CKPT) != CKPT_SHA:
        raise SystemExit("weight hash mismatch")
    model, ckpt_sha = load_model(UNICORRN_ROOT, CKPT, device="cuda")
    for p in model.parameters():
        p.requires_grad_(False)
    model.bidirectional = False
    model.d1_meta_enabled = False
    model.eval()
    set_deterministic(model)

    bundle = dict(ckpt=str(CKPT), ckpt_sha256=ckpt_sha,
                  commit="1cc6cc6fc56231e27d4e9c0b09c8b001ddbecf32",
                  code_hashes=code_hashes(),
                  image_size=[IMG_W, IMG_H], grid_size=0.02,
                  query_source="fixed 44x32 grid in resized image coordinates (no cache, no GT)",
                  torch=torch.__version__, cuda=torch.version.cuda, records=[])
    for rec in pairs:
        ds, scene, q, t = rec["key"].split("|")
        torch.manual_seed(0)
        np.random.seed(0)
        r = run_pair(model, ds, scene, q, t)
        np.savez_compressed(out_dir / f"{ds}__{scene}__{q}__{t}.npz",
                            corr=r["corr"], info=r["info"], desc_s=r["desc_s"],
                            desc_t=r["desc_t"], pred_xyz=r["pred_xyz"], uv=r["uv"],
                            K=r["K"], T=np.asarray(r["T"], np.float32) if r["T"] is not None else np.array([]),
                            pnp_ok=np.array(r["pnp_ok"]), n_inliers=np.array(r["n_inliers"]),
                            inliers=r["inliers"], desc_t_is_none=np.array(r["desc_t_is_none"]),
                            meta=json.dumps(r["meta"]))
        bundle["records"].append(dict(key=rec["key"], shape=list(r["corr"].shape),
                                      T=None if r["T"] is None else np.asarray(r["T"]).tolist(),
                                      meta=r["meta"]))
        print("done", rec["key"], r["corr"].shape, flush=True)
    (out_dir / "bundle.json").write_text(json.dumps(bundle, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
