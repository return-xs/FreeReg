"""Extract A/B/C/C-fixed descriptors and scoring inputs for the 36-pair diagnostic.

Inference only. Ground truth is read here only to build the independent scoring
labels; it is never fed to any descriptor/matcher/solver.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.machinery
import json
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

# timm imports wandb; the pinned wandb fails on py3.8, and this diagnostic never uses it
if "wandb" not in sys.modules:
    _w = types.ModuleType("wandb")
    for _n in ("init", "log", "finish", "watch", "config"):
        setattr(_w, _n, lambda *a, **k: None)
    _w.__spec__ = importlib.machinery.ModuleSpec("wandb", None)
    sys.modules["wandb"] = _w

from config import gen_config  # noqa: E402
from experiments.freereg_anchor import benchmark  # noqa: E402
from experiments.freereg_bufferx.bufferx_desc import (  # noqa: E402
    BufferXDescriptor, estimate_shared_radius, estimate_shared_voxel, voxel_downsample,
)
from experiments.freereg_bufferx.pipeline.gen_match import pipeline_match  # noqa: E402
from tools.fcgf.fcgf_feat import fcgf_extractor  # noqa: E402
from utils.utils import dpt_3d_convert, nn_match  # noqa: E402

RGB = ["rgb_df", "rgb_gf"]
DEPTH = ["dpt_df", "dpt_gf"]
STAGE = {
    "3dmatch": ROOT / "output/freereg_da3/strict-full-3dmatch",
    "scannet": ROOT / "output/freereg_da3/strict-full-scannet",
    "kitti": ROOT / "output/freereg_da3/strict-full-kitti",
}
FIXED = {  # weight-source-bound C-fixed configuration (review 2)
    "3dmatch": dict(voxel=0.02, radius=0.3),
    "kitti": dict(voxel=0.05, radius=3.0),
}
# official second-level voxel (config.data.voxel_size_0)
V0 = {"3dmatch": 0.035, "scannet": 0.035, "kitti": 0.3}


def load_cached(stage, scene, frame):
    path = stage / scene / "feat" / f"{frame}.feat.pth"
    return torch.load(path, map_location="cpu")


def depth_cloud(depth, k, *, filter_edge, filter_far, far_thres, filter_near,
                near_thres, window_s, max_range):
    conv = dpt_3d_convert()
    return conv.proj_depth(depth, intrinsic=np.asarray(k), depth_unit=1.0,
                           filter_edge=filter_edge, window_s=window_s,
                           max_range=max_range, filter_far=filter_far,
                           far_thres=far_thres, filter_near=filter_near,
                           near_thres=near_thres, return_uv=False)


def diffusion_at_kpts(pm, s, tt, q, t, cfg):
    sf, tf = pm.feature_pca_and_aggregate(s, tt, q, t)
    out = []
    for feat, item, size, which in ((sf[0], s, cfg.meta.rgb_size, "rgb"),
                                    (tf[0], tt, cfg.meta.dpt_size, "dpt")):
        w, h = size
        up = F.interpolate(feat[None], (h, w), mode="bilinear", align_corners=True)[0]
        uv = item["rgb_kpts_uv"] if which == "rgb" else item["dpt_kpts_uv"]
        out.append(up[:, uv[:, 1], uv[:, 0]].T.numpy().astype(np.float32))
    return out


def fcgf_at_kpts(ext, pc, kpts, trans_thres):
    with torch.no_grad():
        inds, feat = ext.extract_features(pc, numpy=True)
    sub = torch.from_numpy(pc[inds].astype(np.float32))
    q = torch.from_numpy(kpts.astype(np.float32))
    nn = nn_match(nn_max_n=-1)
    idx, dist = nn.find_nn_gpu(q, sub, nn_max_n=-1, return_distance=True,
                               dist_type="SquareL2")
    gf = feat[idx.numpy()].copy()
    gf[dist[:, 0].numpy() > trans_thres ** 2] = 0.0
    return gf.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default=str(ROOT / "experiments/freereg_bufferx/pairs_36.json"))
    ap.add_argument("--meta", default=str(ROOT / "experiments/freereg_bufferx/pairs_36.meta.json"))
    ap.add_argument("--out", default=str(ROOT / "output/freereg_bufferx/diag_desc"))
    ap.add_argument("--smoke", action="store_true", help="run the 3 smoke pairs instead of 36")
    ap.add_argument("--limit", type=int, default=-1)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    meta = json.loads(Path(args.meta).read_text())
    h = hashlib.sha256(Path(args.pairs).read_bytes()).hexdigest()
    if not args.smoke and h != meta["sha256"]:
        raise SystemExit("pair list changed after freeze")
    pairs = meta["smoke"] if args.smoke else json.loads(Path(args.pairs).read_text())
    if args.limit > 0:
        pairs = pairs[:args.limit]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # one descriptor model per weight; one FCGF model reused with changing vs
    bufs = {k: BufferXDescriptor(k, args.device) for k in ("3dmatch", "kitti")}
    fcgf_pth = None
    fcgf_cache = {}

    run_meta = dict(device=args.device, pairs_sha256=h if not args.smoke else "smoke",
                    torch=torch.__version__, cuda=torch.version.cuda,
                    fixed=FIXED, weights={k: bufs[k].sha256 for k in bufs},
                    records=[])

    for rec in pairs:
        ds, scene, q, t = rec["key"].split("|")
        cfg = gen_config(str(ROOT / "config" / (ds + ".yaml")))
        stage = STAGE[ds]
        s = load_cached(stage, scene, q)
        tt = load_cached(stage, scene, t)
        pm = pipeline_match(cfg, RGB, DEPTH, "se3", [1, 1])
        smask = np.asarray(pm.match_mask("rgb", s))
        tmask = np.asarray(pm.match_mask("dpt", tt))

        t0 = time.time()
        diff_s, diff_t = diffusion_at_kpts(pm, s, tt, q, t, cfg)
        s_uv = np.asarray(s["rgb_kpts_uv"], np.int64)
        t_uv = np.asarray(tt["dpt_kpts_uv"], np.int64)
        s_xyz = np.asarray(s["rgb_kpts_xyz"], np.float64)
        t_xyz = np.asarray(tt["dpt_kpts_xyz"], np.float64)

        # predicted source cloud (same filter flags as pipeline_feat.spconv_feature_extract)
        zoe = np.load(s["zoe_fn"])
        src_pc = depth_cloud(zoe, cfg.meta.rgb_intrinsic,
                             filter_edge=cfg.proj.filter_edge,
                             window_s=cfg.proj.win_length,
                             max_range=cfg.proj.max_range_inwin,
                             filter_far=cfg.proj.filter_far,
                             far_thres=cfg.proj.far_thres,
                             filter_near=cfg.proj.filter_near,
                             near_thres=cfg.proj.near_thres)
        dpt = np.asarray(Image.open(tt["dpt_fn"]), np.float64) / cfg.meta.dpt_scale
        tgt_pc = depth_cloud(dpt, cfg.meta.dpt_intrinsic, filter_edge=False,
                             window_s=cfg.proj.win_length,
                             max_range=cfg.proj.max_range_inwin,
                             filter_far=cfg.proj.filter_far,
                             far_thres=cfg.proj.far_thres,
                             filter_near=cfg.proj.filter_near,
                             near_thres=cfg.proj.near_thres)

        # A geometry is already cached on the same keypoints
        geom_a_s = np.asarray(s["rgb_gf_f"], np.float32)
        geom_a_t = np.asarray(tt["dpt_gf_f"], np.float32)

        # shared adaptive voxel (official first-level FDS support cloud)
        voxel = estimate_shared_voxel(src_pc, tgt_pc)
        src_down = voxel_downsample(src_pc, voxel)
        tgt_down = voxel_downsample(tgt_pc, voxel)
        radius_info = estimate_shared_radius(src_down, tgt_down,
                                             source_is_denser=len(src_down) > len(tgt_down),
                                             threshold=2.0, device=args.device)
        radius = radius_info["radius"]

        # B: FCGF with the adaptive voxel, same transfer rule
        fcgf_pth = cfg.feat.fcgf.pth
        if fcgf_pth not in fcgf_cache:
            fcgf_cache[fcgf_pth] = fcgf_extractor(pth=fcgf_pth, vs=float(voxel))
        ext = fcgf_cache[fcgf_pth]
        ext.voxel_size = float(voxel)
        geom_b_s = fcgf_at_kpts(ext, src_pc, s_xyz, cfg.feat.fcgf.trans_thres)
        geom_b_t = fcgf_at_kpts(ext, tgt_pc, t_xyz, cfg.feat.fcgf.trans_thres)

        # C: direct keypoint Mini-SpinNet on the adaptive-v clouds
        w_indoor = "kitti"  # cross-domain for indoor (review 2 protocol)
        w_kitti = "3dmatch"
        w = w_kitti if ds == "kitti" else w_indoor
        geom_c_s = bufs[w].describe(src_down, s_xyz, radius)
        geom_c_t = bufs[w].describe(tgt_down, t_xyz, radius)
        # neighborhood support diagnostic (fraction of keypoints with >=1 point in radius)
        def support_stats(pc, kp):
            d = torch.cdist(torch.from_numpy(kp.astype(np.float32)),
                            torch.from_numpy(pc.astype(np.float32)))
            count = (d <= radius).sum(1)
            coverage = float((count > 0).float().mean())
            pad = float((1.0 - torch.clamp(count, max=512).float() / 512.0).mean())
            return coverage, pad
        fill_s, pad_s = support_stats(src_down, s_xyz)
        fill_t, pad_t = support_stats(tgt_down, t_xyz)

        # C-fixed: same weight, fixed voxel/radius from its training domain
        fx = FIXED[w]
        src_fx = voxel_downsample(src_pc, fx["voxel"])
        tgt_fx = voxel_downsample(tgt_pc, fx["voxel"])
        geom_cf_s = bufs[w].describe(src_fx, s_xyz, fx["radius"])
        geom_cf_t = bufs[w].describe(tgt_fx, t_xyz, fx["radius"])

        # measured source depth for the scoring label (not used in any forward)
        pair = benchmark.Pair(ROOT / cfg.meta.base / scene, q, t)
        qpath = pair.path(q, ".color.gtd.png")
        if not qpath.is_file():
            qpath = pair.path(q, ".dense.depth.png" if cfg.meta.densify else ".depth.png")
        meas = benchmark.read_depth(qpath, cfg.meta.dpt_scale)
        z = meas[s_uv[:, 1], s_uv[:, 0]]
        valid_meas = (z > cfg.eval.mask.min) & (z < cfg.eval.mask.max)
        conv = dpt_3d_convert()
        xyz_meas = conv.proj_2to3(s_uv, z, np.asarray(cfg.meta.rgb_intrinsic),
                                  np.eye(4), depth_unit=1.0)
        gt = benchmark.ground_truth(pair, cfg)

        (out_dir / ds).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_dir / ds / f"{scene}__{q}__{t}.npz",
            key=np.array(rec["key"]), group=np.array(rec["group"]),
            s_uv=s_uv, t_uv=t_uv, s_xyz=s_xyz.astype(np.float32),
            t_xyz=t_xyz.astype(np.float32),
            diff_s=diff_s, diff_t=diff_t,
            geom_a_s=geom_a_s, geom_a_t=geom_a_t,
            geom_b_s=geom_b_s, geom_b_t=geom_b_t,
            geom_c_s=geom_c_s, geom_c_t=geom_c_t,
            geom_cf_s=geom_cf_s, geom_cf_t=geom_cf_t,
            smask=smask, tmask=tmask, valid_meas=valid_meas,
            xyz_meas=xyz_meas.astype(np.float32), gt=gt.astype(np.float32),
            voxel=np.array(voxel), radius=np.array(radius),
            weight=np.array(w), n_src=np.array(len(src_pc)), n_tgt=np.array(len(tgt_pc)),
            n_src_down=np.array(len(src_down)), n_tgt_down=np.array(len(tgt_down)),
            fill_s=np.array(fill_s), fill_t=np.array(fill_t),
            pad_s=np.array(pad_s), pad_t=np.array(pad_t),
        )
        run_meta["records"].append(dict(
            key=rec["key"], group=rec["group"], voxel=float(voxel),
            radius=float(radius), radius_info=radius_info, weight=w,
            n_src=int(len(src_pc)), n_tgt=int(len(tgt_pc)),
            n_src_down=int(len(src_down)), n_tgt_down=int(len(tgt_down)),
            fill_s=fill_s, fill_t=fill_t, pad_s=pad_s, pad_t=pad_t,
            radius_capped=radius_info["capped"], seconds=round(time.time() - t0, 3),
        ))
        print(f"[{rec['key']}] v={voxel:.4f} r={radius:.2f} w={w} "
              f"down={len(src_down)}/{len(tgt_down)} {time.time()-t0:.1f}s", flush=True)

    (out_dir / ("run_meta_smoke.json" if args.smoke else "run_meta.json")).write_text(
        json.dumps(run_meta, indent=1, ensure_ascii=False) + "\n")
    print("done", len(run_meta["records"]))


if __name__ == "__main__":
    main()
