"""Cross-modal pilot: can frozen ControlNet features match a rendered cloud?

User's proposal: stop chasing instances/vertices, render the cloud as a
grayscale depth image under a candidate view, and let a transformer (VGGT-style
alternating attention) compare the two images. This pilot tests the *substrate*
of that idea with frozen FreeReg ControlNet features:

  1. render the cloud at the GT pose -> depth image;
  2. extract ControlNet features for the RGB photo (img branch) and for the
     rendered depth (control/dpt branch), layers [2,4,6], 64x64 grid;
  3. score a yaw sweep: for each candidate yaw, mean top-k cosine similarity
     between RGB and rendered features (does the correct pose win?);
  4. localize: at the GT pose, argmax match distance in pixels (are the
     features discriminative enough for keypoints?).

If the correct pose does not win the sweep, a transformer on these features
cannot find keypoints either, and the proposal needs a different feature space.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image

sys.path.insert(0, '/home/data/return/paper_exam/FreeReg')
from tools.controlnet.cn_feat import control_extractor  # noqa: E402

ROOT = '/home/data/return/paper_exam/datasets'


def load_pair(p):
    base = f'{ROOT}/{p["ds"]}/data/{p["scene"]}'
    img = np.array(Image.open(f'{base}/{p["image"]}').convert('RGB'))
    K = np.loadtxt(f'{base}/camera-intrinsics.txt')
    cloud = np.load(f'{base}/{p["cloud"]}')
    T = np.array(json.load(open('idea-stage/pilots/hard7_meta.json'))[
        f'{p["ds"]}|{p["scene"]}|{p["image"]}|{p["cloud"]}'], float)
    return img, K, cloud, T


def rot_up(up, deg):
    a = up / np.linalg.norm(up)
    th = np.deg2rad(deg)
    Kx = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * (Kx @ Kx)


def gravity(cloud, T):
    import open3d as o3d
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(cloud)
    best = None
    work = pc
    for _ in range(3):
        model, inl = work.segment_plane(0.02, 3, 800)
        if best is None or len(inl) > len(best[1]):
            best = (np.array(model[:3], float), inl)
        work = work.select_by_index(inl, invert=True)
    n = best[0] / np.linalg.norm(best[0])
    C = -T[:3, :3].T @ T[:3, 3]
    d = -float(np.mean(cloud[best[1]] @ n))
    return n if n @ C + d > 0 else -n


def render_depth(cloud, K, T, H, W, splat=1):
    Y = cloud @ T[:3, :3].T + T[:3, 3]
    z = Y[:, 2]
    ok = z > 0.1
    u = (K[0, 0] * Y[:, 0] / np.maximum(z, 1e-6) + K[0, 2])
    v = (K[1, 1] * Y[:, 1] / np.maximum(z, 1e-6) + K[1, 2])
    ui = np.round(u).astype(int)
    vi = np.round(v).astype(int)
    ok &= (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
    depth = np.full((H, W), np.inf, np.float32)
    flat_depth = depth.reshape(-1)      # view: writes go straight into depth
    pts = np.stack([ui[ok], vi[ok], z[ok]], 1)
    # z-buffer: keep the minimum depth per pixel.  Assigning in point order is
    # wrong when several points land on one pixel (the last write wins), so use
    # minimum.at, which is order independent.
    for du in range(-splat, splat + 1):
        for dv in range(-splat, splat + 1):
            q = pts.copy()
            q[:, 0] += du
            q[:, 1] += dv
            m = (q[:, 0] >= 0) & (q[:, 0] < W) & (q[:, 1] >= 0) & (q[:, 1] < H)
            q = q[m]
            flat = q[:, 1].astype(int) * W + q[:, 0].astype(int)
            np.minimum.at(flat_depth, flat, q[:, 2].astype(np.float32))
    depth[~np.isfinite(depth)] = np.nan
    return depth


def feats_from(ext, img_path, depth, mode='dpt', gray_path=None):
    rgb, feats_rgb = ext.img_processing.sd_single_img(img_path)
    if mode == 'gray':
        _, feats_dpt = ext.img_processing.sd_single_img(gray_path)
    else:
        _, feats_dpt = ext.dpt_processing.control_single_dpt(dpt=depth)
    return feats_rgb, feats_dpt


def depth_to_gray(depth):
    """Render the cloud as a grayscale image (near = bright, holes = black)."""
    d = depth.copy()
    ok = np.isfinite(d)
    if not ok.any():
        return np.zeros(d.shape, np.uint8)
    lo, hi = np.percentile(d[ok], 2), np.percentile(d[ok], 95)
    g = np.zeros_like(d)
    g[ok] = np.clip((hi - d[ok]) / max(hi - lo, 1e-6), 0, 1) * 255
    return g.astype(np.uint8)


def merge(feats, layers=(2, 4, 6), size=64):
    out = []
    for i in layers:
        f = feats[i].unsqueeze(0).float()
        f = F.interpolate(f, size=(size, size), mode='bilinear',
                          align_corners=False)[0]
        out.append(f)
    x = torch.cat(out, 0)                     # C_total x 64 x 64
    x = F.normalize(x, dim=0)
    return x.reshape(x.shape[0], -1).t()       # 4096 x C


def score(fs, ft, topk=10):
    sim = fs @ ft.t()
    vals, idx = sim.max(1)
    k = min(topk, vals.numel())
    return float(vals.topk(k).values.mean()), idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pair', type=int, default=0)
    ap.add_argument('--out', default='idea-stage/pilots/cn_crossmodal')
    ap.add_argument('--mode', default='gray', choices=['dpt', 'gray'])
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    p = json.load(open('idea-stage/pilots/hard7_pairs.json'))[args.pair]
    img, K, cloud, T = load_pair(p)
    H, W = img.shape[:2]
    up = gravity(cloud, T)
    cfg = yaml.safe_load(open('config/3dmatch.yaml'))['feat']['cn']
    ext = control_extractor(load_model=True, seed=cfg['seed'], t=cfg['step'],
                            basic=cfg['ckpts']['basic'], yaml=cfg['ckpts']['yaml'],
                            sd_ckpt=cfg['ckpts']['sd_ckpt'],
                            cn_ckpt=cfg['ckpts']['cn_ckpt'],
                            prompt=cfg['prompt'])
    img_path = f'{ROOT}/{p["ds"]}/data/{p["scene"]}/{p["image"]}'
    rows = []
    for deg in (0, 2, 5, 10, 20, 180):
        R = rot_up(up, deg) @ T[:3, :3]
        Tc = np.eye(4)
        Tc[:3, :3] = R
        Tc[:3, 3] = T[:3, 3]
        depth = render_depth(cloud, K, Tc, H, W)
        valid = np.isfinite(depth)
        depth_in = np.where(valid, depth, np.nanmax(depth))
        gray_path = None
        if args.mode == 'gray':
            gray_path = f'{args.out}/render_{args.pair}_{deg}.png'
            Image.fromarray(depth_to_gray(depth)).save(gray_path)
        fr, fd = feats_from(ext, img_path, depth_in, mode=args.mode,
                            gray_path=gray_path)
        # use FreeReg's own merge: per-layer PCA fitted on both images jointly,
        # resize to the largest map, concatenate layers
        fs_, ft_ = ext.capturer.merge_feat(fr, fd, cfg['check_layers'],
                                           pca_dim=cfg['pca_dim'])
        fs = F.normalize(fs_, dim=0).reshape(fs_.shape[0], -1).t()
        ft = F.normalize(ft_, dim=0).reshape(ft_.shape[0], -1).t()
        HF, WF = fs_.shape[1], fs_.shape[2]
        m, idx = score(fs, ft)
        # localization error at this pose, using the GT correspondence
        u, v, z = (cloud @ T[:3, :3].T + T[:3, 3])[:, 0], \
                  (cloud @ T[:3, :3].T + T[:3, 3])[:, 1], \
                  (cloud @ T[:3, :3].T + T[:3, 3])[:, 2]
        uu = K[0, 0] * u / z + K[0, 2]
        vv = K[1, 1] * v / z + K[1, 2]
        ok = (z > 0.1) & (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
        # sample 200 valid cloud points
        ids = np.nonzero(ok)[0]
        if len(ids) > 200:
            ids = np.random.default_rng(0).choice(ids, 200, replace=False)
        src = (np.round(vv[ids] / H * (HF - 1)).astype(int).clip(0, HF - 1) * WF +
               np.round(uu[ids] / W * (WF - 1)).astype(int).clip(0, WF - 1))
        dst_gt = src
        pred = idx[src].cpu().numpy()
        d = np.sqrt((pred % WF - dst_gt % WF) ** 2 +
                    (pred // WF - dst_gt // WF) ** 2) * (W / float(WF))
        rows.append(dict(yaw=deg, score=m,
                         loc_med_px=float(np.median(d)),
                         loc_p10_px=float(np.percentile(d, 10)),
                         loc_lt5=int((d < 5).sum()),
                         loc_lt10=int((d < 10).sum()),
                         valid_ratio=float(valid.mean())))
        print(json.dumps(rows[-1]), flush=True)
    json.dump(rows, open(f'{args.out}/sweep_{args.pair}.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
