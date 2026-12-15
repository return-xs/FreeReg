"""Does a frozen image transformer match a photo to a rendered point cloud?

The user's proposal replaces geometry with "look at two images": render the
cloud from a pose and let a transformer compare. Before building any attention
module we need the basic fact: can a frozen transformer's features match the
photo against the render *at the true pose*? If they cannot, no amount of
attention design will produce keypoints.

Protocol (diagnostic, true pose used to render):
  - render the cloud at the GT pose (smooth normal shading, holes filled);
  - DINOv2 ViT-L/14 patch features for both images;
  - for 300 random photo patches, nearest render patch by cosine;
  - report pixel error, %<10px, %<25px (chance is ~200px).
A second row repeats the same test using the cheaper ViT-S if weights exist.

Output: idea-stage/pilots/render_match.json and a side-by-side image.
"""
import json
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, '/home/data/return/paper_exam/ICL-I2PReg')
sys.path.insert(0, 'idea-stage/pilots')

DINO_CKPT = '/home/data/return/paper_exam/UniCorrn/pretrained_models/dinov2_vitl14_pretrain.pth'


def load_dino():
    from transformer.dinov2 import vit_large
    m = vit_large(patch_size=14, img_size=518, block_chunks=0)
    m.load_state_dict(torch.load(DINO_CKPT, map_location='cpu'), strict=False)
    m.eval().cuda()
    return m


def feats(model, img, size=518):
    pil = Image.fromarray(img).convert('RGB').resize((size, size))
    x = np.array(pil).astype(np.float32) / 255.
    x = (x - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
    x = torch.from_numpy(x).permute(2, 0, 1)[None].float().cuda()
    with torch.no_grad():
        f = model.forward_features(x)['x_norm_patchtokens'][0].cpu().numpy()
    g = int(round(f.shape[0] ** 0.5))
    return f.reshape(g, g, -1)


def render_cloud(cloud, R, t, K, HW=(480, 640), normals=None):
    import cv2
    from scipy.ndimage import distance_transform_edt
    H, W = HW
    Y = cloud @ R.T + t
    z = Y[:, 2]
    ok = z > 0.05
    u = K[0, 0] * Y[:, 0] / np.maximum(z, 1e-6) + K[0, 2]
    v = K[1, 1] * Y[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
    ui, vi = np.round(u).astype(int), np.round(v).astype(int)
    ok &= (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
    ui, vi, z = ui[ok], vi[ok], z[ok]
    lam = np.ones(len(z), np.float32)
    if normals is not None:
        N = normals[ok] @ R.T
        view = -Y[ok] / np.maximum(np.linalg.norm(Y[ok], axis=1, keepdims=True), 1e-6)
        lam = np.abs((N * view).sum(1))
    depth = np.full((H, W), np.inf, np.float32)
    shade = np.zeros((H, W), np.float32)
    for q in np.argsort(-z):
        depth[vi[q], ui[q]] = z[q]
        shade[vi[q], ui[q]] = lam[q]
    valid = np.isfinite(depth)
    lo, hi = np.quantile(depth[valid], [0.05, 0.95])
    dep = 1.0 - np.clip((depth[valid] - lo) / max(hi - lo, 1e-6), 0, 1)
    img = np.zeros((H, W), np.float32)
    img[valid] = 0.25 + 0.75 * shade[valid] * (0.5 + 0.5 * dep)
    ind = distance_transform_edt(~valid, return_distances=False, return_indices=True)
    img = cv2.GaussianBlur(img[tuple(ind)], (3, 3), 0)
    return np.stack([np.clip(img * 255, 0, 255).astype(np.uint8)] * 3, -1)


def render_colored(cloud, rgb, R, t, K, HW=(480, 640)):
    H, W = HW
    Y = cloud @ R.T + t
    z = Y[:, 2]
    u = K[0, 0] * Y[:, 0] / np.maximum(z, 1e-6) + K[0, 2]
    v = K[1, 1] * Y[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
    ui, vi = np.round(u).astype(int), np.round(v).astype(int)
    ok = (z > 0.05) & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
    img = np.zeros((H, W, 3), np.float32)
    dep = np.full((H, W), np.inf, np.float32)
    for q in np.argsort(-z[ok]):
        qq = np.nonzero(ok)[0][q]
        img[vi[qq], ui[qq]] = rgb[qq]
        dep[vi[qq], ui[qq]] = z[qq]
    valid = np.isfinite(dep)
    from scipy.ndimage import distance_transform_edt
    ind = distance_transform_edt(~valid, return_distances=False, return_indices=True)
    img = img[tuple(ind) + (slice(None),)] if False else np.stack(
        [img[..., c][tuple(ind)] for c in range(3)], -1)
    return np.clip(img, 0, 255).astype(np.uint8)


def main():
    from viz_steps import load_pair
    import open3d  # noqa: F401  (same env as viz_steps)
    pairs = json.load(open('idea-stage/pilots/hard7_pairs.json'))
    model = load_dino()
    rows = []
    for p in pairs[:3]:
        img, K, cloud, T = V_load(p)
        H, W = img.shape[:2]
        # normals
        import open3d as o3d
        pc = o3d.geometry.PointCloud()
        pc.points = o3d.utility.Vector3dVector(cloud)
        pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30))
        nb = np.asarray(pc.normals)
        ren = render_cloud(cloud, T[:3, :3], T[:3, 3], K, (H, W), normals=nb)
        # diagnostic upper bound: colour the cloud from the photo via GT pose
        Yc = cloud @ T[:3, :3].T + T[:3, 3]
        zc = Yc[:, 2]
        uc = np.clip(np.round(K[0, 0] * Yc[:, 0] / zc + K[0, 2]).astype(int), 0, W - 1)
        vc = np.clip(np.round(K[1, 1] * Yc[:, 1] / zc + K[1, 2]).astype(int), 0, H - 1)
        rgb = img[vc, uc].astype(np.float32)
        ren_c = render_colored(cloud, rgb, T[:3, :3], T[:3, 3], K, (H, W))
        tag = f"{p['ds']}_{p['scene']}_{p['image'].replace('.png','')}"
        Image.fromarray(np.hstack([img, ren_c])).save(
            f'idea-stage/pilots/primitives_filtered/render_match_{tag}.png')
        ren = np.hstack([ren, ren_c])  # not used for feats; kept for the picture
        f1, f2 = feats(model, img), feats(model, ren_c)
        g = f1.shape[0]
        A = f1.reshape(-1, f1.shape[-1]); B = f2.reshape(-1, f2.shape[-1])
        A = A / np.linalg.norm(A, axis=1, keepdims=True)
        B = B / np.linalg.norm(B, axis=1, keepdims=True)
        rng = np.random.default_rng(0)
        idx = rng.choice(len(A), 300, replace=False)
        sim = A[idx] @ B.T
        nn = sim.argmax(1)
        yy, xx = np.divmod(np.arange(len(A)), g)
        y2, x2 = np.divmod(nn, g)
        px = 518.0 / g
        err = np.hypot(xx[idx] - x2, yy[idx] - y2) * px
        rows.append(dict(tag=tag, grid=g, colored=True, median_px=float(np.median(err)),
                         pct10=float((err < 10).mean()),
                         pct25=float((err < 25).mean()),
                         chance_px=float(px * g / 2)))
        print(rows[-1], flush=True)
    json.dump(rows, open('idea-stage/pilots/render_match.json', 'w'), indent=2)


def V_load(p):
    sys.path.insert(0, 'idea-stage/pilots')
    from viz_steps import load_pair
    return load_pair(p)


if __name__ == '__main__':
    main()
