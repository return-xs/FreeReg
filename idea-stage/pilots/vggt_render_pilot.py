"""Pilot: render the point cloud as a grayscale image and ask VGGT for the pose.

User's proposal: stop extracting geometric primitives; instead "rotate the
cloud, look at it", i.e. render the cloud into a grayscale image, and let a
frozen multi-view transformer (VGGT) compare the two images and localise the
pose. This script tests the two things that must hold:

  (a) the render at the true pose looks like the photo (visual sanity), and
  (b) VGGT's relative rotation between the photo and the render is correct:
      ~0 deg when the render uses the true pose, ~30 deg when it is yawed 30 deg.

Rotation is gauge-free in VGGT (translation is only up to scale), so we score
rotation error only; translation scale is checked separately against the known
render depth.

Outputs: idea-stage/pilots/vggt_render/<tag>_render.png (photo | render),
and a JSON with rotation errors for the true and yawed renders.
"""
import json
import sys
import time

import numpy as np
import torch
from PIL import Image


def render_cloud(cloud, R, t, K, HW=(480, 640), normals=None):
    """Z-buffer + hole filling + smooth normal shading (no texture, no edges)."""
    import cv2
    from scipy.ndimage import distance_transform_edt
    H, W = HW
    Y = cloud @ R.T + t
    z = Y[:, 2]
    ok = z > 0.05
    u = K[0, 0] * Y[:, 0] / np.maximum(z, 1e-6) + K[0, 2]
    v = K[1, 1] * Y[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
    ui = np.round(u).astype(int)
    vi = np.round(v).astype(int)
    ok &= (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
    ui, vi, z = ui[ok], vi[ok], z[ok]
    if normals is not None:
        N = normals[ok] @ R.T
        view = -Y[ok] / np.maximum(np.linalg.norm(Y[ok], axis=1, keepdims=True), 1e-6)
        lam = np.abs((N * view).sum(1))
    else:
        lam = np.ones(len(z), np.float32)
    depth = np.full((H, W), np.inf, np.float32)
    shade = np.zeros((H, W), np.float32)
    order = np.argsort(-z)          # far first, near overwrites
    for q in order:
        depth[vi[q], ui[q]] = z[q]
        shade[vi[q], ui[q]] = lam[q]
    valid = np.isfinite(depth)
    if valid.sum() < 50:
        return np.zeros((H, W, 3), np.uint8)
    lo, hi = np.quantile(depth[valid], [0.05, 0.95])
    dep = 1.0 - np.clip((depth[valid] - lo) / max(hi - lo, 1e-6), 0, 1)
    img = np.zeros((H, W), np.float32)
    img[valid] = 0.25 + 0.75 * shade[valid] * (0.5 + 0.5 * dep)
    # fill holes with the nearest valid pixel
    ind = distance_transform_edt(~valid, return_distances=False, return_indices=True)
    img = img[tuple(ind)]
    img = cv2.GaussianBlur(img, (3, 3), 0)
    return np.stack([np.clip(img * 255, 0, 255).astype(np.uint8)] * 3, -1)


def to_vggt(img, size=518):
    im = Image.fromarray(img).convert('RGB')
    w, h = im.size
    m = max(w, h)
    canvas = Image.new('RGB', (m, m), (0, 0, 0))
    canvas.paste(im, ((m - w) // 2, (m - h) // 2))
    canvas = canvas.resize((size, size), Image.BICUBIC)
    x = np.array(canvas).astype(np.float32) / 255.0
    return torch.from_numpy(x).permute(2, 0, 1)


def rot_err(Ra, Rb):
    c = np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1)
    return float(np.degrees(np.arccos(c)))


def main():
    sys.path.insert(0, '/home/data/return/paper_exam/vggt')
    from vggt.models.vggt import VGGT
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    roo = '/home/data/return/paper_exam/datasets'
    p = json.load(open('idea-stage/pilots/hard7_pairs.json'))[0]
    base = f'{roo}/{p["ds"]}/data/{p["scene"]}'
    img = np.array(Image.open(f'{base}/{p["image"]}').convert('RGB'))
    K = np.loadtxt(f'{base}/camera-intrinsics.txt')
    cloud = np.load(f'{base}/{p["cloud"]}')
    T = np.array(json.load(open('idea-stage/pilots/hard7_meta.json'))[
        f'{p["ds"]}|{p["scene"]}|{p["image"]}|{p["cloud"]}'], float)
    H, W = img.shape[:2]

    model = VGGT()
    model.load_state_dict(torch.load('/home/data/return/paper_exam/vggt/model.pt',
                                     map_location='cpu'))
    model.eval().cuda()

    # gravity axis for yaw perturbation (largest plane normal, as before)
    # largest plane by plain numpy RANSAC
    rng = np.random.default_rng(0)
    best = None
    for _ in range(600):
        i, j, k = rng.choice(len(cloud), 3, replace=False)
        nn = np.cross(cloud[j] - cloud[i], cloud[k] - cloud[i])
        ln = np.linalg.norm(nn)
        if ln < 1e-9:
            continue
        nn /= ln
        dd = -float(cloud[i] @ nn)
        cnt = int((np.abs(cloud @ nn + dd) < 0.02).sum())
        if best is None or cnt > best[0]:
            best = (cnt, nn, dd)
    _, n, d = best
    C = -T[:3, :3].T @ T[:3, 3]
    up = n if n @ C + d > 0 else -n
    Kx = np.array([[0, -up[2], up[1]], [up[2], 0, -up[0]], [-up[1], up[0], 0]])

    def yaw(th):
        return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * (Kx @ Kx)

    # normals via kNN PCA
    from scipy.spatial import cKDTree
    tr = cKDTree(cloud)
    _, idx = tr.query(cloud, k=16)
    Nb = np.zeros_like(cloud)
    for i, nb in enumerate(idx):
        Q = cloud[nb] - cloud[nb].mean(0)
        _, _, V = np.linalg.svd(Q, full_matrices=False)
        Nb[i] = V[-1]
    renders = {}
    for deg in (0, 30):
        R = yaw(np.deg2rad(deg)) @ T[:3, :3]
        t = yaw(np.deg2rad(deg)) @ T[:3, 3]
        renders[deg] = render_cloud(cloud, R, t, K, (H, W), normals=Nb)
        Image.fromarray(np.hstack([img, renders[deg]])).save(
            f'idea-stage/pilots/primitives_filtered/vggt_render_mit76_{deg}.png')

    out = {}
    for deg, ren in renders.items():
        x = torch.stack([to_vggt(img), to_vggt(ren)])
        x = x.unsqueeze(0)
        t0 = time.time()
        with torch.no_grad():
            with torch.autocast('cuda', dtype=torch.bfloat16):
                pred = model(x.cuda())
        dt = time.time() - t0
        E, I = pose_encoding_to_extri_intri(pred['pose_enc'], x.shape[-2:])
        E = E[0].float().cpu().numpy()          # (S,3,4)
        R1 = E[0, :, :3]
        R2 = E[1, :, :3]
        rel = rot_err(R1, R2)
        out[deg] = dict(rel_rot_deg=rel, time_s=dt,
                        R1=R1.tolist(), R2=R2.tolist())
        print(f'render yaw {deg}: VGGT relative rotation {rel:.2f} deg '
              f'({dt:.2f}s)', flush=True)
    json.dump(out, open('idea-stage/pilots/vggt_render_pilot.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
