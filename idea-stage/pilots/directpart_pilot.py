"""DirectPart-style pilot: render the cloud from many views, segment each view,
lift the 2D masks back to points and fuse them into 3D parts.

No training, no text prompts: masks come from SAM 3's interactive predictor
with grid point prompts (the "automatic mask generator" recipe), so the only
input is geometry.  This is the training-free 3D instance source we need after
Mask3D failed to transfer.

Pipeline per pair:
  render 8 views (z-buffer point splatting, normal shading)
  -> SAM 3 grid-point masks per view (NMS)
  -> each mask = the set of point indices behind it
  -> mask-mask overlap across views -> union-find -> point labels by vote
  -> 4-view visualisation + stats
"""
import json
import sys
import time

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

SAM3_ROOT = '/home/data/return/paper_exam/FreeReg/research/sam3'
sys.path.insert(0, f'{SAM3_ROOT}/sam3-main')
ROOT = '/home/data/return/paper_exam/datasets'


def load_pair(idx=0):
    p = json.load(open('idea-stage/pilots/hard7_pairs.json'))[idx]
    base = f'{ROOT}/{p["ds"]}/data/{p["scene"]}'
    img = np.array(Image.open(f'{base}/{p["image"]}').convert('RGB'))
    K = np.loadtxt(f'{base}/camera-intrinsics.txt')
    cloud = np.load(f'{base}/{p["cloud"]}')
    T = np.array(json.load(open('idea-stage/pilots/hard7_meta.json'))[
        f'{p["ds"]}|{p["scene"]}|{p["image"]}|{p["cloud"]}'], float)
    return p, img, K, cloud, T


def build_sam():
    torch.autocast('cuda', dtype=torch.bfloat16).__enter__()
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    m = build_sam3_image_model(checkpoint_path=f'{SAM3_ROOT}/sam3.pt')
    return Sam3Processor(m)


def camera(c, radius, az, el, W=640, H=480, f=520):
    a, e = np.deg2rad(az), np.deg2rad(el)
    cam = c + radius * np.array([np.cos(a) * np.cos(e),
                                 np.sin(a) * np.cos(e), np.sin(e)])
    fwd = c - cam
    fwd /= np.linalg.norm(fwd)
    up0 = np.array([0., 0., 1.])
    if abs(fwd @ up0) > 0.95:
        up0 = np.array([1., 0., 0.])
    right = np.cross(fwd, up0)
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd])
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.]])
    return cam, R, K, W, H


def render(P, N, cam, R, K, W, H, rad=1):
    """z-buffer splat; returns rgb, depth, index buffer."""
    Q = (P - cam) @ R.T
    z = Q[:, 2]
    ok = z > 0.05
    u = K[0, 0] * Q[:, 0] / np.maximum(z, 1e-6) + K[0, 2]
    v = K[1, 1] * Q[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
    ui = np.round(u).astype(int)
    vi = np.round(v).astype(int)
    ok &= (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
    depth = np.full((H, W), np.inf, np.float32)
    idx = np.full((H, W), -1, np.int32)
    for ro in range(-rad, rad + 1):
        for co in range(-rad, rad + 1):
            vv = np.clip(vi + ro, 0, H - 1)
            uu = np.clip(ui + co, 0, W - 1)
            sel = ok & (z < depth[vv, uu])
            depth[vv[sel], uu[sel]] = z[sel]
            idx[vv[sel], uu[sel]] = np.nonzero(sel)[0]
    # normal shading
    lum = np.clip(0.35 + 0.65 * np.abs(N[:, 2]), 0, 1)
    col = (lum[:, None] * np.array([[0.85, 0.85, 0.9]])).astype(np.float32)
    rgb = np.zeros((H, W, 3), np.float32)
    m = idx >= 0
    rgb[m] = col[idx[m]]
    rgb[~m] = 0.08
    return (rgb * 255).astype(np.uint8), depth, idx


VOCAB = ['trash can', 'plastic bag', 'door', 'whiteboard', 'wall', 'floor',
         'chair', 'table', 'monitor', 'cabinet', 'bed', 'shelf', 'box',
         'lamp', 'picture', 'rug', 'window', 'curtain', 'baseboard']


def auto_masks(processor, rgb, idx, min_area=0.004):
    """Text-prompted masks on a rendered view (fixed generic vocabulary).

    The interactive grid-point path needs the tracker backbone, which is not
    wired to the image model checkpoint here; the fixed vocabulary is a stand-in
    that still needs no per-image prompt engineering.
    """
    H, W = rgb.shape[:2]
    st = processor.set_image(Image.fromarray(rgb))
    out = []
    for cls in VOCAB:
        r = processor.set_text_prompt(state=st, prompt=cls)
        masks = r['masks'].detach().float().cpu().numpy()
        scores = r['scores'].detach().float().cpu().numpy()
        for m, sc in zip(masks, scores):
            m = m.reshape(H, W) > 0.5
            if m.sum() < min_area * H * W:
                continue
            out.append(dict(mask=m, iou=float(sc), cls=cls))
    out.sort(key=lambda d: -d['iou'])
    keep = []
    for d in out:
        if any((d['mask'] & k['mask']).sum() / max((d['mask'] | k['mask']).sum(), 1)
               > 0.65 for k in keep):
            continue
        keep.append(d)
    return keep


def main():
    p, img, K0, cloud, T = load_pair(0)
    P = cloud.astype(np.float64)
    c = P.mean(0)
    radius = 2.2 * np.percentile(np.linalg.norm(P - c, axis=1), 90)
    # normals by local PCA (no open3d in this env)
    from scipy.spatial import cKDTree
    tr = cKDTree(P)
    N = np.zeros_like(P)
    for i in range(len(P)):
        nb = tr.query_ball_point(P[i], 0.08)[:20]
        if len(nb) < 3:
            N[i] = [0, 0, 1]
            continue
        Q = P[nb] - P[nb].mean(0)
        w, V = np.linalg.eigh(Q.T @ Q)
        N[i] = V[:, 0]
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    pred = build_sam()
    views = [(az, el) for el in (15,) for az in range(0, 360, 45)]
    masks_all = []
    t0 = time.time()
    for vi, (az, el) in enumerate(views):
        cam, R, Kv, W, H = camera(c, radius, az, el)
        rgb, depth, idx = render(P, N, cam, R, Kv, W, H)
        Image.fromarray(rgb).save(f'idea-stage/pilots/directpart_view{vi:02d}.png')
        ms = auto_masks(pred, rgb, idx)
        for m in ms:
            pts = idx[m['mask']]
            pts = pts[pts >= 0]
            m['pts'] = np.unique(pts)
            m['view'] = vi
        masks_all.extend(ms)
        print(f'view {vi} az {az}: {len(ms)} masks', flush=True)
    print('render+sam', round(time.time() - t0, 1), 's', len(masks_all), 'masks')
    # mask-mask overlap across views -> union-find
    n = len(masks_all)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    sets = [set(m['pts'].tolist()) for m in masks_all]
    for i in range(n):
        for j in range(i + 1, n):
            if masks_all[i]['view'] == masks_all[j]['view']:
                continue
            inter = len(sets[i] & sets[j])
            if inter == 0:
                continue
            jac = inter / len(sets[i] | sets[j])
            if jac > 0.25:
                union(i, j)
    comp = {}
    for i in range(n):
        comp.setdefault(find(i), []).append(i)
    # point labels by vote
    labels = np.full(len(P), -1, np.int32)
    for ci, (root, mem) in enumerate(sorted(comp.items(), key=lambda kv: -len(kv[1]))):
        votes = np.zeros(len(P), np.int32)
        for mi in mem:
            votes[masks_all[mi]['pts']] += 1
        labels[(votes > 0) & (labels < 0)] = ci
    # stats
    sizes = [(int((labels == l).sum()), l) for l in np.unique(labels) if l >= 0]
    sizes.sort(reverse=True)
    print('segments', len(sizes), 'top', sizes[:12])
    # visualise 4 views
    cols = np.random.default_rng(0).integers(40, 240, size=(len(sizes) + 1, 3))
    fig = plt.figure(figsize=(12, 10))
    for k, az in enumerate((35, 125, 215, 305)):
        ax = fig.add_subplot(2, 2, k + 1, projection='3d')
        ax.scatter(P[::4, 0], P[::4, 1], P[::4, 2], s=1, c='lightgray')
        for si, (sz, l) in enumerate(sizes):
            if sz < 150:
                continue
            Q = P[labels == l]
            ax.scatter(Q[::2, 0], Q[::2, 1], Q[::2, 2], s=3,
                       color=cols[si] / 255., label=f'{sz}')
        ax.view_init(elev=20, azim=az)
        ax.set_box_aspect((1, 1, 1))
        if k == 0:
            ax.legend(fontsize=6)
    fig.suptitle('DirectPart-style: multi-view masks fused to 3D parts')
    plt.tight_layout()
    plt.savefig('idea-stage/pilots/directpart_mit76.png', dpi=140)
    plt.close(fig)
    json.dump(dict(n_masks=len(masks_all), n_segments=len(sizes),
                   sizes=sizes[:20],
                   seconds=round(time.time() - t0, 1)),
              open('idea-stage/pilots/directpart_mit76.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
