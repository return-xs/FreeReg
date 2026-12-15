"""DINOv2 feature clustering as an image-instance proxy, with 3D instance
overlay and oracle matching on three representative pairs.

This is not SAM; it is a training-free semantic-ish region grouping. The point
is to make the instance step visible while SAM weights are unavailable.
"""
import json
import sys

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
import torch
from PIL import Image
from sklearn.cluster import MiniBatchKMeans

sys.path.insert(0, '/home/data/return/paper_exam/ICL-I2PReg')
from transformer.dinov2 import vit_large  # noqa: E402

DINO_CKPT = '/home/data/return/paper_exam/UniCorrn/pretrained_models/dinov2_vitl14_pretrain.pth'
R7 = '/home/data/return/paper_exam/datasets/7Scenes'
RS = '/home/data/return/paper_exam/datasets/sun3d_gen'


def load_dino():
    m = vit_large(patch_size=14, img_size=518, block_chunks=0)
    sd = torch.load(DINO_CKPT, map_location='cpu')
    m.load_state_dict(sd, strict=False)
    m.eval().cuda()
    return m


def dino_features(model, img, size=518):
    pil = Image.fromarray(img).convert('RGB').resize((size, size))
    x = np.array(pil).astype(np.float32) / 255.
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    x = (x - mean) / std
    x = torch.from_numpy(x).permute(2, 0, 1)[None].float().cuda()
    with torch.no_grad():
        f = model.forward_features(x)
    patch = f['x_norm_patchtokens'][0].cpu().numpy()
    g = int(round(patch.shape[0] ** 0.5))
    return patch.reshape(g, g, -1), g


def project(X, K, T):
    Y = X @ T[:3, :3].T + T[:3, 3]
    z = Y[:, 2]
    u = K[0, 0] * Y[:, 0] / np.maximum(z, 1e-6) + K[0, 2]
    v = K[1, 1] * Y[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
    return u, v, z


def viz_pair(model, name, img, K, cloud, T, out):
    feat, g = dino_features(model, img)
    flat = feat.reshape(-1, feat.shape[-1])
    km = MiniBatchKMeans(n_clusters=10, random_state=0, batch_size=256, n_init=3)
    lab = km.fit_predict(flat)
    lab_grid = lab.reshape(g, g)
    # upsample labels to image size
    seg = cv2.resize(lab_grid.astype(np.int32), (img.shape[1], img.shape[0]),
                     interpolation=cv2.INTER_NEAREST)
    rng = np.random.default_rng(0)
    colors = rng.integers(40, 255, size=(10, 3)).astype(np.uint8)
    overlay = colors[seg]
    vis = (0.55 * img + 0.45 * overlay).astype(np.uint8)
    # 3D clusters
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(cloud)
    pc = pc.voxel_down_sample(0.02)
    pts = np.asarray(pc.points)
    rp = o3d.geometry.PointCloud()
    rp.points = o3d.utility.Vector3dVector(pts)
    lab3 = np.array(rp.cluster_dbscan(eps=0.08, min_points=30, print_progress=False))
    matches = []
    for c in range(lab3.max() + 1):
        m = lab3 == c
        if m.sum() < 80:
            continue
        P = pts[m]
        u, v, z = project(P, K, T)
        ok = (z > 0) & (u >= 0) & (u < img.shape[1]) & (v >= 0) & (v < img.shape[0])
        if ok.sum() < 20:
            continue
        ss = seg[v[ok].astype(int), u[ok].astype(int)]
        vals, cnts = np.unique(ss, return_counts=True)
        j = int(vals[np.argmax(cnts)])
        frac = float(cnts.max() / cnts.sum())
        ys, xs = np.nonzero(seg == j)
        if len(xs) == 0:
            continue
        for uu, vv in zip(u[ok][::2], v[ok][::2]):
            cv2.circle(vis, (int(uu), int(vv)), 1, (255, 255, 255), -1)
        a = (int(u[ok].mean()), int(v[ok].mean()))
        b = (int(xs.mean()), int(ys.mean()))
        col = (0, 255, 0) if frac >= 0.3 else (255, 0, 0)
        cv2.line(vis, a, b, col, 2)
        cv2.putText(vis, f'{frac:.2f}', a, cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    col, 1)
        matches.append(dict(cluster=int(c), seg=int(j), frac=frac,
                            npts=int(m.sum()),
                            seg_centroid=[float(xs.mean()), float(ys.mean())],
                            cluster_centroid=[float(u[ok].mean()), float(v[ok].mean())]))
    Image.fromarray(vis).save(f'{out}/{name}_dino.png')
    # 3D plot
    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(pts[::3, 0], pts[::3, 1], pts[::3, 2], s=1, c='lightgray')
    for c in range(lab3.max() + 1):
        m = lab3 == c
        if m.sum() < 80:
            continue
        P = pts[m]
        ax.scatter(P[::2, 0], P[::2, 1], P[::2, 2], s=2)
    ax.set_title(f'{name}: DINO clusters + 3D DBSCAN')
    ax.set_box_aspect((1, 1, 1))
    plt.tight_layout(); plt.savefig(f'{out}/{name}_dino_cloud.png', dpi=150)
    plt.close(fig)
    return dict(name=name, nseg=10, matches=matches,
                image=f'{out}/{name}_dino.png',
                cloud=f'{out}/{name}_dino_cloud.png')


def main():
    import os
    out = 'idea-stage/pilots/d0_dino'
    os.makedirs(out, exist_ok=True)
    model = load_dino()
    rows = []
    # mit_76
    p = json.load(open('idea-stage/pilots/hard7_pairs.json'))[0]
    base = f'{RS}/data/{p["scene"]}'
    img = np.array(Image.open(f'{base}/{p["image"]}'))
    K = np.loadtxt(f'{base}/camera-intrinsics.txt')
    cloud = np.load(f'{base}/{p["cloud"]}')
    T = np.array(json.load(open('idea-stage/pilots/hard7_meta.json'))[
        f'{p["ds"]}|{p["scene"]}|{p["image"]}|{p["cloud"]}'], float)
    rows.append(viz_pair(model, 'mit76', img, K, cloud, T, out))
    # two 7Scenes pairs
    d = json.load(open('idea-stage/pilots/d0_12pairs.json'))
    want = [('heads', 'heads/seq-01/color_018.png'), ('stairs', 'stairs/seq-01/color_012.png')]
    for sc, im in want:
        hit = [x for x in d['pos'] + d['neg'] if x['image_file'] == im]
        if not hit:
            continue
        x = hit[0]
        base = f'{R7}/data'
        img = np.array(Image.open(f'{base}/{x["image_file"]}'))
        K = np.loadtxt(f'{base}/{x["scene"]}/camera-intrinsics.txt')
        cloud = np.load(f'{base}/{x["cloud_file"]}')
        T = np.array(x['T'], float)
        rows.append(viz_pair(model, sc + '_' + im.split('/')[-1].replace('.png', ''),
                             img, K, cloud, T, out))
    json.dump(rows, open(f'{out}/summary.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
