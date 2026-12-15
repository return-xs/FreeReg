"""E5 artifacts: edges, two-sided depth relations, and the GT-pose edge match.

For each hard pair this writes one npz + one preview dir used by the per-pair
notebooks:
  - image, DA3 depth, GT-pose rendered depth (inpainted), rendered gray;
  - image edges (RGB + depth), cloud edges (from the inpainted render);
  - projected cloud edges and their distance to image edges;
  - two-sided depth contrast for every cloud edge pixel (near/far relation).

The first E5 metric is the edge alignment rate and the consistency of the
near/far relation between the two modalities.
"""
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

sys.path.insert(0, 'idea-stage/pilots')
import cn_crossmodal_pilot as P  # noqa: E402

OUT = 'idea-stage/pilots/e5'
AZ = 'idea-stage/pilots/e5_artifacts.json'



def image_edges_from_instances(inst, H, W, dilate=1):
    """Image edges = boundaries of SAM 3 instance masks (texture inside is ignored)."""
    e = np.zeros((H, W), np.uint8)
    for it in inst:
        cnts, _ = cv2.findContours(it['mask'].astype(np.uint8),
                                   cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(e, cnts, -1, 1, 1)
    if dilate:
        e = cv2.dilate(e, np.ones((2 * dilate + 1, 2 * dilate + 1), np.uint8))
    return e > 0


def cloud_surface_edges(cloud, voxel=0.02, radius=0.06, normal_deg=25, min_patch=150):
    """Cloud edges = boundaries between connected smooth surface patches.

    Region-grow on normals first, then keep points whose neighbourhood contains
    at least two substantial patches (surface junction) or that lie on the
    outer boundary of a patch but still have surface support.  This removes the
    "points floating around a plane" produced by z-buffer holes.
    """
    import open3d as o3d
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(cloud)
    pc = pc.voxel_down_sample(voxel)
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=30))
    pc.orient_normals_towards_camera_location(np.zeros(3))
    P = np.asarray(pc.points)
    N = np.asarray(pc.normals)
    from scipy.spatial import cKDTree
    tree = cKDTree(P)
    nbrs = tree.query_ball_point(P, radius)
    patch = -np.ones(len(P), int)
    pid = 0
    cos_thr = np.cos(np.deg2rad(normal_deg))
    for s in range(len(P)):
        if patch[s] >= 0:
            continue
        stack = [s]
        patch[s] = pid
        while stack:
            i = stack.pop()
            for j in nbrs[i]:
                if patch[j] >= 0:
                    continue
                if abs(N[i] @ N[j]) >= cos_thr:
                    patch[j] = pid
                    stack.append(j)
        pid += 1
    sizes = np.bincount(patch)
    keep = np.isin(patch, np.nonzero(sizes >= min_patch)[0])
    edge = np.zeros(len(P), bool)
    for i in range(len(P)):
        if not keep[i]:
            continue
        js = [j for j in nbrs[i] if keep[j]]
        if len(js) < 5:
            continue
        labs, cnts = np.unique(patch[js], return_counts=True)
        big = cnts >= max(3, 0.1 * len(js))
        if big.sum() >= 2:
            edge[i] = True
        else:
            same = (patch[js] == patch[i]).sum()
            if same < 0.6 * len(js):
                edge[i] = True
    return P, patch, edge


def edge_map(g, lo=50, hi=150):
    return cv2.Canny(g.astype(np.uint8), lo, hi) > 0


def side_contrast(depth, ys, xs, step=3):
    """Depth on the two sides of an edge point (perpendicular to local gradient)."""
    gy, gx = np.gradient(depth)
    n = np.stack([gx[ys, xs], gy[ys, xs]], 1)
    nn = np.linalg.norm(n, axis=1, keepdims=True)
    n = n / np.maximum(nn, 1e-6)
    H, W = depth.shape
    out = []
    for sgn in (-1, 1):
        x2 = np.clip(np.round(xs + sgn * step * n[:, 0]).astype(int), 0, W - 1)
        y2 = np.clip(np.round(ys + sgn * step * n[:, 1]).astype(int), 0, H - 1)
        out.append(depth[y2, x2])
    a, b = out
    return a, b


def side_contrast_pair(depth_ref, depth_other, ys, xs, step=3):
    """Two-sided depth contrast of TWO maps sampled on the SAME sides.

    `side_contrast` picks each map's own gradient direction, so when the two
    maps have opposite gradients the "+step" sample lands on opposite physical
    sides of the edge and the sign comparison is meaningless.  Here the
    direction is fixed by `depth_ref` (the synthesized candidate view) and both
    maps are sampled along it, so the log ratios are comparable.
    Returns (a_ref, b_ref, a_other, b_other).
    """
    gy, gx = np.gradient(depth_ref)
    n = np.stack([gx[ys, xs], gy[ys, xs]], 1)
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6)
    H, W = depth_ref.shape

    def samp(d):
        out = []
        for sgn in (-1, 1):
            x2 = np.clip(np.round(xs + sgn * step * n[:, 0]).astype(int), 0, W - 1)
            y2 = np.clip(np.round(ys + sgn * step * n[:, 1]).astype(int), 0, H - 1)
            out.append(d[y2, x2])
        return out

    a_r, b_r = samp(depth_ref)
    a_o, b_o = samp(depth_other)
    return a_r, b_r, a_o, b_o


def main():
    os.makedirs(OUT, exist_ok=True)
    pairs = json.load(open('idea-stage/pilots/hard7_pairs.json'))
    rows = []
    for pi, p in enumerate(pairs):
        img, K, cloud, T = P.load_pair(p)
        H, W = img.shape[:2]
        tag = f"{p['ds']}_{p['scene']}_{p['image'].replace('.png', '')}"
        da3 = np.load(f'idea-stage/pilots/da3_depth/{pi}.npy')
        da3f = np.where(np.isfinite(da3), da3, np.nanmax(da3))
        dr = P.render_depth(cloud, K, T, H, W, splat=2)
        mask = (~np.isfinite(dr)).astype(np.uint8) * 255
        d8 = np.where(np.isfinite(dr), dr, 0).astype(np.float32)
        din = cv2.inpaint(d8, mask, 3, cv2.INPAINT_NS)
        e_rgb = edge_map(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY))
        e_dpt = edge_map(np.clip(da3f / da3f.max() * 255, 0, 255))
        e_img = e_rgb | e_dpt
        e_cl = edge_map(np.clip(din / din.max() * 255, 0, 255))
        # cloud edge pixels -> 3D -> image (GT)
        ys, xs = np.nonzero(e_cl)
        z = din[ys, xs]
        Xc = np.stack([(xs - K[0, 2]) / K[0, 0] * z,
                       (ys - K[1, 2]) / K[1, 1] * z, z], 1)
        Xw = (Xc - T[:3, 3]) @ T[:3, :3]
        Yc = Xw @ T[:3, :3].T + T[:3, 3]
        ok = Yc[:, 2] > 0
        u = K[0, 0] * Yc[:, 0] / Yc[:, 2] + K[0, 2]
        v = K[1, 1] * Yc[:, 1] / Yc[:, 2] + K[1, 2]
        ok &= (u >= 0) & (u < W) & (v >= 0) & (v < H)
        ep = np.stack(np.nonzero(e_img)[::-1], 1)
        d = np.full(len(u), 1e9)
        if ok.sum() and len(ep):
            tree = cKDTree(ep)
            d[ok], _ = tree.query(np.stack([u[ok], v[ok]], 1), k=1)
        # near/far relation at cloud edges, and at the projected image location
        a_c, b_c = side_contrast(din, ys, xs)
        a_i, b_i = side_contrast(da3f, np.clip(np.round(v).astype(int), 0, H - 1),
                                 np.clip(np.round(u).astype(int), 0, W - 1))
        # compare normalised log contrast (scale-free)
        lc = np.log(np.maximum(a_c, 1e-6) / np.maximum(b_c, 1e-6))
        li = np.log(np.maximum(a_i, 1e-6) / np.maximum(b_i, 1e-6))
        good = ok & (d <= 5)
        if good.sum() > 10:
            # flip-invariant agreement of the near/far relation
            agree = np.mean(np.sign(lc[good]) == np.sign(li[good]))
            corr = float(np.corrcoef(lc[good], li[good])[0, 1]) \
                if np.std(lc[good]) > 1e-6 and np.std(li[good]) > 1e-6 else 0.0
        else:
            agree, corr = 0.0, 0.0
        np.savez_compressed(
            f'{OUT}/{pi}.npz',
            image=img, da3=da3, render_depth=din, edge_rgb=e_rgb,
            edge_depth=e_dpt, edge_img=e_img, edge_cloud=e_cl,
            cloud=cloud, proj_uv=np.stack([u, v], 1), proj_ok=ok,
            proj_dist=d, cloud_edge_3d=Xw, K=K, T=T)
        rows.append(dict(pair=pi, tag=tag, n_img_edge=int(e_img.sum()),
                         n_cloud_edge=int(e_cl.sum()),
                         align5=float(np.mean(d[ok] <= 5)) if ok.any() else 0.0,
                         align10=float(np.mean(d[ok] <= 10)) if ok.any() else 0.0,
                         relation_agree=float(agree), relation_corr=float(corr)))
        print(json.dumps(rows[-1]), flush=True)
    json.dump(rows, open(AZ, 'w'), indent=2)


if __name__ == '__main__':
    main()
