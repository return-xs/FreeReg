"""E5 v3 artifacts: object-only image edges + normal-crease cloud edges.

User feedback (2026-12-08):
  1) image side: do NOT add scene edges (floor/wall/whiteboard/door); the only
     matchable elements are the object instances, and the bin TOP must appear.
  2) cloud side: the bin must appear; the previous plane-based extractor left
     only the wall/floor corner.

Image edges  = contours of object instances (structural classes dropped)
               + depth-discontinuity edges inside those instances
               + RGB edges that coincide with a depth gradient (face creases)
               + long straight RGB lines inside instances (no-depth creases,
                 e.g. the shading boundary between two flat faces)
               + depth silhouette snapped within 5 px of the mask contour.
Cloud edges  = normal-deviation creases (max angle between a point normal and
               its neighbours), clustered and support-filtered.  This is a
               pose-free, geometry-only operator: bin top rims, vertical
               corners and face folds all light up without any image input.
"""
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

ROOT = '/home/data/return/paper_exam/datasets'
STRUCT = {'wall', 'floor', 'ceiling', 'door', 'whiteboard', 'window',
          'floor mat', 'carpet', 'curtain', 'blind'}


def load_pair(p):
    base = f'{ROOT}/{p["ds"]}/data/{p["scene"]}'
    img = np.array(Image.open(f'{base}/{p["image"]}').convert('RGB'))
    K = np.loadtxt(f'{base}/camera-intrinsics.txt')
    cloud = np.load(f'{base}/{p["cloud"]}')
    T = np.array(json.load(open('idea-stage/pilots/hard7_meta.json'))[
        f'{p["ds"]}|{p["scene"]}|{p["image"]}|{p["cloud"]}'], float)
    return img, K, cloud, T


def _snap_depth_silhouette(masks, H, W, depth):
    """Canny on monocular depth at a low threshold (silhouette of objects)."""
    d = np.where(np.isfinite(depth), depth, 0).astype(np.float32)
    d = cv2.GaussianBlur(d, (5, 5), 0)
    dn = np.clip(d / max(float(d.max()), 1e-6) * 255, 0, 255).astype(np.uint8)
    return cv2.Canny(dn, 20, 60) > 0, d


def image_edges_from_objects(masks, classes, H, W, rgb, depth=None, dilate=1):
    """Edges of object instances only (no scene edges), including object tops."""
    obj = [m for m, c in zip(masks, classes) if c not in STRUCT]
    fallback = False
    if not obj:
        # scene with no detected object: keep door / window frames as elements
        obj = [m for m, c in zip(masks, classes)
               if c not in ('floor', 'ceiling', 'wall', 'carpet', 'curtain')]
        fallback = len(obj) > 0
    if not obj:
        return np.zeros((H, W), bool), fallback
    union = np.zeros((H, W), bool)
    for m in obj:
        union |= m > 0
    cont = np.zeros((H, W), np.uint8)
    for m in obj:
        cnts, _ = cv2.findContours((m > 0).astype(np.uint8),
                                   cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(cont, cnts, -1, 1, 1)
    cont = cont > 0
    dist_c = distance_transform_edt(~cont)
    # low-frequency photometric edges: sigma=2 blur removes printed texture /
    # logos but keeps the shading boundary between two flat faces
    gray_lf = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (0, 0), 2)
    e_rgb = cv2.Canny(gray_lf, 25, 70) > 0
    # structural elements live on the object boundary: keep photometric/depth
    # edges only within 15 px of the instance contour (the object's top rim,
    # a bag fold that reaches the silhouette, a face crease anchored on it)
    e = cont.copy()
    inside = union & (dist_c <= 15)
    e |= e_rgb & inside
    if depth is not None:
        e_dep, _ = _snap_depth_silhouette(masks, H, W, depth)
        e |= e_dep & inside
    # long straight photometric lines anchored on the contour (face creases
    # that have no depth discontinuity, e.g. two flat faces of a bin)
    lines = cv2.HoughLinesP((e_rgb & union).astype(np.uint8), 1, np.pi / 360,
                            threshold=30, minLineLength=45, maxLineGap=6)
    if lines is not None:
        e8 = e.astype(np.uint8).copy()
        for l in lines:
            x1, y1, x2, y2 = l[0]
            if min(dist_c[y1, x1], dist_c[y2, x2]) > 15:
                continue
            ts = np.linspace(0, 1, 20)
            xs = np.clip((x1 * (1 - ts) + x2 * ts).astype(int), 0, W - 1)
            ys = np.clip((y1 * (1 - ts) + y2 * ts).astype(int), 0, H - 1)
            if union[ys, xs].mean() > 0.7:
                cv2.line(e8, (x1, y1), (x2, y2), 1, 1)
        e = e8 > 0
    if dilate:
        e = cv2.dilate(e.astype(np.uint8), np.ones((2 * dilate + 1,) * 2, np.uint8)) > 0
    return e, fallback


def cloud_crease_edges(P, r_norm=0.04, r_nb=0.05, ang_deg=45, std_deg=12,
                       min_frac=0.25, kmeans_it=5, min_support=10,
                       cluster_eps=0.06, min_cluster=5):
    """Pose-free crease detector on a point cloud.

    A crease is where two surfaces meet, so the neighbourhood normals split
    into TWO tight clusters whose means are far apart.  A single bad neighbour
    (or roughness) only widens one cone: it produces a large max angle but no
    second tight cluster.  That is why we fit two normal clusters and require
    both to be tight (std < std_deg) and to hold >= min_frac of the neighbours.
    """
    import open3d as o3d
    from sklearn.cluster import DBSCAN
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(P)
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(
        radius=r_norm, max_nn=30))
    N = np.asarray(pc.normals)
    tree = cKDTree(P)
    nb = tree.query_ball_point(P, r_nb)
    sup = np.array([len(x) for x in nb])
    cand = np.zeros(len(P), bool)
    score = np.zeros(len(P))
    for i, js in enumerate(nb):
        if len(js) < min_support:
            continue
        X = N[js].copy()
        m = X.mean(0)
        X *= np.sign(X @ m)[:, None]          # hemisphere-align the normals
        C = X - X.mean(0)
        try:
            _, _, V = np.linalg.svd(C, full_matrices=False)
        except Exception:
            continue
        proj = C @ V[0]
        lab = (proj > np.median(proj)).astype(int)
        cen = None
        for _ in range(kmeans_it):
            c0 = X[lab == 0].mean(0) if (lab == 0).any() else X[0]
            c1 = X[lab == 1].mean(0) if (lab == 1).any() else X[-1]
            cen = np.stack([c0, c1])
            cen /= np.linalg.norm(cen, axis=1, keepdims=True) + 1e-9
            lab = (X @ cen.T).argmax(1)
        ang = np.degrees(np.arccos(np.clip(cen[0] @ cen[1], -1, 1)))
        stds = []
        frs = []
        for j in range(2):
            sel = lab == j
            frs.append(sel.mean())
            if sel.sum() <= 1:
                stds.append(90.0)
            else:
                stds.append(np.degrees(
                    np.arccos(np.clip(X[sel] @ cen[j], -1, 1))).std())
        score[i] = ang
        if ang > ang_deg and max(stds) < std_deg and min(frs) >= min_frac:
            cand[i] = True
    if cand.sum() == 0:
        return np.zeros(len(P), bool), score
    lab = DBSCAN(eps=cluster_eps, min_samples=1).fit_predict(P[cand])
    # bincount over labels directly: sizes[0] is the noise bucket (-1), sizes[c]
    # is the size of cluster c.  bincount(lab+1) shifts everything by one and
    # silently drops / miscounts clusters.
    sizes = np.bincount(lab)
    idx = np.nonzero(cand)[0]
    keep = np.zeros(len(P), bool)
    for c in range(lab.max() + 1):
        if sizes[c] >= min_cluster:
            keep[idx[lab == c]] = True
    return keep, score


def canonical_view(cloud, T):
    """A view of the cloud that resembles the cloud's own scanner side."""
    c0 = cloud.mean(0)
    R = T[:3, :3]
    C = -R.T @ T[:3, 3]
    return c0, C


def project(X, K, T, W, H):
    Y = X @ T[:3, :3].T + T[:3, 3]
    z = Y[:, 2]
    u = K[0, 0] * Y[:, 0] / np.maximum(z, 1e-6) + K[0, 2]
    v = K[1, 1] * Y[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
    ok = (z > 0.1) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    return np.stack([u, v], 1), ok


OUT = 'idea-stage/pilots/e5v3'


def main():
    os.makedirs(OUT, exist_ok=True)
    pairs = json.load(open('idea-stage/pilots/hard7_pairs.json'))
    rows = []
    for pi, p in enumerate(pairs):
        img, K, cloud, T = load_pair(p)
        H, W = img.shape[:2]
        mm = np.load(f'idea-stage/pilots/e5v2/masks/{pi}.npz', allow_pickle=True)
        masks, classes = mm['masks'], [str(c) for c in mm['classes']]
        da3 = np.load(f'idea-stage/pilots/da3_depth/{pi}.npy')
        e_img, fallback = image_edges_from_objects(masks, classes, H, W, img, da3)
        edge, score = cloud_crease_edges(cloud)
        Xe = cloud[edge]
        uv, ok = project(Xe, K, T, W, H)
        ep = np.stack(np.nonzero(e_img)[::-1], 1)
        d = np.full(len(uv), 1e9)
        if ok.sum() and len(ep):
            d[ok], _ = cKDTree(ep).query(uv[ok], k=1)
        # visibility: drop crease points hidden behind another surface at GT
        from cn_crossmodal_pilot import render_depth
        dr = render_depth(cloud, K, T, H, W, splat=2) if len(uv) else np.zeros((H, W), np.float32)
        ui = np.clip(np.round(uv[:, 0]).astype(int), 0, W - 1) if len(uv) else np.zeros(0, int)
        vi = np.clip(np.round(uv[:, 1]).astype(int), 0, H - 1) if len(uv) else np.zeros(0, int)
        zc = (Xe @ T[:3, :3].T + T[:3, 3])[:, 2] if len(Xe) else np.zeros(0)
        if len(uv):
            vis = ok & ~(np.isfinite(dr[vi, ui]) & (zc > dr[vi, ui] + 0.05))
        else:
            vis = ok
        # fair measure: crease points that land on an object instance in the
        # image (structural creases are deliberately not in the image edges)
        objmask = np.zeros((H, W), bool)
        for m, c in zip(masks, classes):
            if c not in STRUCT:
                objmask |= m > 0
        objmask = cv2.dilate(objmask.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
        if len(uv):
            on_obj = vis & objmask[vi, ui]
        else:
            on_obj = vis.copy()
        align5 = float(np.mean(d[vis] <= 5)) if vis.any() else 0.0
        align10 = float(np.mean(d[vis] <= 10)) if vis.any() else 0.0
        align5_obj = float(np.mean(d[on_obj] <= 5)) if on_obj.any() else 0.0
        align10_obj = float(np.mean(d[on_obj] <= 10)) if on_obj.any() else 0.0
        np.savez_compressed(
            f'{OUT}/{pi}.npz', image=img, cloud=cloud, cloud_edge=edge,
            cloud_crease_score=score, edge_img=e_img, proj_uv=uv, proj_ok=ok,
            proj_vis=vis,
            proj_dist=d, K=K, T=T, n_inst=int(len(masks)),
            fallback=fallback)
        rows.append(dict(pair=pi, tag=f"{p['ds']}_{p['scene']}_{p['image']}",
                         n_img_edge=int(e_img.sum()),
                         n_cloud_edge=int(edge.sum()),
                         n_vis=int(vis.sum()), n_obj=int(on_obj.sum()),
                         align5=align5, align10=align10,
                         align5_obj=align5_obj, align10_obj=align10_obj,
                         fallback=fallback))
        print(json.dumps(rows[-1]), flush=True)
    json.dump(rows, open(f'{OUT}/summary.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
