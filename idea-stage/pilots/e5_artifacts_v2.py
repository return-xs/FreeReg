"""E5 v2 artifacts: instance-based image edges + surface-patch cloud edges.

Fixes from user feedback:
  - image edges must come from instance segmentation, not raw texture (a door
    with frosted glass is ONE instance, its glass texture is not an edge);
  - cloud edges must be junctions/outer boundaries of connected surface
    patches, not z-buffer holes that look like points floating on a plane.
"""
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree


ROOT = '/home/data/return/paper_exam/datasets'


def load_pair(p):
    base = f'{ROOT}/{p["ds"]}/data/{p["scene"]}'
    img = np.array(Image.open(f'{base}/{p["image"]}').convert('RGB'))
    K = np.loadtxt(f'{base}/camera-intrinsics.txt')
    cloud = np.load(f'{base}/{p["cloud"]}')
    T = np.array(json.load(open('idea-stage/pilots/hard7_meta.json'))[
        f'{p["ds"]}|{p["scene"]}|{p["image"]}|{p["cloud"]}'], float)
    return img, K, cloud, T


def image_edges_from_instances(masks, H, W, depth=None, dilate=1):
    """Instance boundaries plus depth-discontinuity edges *inside* instances.

    The mask contour gives the silhouette; the depth edges inside a mask give
    the internal geometric edges (e.g. the near edge of a bin's top face,
    which is a depth jump rather than a texture edge).
    """
    e = np.zeros((H, W), np.uint8)
    for m in masks:
        cnts, _ = cv2.findContours(m.astype(np.uint8),
                                   cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(e, cnts, -1, 1, 1)
    if depth is not None and len(masks):
        d = np.where(np.isfinite(depth), depth, np.nanmax(depth))
        ed = cv2.Canny(np.clip(d / d.max() * 255, 0, 255).astype(np.uint8), 40, 120) > 0
        union = np.zeros((H, W), bool)
        for m in masks:
            union |= m
        e[ed & union] = 1
    if dilate:
        e = cv2.dilate(e, np.ones((2 * dilate + 1, 2 * dilate + 1), np.uint8))
    return e > 0



def curved_region_edges(Pc, cand, radius=0.06, normal_deg=25, min_pts=200,
                        resid=0.02, alpha=0.10):
    """Region-grow non-planar points, fit a quadric, keep its alpha-shape boundary.

    This is aimed at objects like bins whose top/side is a curved surface and
    therefore never becomes a RANSAC plane.
    """
    from scipy.spatial import cKDTree, Delaunay, ConvexHull
    sel = cand
    if sel.sum() < min_pts:
        return np.zeros(len(Pc), bool)
    Q = Pc[sel]
    pc = __import__('open3d').geometry.PointCloud()
    pc.points = __import__('open3d').utility.Vector3dVector(Q)
    pc.estimate_normals(__import__('open3d').geometry.KDTreeSearchParamHybrid(
        radius=radius, max_nn=30))
    pc.orient_normals_towards_camera_location(np.zeros(3))
    N = np.asarray(pc.normals)
    tree = cKDTree(Q)
    nbrs = tree.query_ball_point(Q, radius)
    comp = -np.ones(len(Q), int)
    cid = 0
    cos_thr = np.cos(np.deg2rad(normal_deg))
    for st in range(len(Q)):
        if comp[st] >= 0:
            continue
        stack = [st]; comp[st] = cid
        while stack:
            i = stack.pop()
            for j in nbrs[i]:
                if comp[j] < 0 and abs(N[i] @ N[j]) >= cos_thr:
                    comp[j] = cid; stack.append(j)
        cid += 1
    out = np.zeros(len(Pc), bool)
    idxsel = np.nonzero(sel)[0]
    for c in range(cid):
        m = comp == c
        if m.sum() < min_pts:
            continue
        X = Q[m]
        cen = X.mean(0)
        _, _, V = np.linalg.svd(X - cen, full_matrices=False)
        e1, e2, e3 = V[0], V[1], V[2]
        u = (X - cen) @ e1; v = (X - cen) @ e2; w = (X - cen) @ e3
        A = np.stack([u*u, v*v, u*v, u, v, np.ones_like(u)], 1)
        coef, *_ = np.linalg.lstsq(A, w, rcond=None)
        res = np.abs(A @ coef - w)
        keep = res < resid
        if keep.sum() < min_pts:
            continue
        U = np.stack([u[keep], v[keep]], 1)
        try:
            tri = Delaunay(U)
        except Exception:
            continue
        a, b, cc = U[tri.simplices[:, 0]], U[tri.simplices[:, 1]], U[tri.simplices[:, 2]]
        la = np.linalg.norm(b - cc, axis=1); lb = np.linalg.norm(a - cc, axis=1)
        lc = np.linalg.norm(a - b, axis=1)
        area = 0.5 * np.abs((b[:, 0]-a[:, 0])*(cc[:, 1]-a[:, 1]) - (cc[:, 0]-a[:, 0])*(b[:, 1]-a[:, 1]))
        with np.errstate(divide='ignore', invalid='ignore'):
            cr = (la*lb*lc) / (4*np.maximum(area, 1e-12))
        simp = tri.simplices[cr < alpha]
        from collections import Counter
        ec = Counter()
        for t in simp:
            for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                ec[tuple(sorted(e))] += 1
        bnd = set()
        for e, n in ec.items():
            if n == 1:
                bnd.update(e)
        local = np.nonzero(keep)[0][list(bnd)]
        out[idxsel[m][local]] = True
    return out



def alpha_boundary_2d(Q, alpha=0.12):
    if len(Q) < 20:
        return np.zeros(len(Q), bool)
    from scipy.spatial import Delaunay
    from collections import Counter
    try:
        tri = Delaunay(Q)
    except Exception:
        return np.zeros(len(Q), bool)
    s = tri.simplices
    a, b, c = Q[s[:, 0]], Q[s[:, 1]], Q[s[:, 2]]
    la = np.linalg.norm(b - c, axis=1); lb = np.linalg.norm(a - c, axis=1)
    lc = np.linalg.norm(a - b, axis=1)
    ar = 0.5 * np.abs((b[:, 0]-a[:, 0])*(c[:, 1]-a[:, 1]) - (c[:, 0]-a[:, 0])*(b[:, 1]-a[:, 1]))
    with np.errstate(divide='ignore', invalid='ignore'):
        cr = (la*lb*lc) / (4*np.maximum(ar, 1e-12))
    s = s[cr < alpha]
    ec = Counter()
    for t in s:
        for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            ec[tuple(sorted(e))] += 1
    bnd = set()
    for e, n in ec.items():
        if n == 1:
            bnd.update(e)
    m = np.zeros(len(Q), bool); m[list(bnd)] = True
    return m


def lifted_object_edges(masks, classes, cloud, K, T, H, W):
    """Object boundaries in the cloud, obtained by lifting each image instance.

    For every non-structural instance we lift its mask into the cloud (with the
    candidate pose) and take the alpha-shape boundary of the lifted surface in
    its own PCA plane.  This is what captures a bin's top rectangle, which pure
    cloud segmentation cannot separate from the wall/floor at this sparsity.
    """
    Y = cloud @ T[:3, :3].T + T[:3, 3]
    z = Y[:, 2]
    u = np.round(K[0, 0] * Y[:, 0] / z + K[0, 2]).astype(int)
    v = np.round(K[1, 1] * Y[:, 1] / z + K[1, 2]).astype(int)
    inb = (z > 0.1) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    ui = np.clip(u, 0, W - 1); vi = np.clip(v, 0, H - 1)
    out = []
    for m, c in zip(masks, classes):
        if c in ('wall', 'floor', 'ceiling', 'door', 'whiteboard'):
            continue
        sel = inb & m[vi, ui]
        P = cloud[sel]
        if len(P) < 80:
            continue
        cen = P.mean(0)
        _, _, V = np.linalg.svd(P - cen, full_matrices=False)
        Q = np.stack([(P - cen) @ V[0], (P - cen) @ V[1]], 1)
        b = alpha_boundary_2d(Q)
        if b.sum() < 8:
            continue
        out.append(P[b])
    return np.vstack(out) if out else np.zeros((0, 3))


def ransac_planes(P, n_planes=8, thresh=0.02, iters=400, min_pts=200, seed=0):
    rng = np.random.default_rng(seed)
    Q = P.copy()
    out = []
    for _ in range(n_planes):
        if len(Q) < min_pts:
            break
        best = None
        for _ in range(iters):
            i, j, k = rng.choice(len(Q), 3, replace=False)
            n = np.cross(Q[j] - Q[i], Q[k] - Q[i])
            nn = np.linalg.norm(n)
            if nn < 1e-9:
                continue
            n /= nn
            d = -float(Q[i] @ n)
            inl = np.abs(Q @ n + d) < thresh
            if best is None or inl.sum() > best[0]:
                best = (int(inl.sum()), n, d, inl)
        if best is None or best[0] < min_pts:
            break
        _, n, d, inl = best
        out.append((n, d))
        Q = Q[~inl]
    return out


def cloud_surface_edges(cloud, voxel=0.02, plane_thr=0.02, junction_thr=0.03,
                        min_patch=200):
    """Cloud edges = junctions between planes + the outer boundary of each
    planar surface patch.  No z-buffer, no floating points: every edge point
    must have surface support around it.
    """
    import open3d as o3d
    from scipy.spatial import cKDTree
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(cloud)
    pc = pc.voxel_down_sample(voxel)
    Pc = np.asarray(pc.points)
    tree3 = cKDTree(Pc)
    planes = ransac_planes(Pc)
    if not planes:
        return Pc, np.full(len(Pc), -1), np.zeros(len(Pc), bool)
    # merge near-coplanar planes (same surface split by RANSAC)
    groups = []            # list of (n, d)
    for n, d in planes:
        placed = False
        for gi, (gn, gd) in enumerate(groups):
            if abs(n @ gn) > 0.98 and abs(d - gd) < 0.05:
                placed = True
                break
        if not placed:
            groups.append((n, d))
    D = np.stack([np.abs(Pc @ n + d) for n, d in groups], 1)
    lab = D.argmin(1)
    lab[D.min(1) > plane_thr] = -1
    planes = groups
    edge = np.zeros(len(Pc), bool)
    # (a) junctions: close to two different planes
    srt = np.sort(D, 1)
    second = D.copy()
    second[np.arange(len(Pc)), lab.clip(0)] = np.inf
    second_min = second.min(1)
    # junction: close to a second plane AND the two planes are not parallel
    if len(planes) > 1:
        second_idx = np.argsort(D, 1)[:, 1]
        ang = np.array([np.degrees(np.arccos(np.clip(abs(planes[lab[i]][0] @
                                                        planes[second_idx[i]][0]), -1, 1)))
                        for i in range(len(Pc))])
        edge |= (lab >= 0) & (second_min < junction_thr) & (ang > 30)
    # (b) outer boundary of each plane patch, but drop the two largest planes
    # (floor / wall) whose outer boundary is just the scan extent
    counts = [int((lab == i).sum()) for i in range(len(planes))]
    skip = set(np.argsort(counts)[-2:].tolist())
    for pi in range(len(planes)):
        if pi in skip:
            continue
        inl = lab == pi
        if inl.sum() < min_patch:
            continue
        n, d = planes[pi]
        e1 = np.cross(n, [0., 0., 1.])
        if np.linalg.norm(e1) < 1e-3:
            e1 = np.cross(n, [1., 0., 0.])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(n, e1)
        Q = np.stack([Pc[inl] @ e1, Pc[inl] @ e2], 1)
        # alpha-shape boundary of the planar patch
        from scipy.spatial import Delaunay
        if len(Q) < 20:
            continue
        try:
            from scipy.spatial import ConvexHull
            area = float(ConvexHull(Q).volume)   # 2D hull "volume" = area
        except Exception:
            area = 0.0
        if area > 1.5:      # large surfaces (floor/wall): no outer boundary
            continue
        tri = Delaunay(Q)
        simp = tri.simplices
        # circumradius filter
        a, b, c = Q[simp[:, 0]], Q[simp[:, 1]], Q[simp[:, 2]]
        la = np.linalg.norm(b - c, axis=1)
        lb = np.linalg.norm(a - c, axis=1)
        lc = np.linalg.norm(a - b, axis=1)
        area = 0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) -
                            (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1]))
        with np.errstate(divide='ignore', invalid='ignore'):
            cr = (la * lb * lc) / (4 * np.maximum(area, 1e-12))
        keep_t = cr < 0.10
        simp = simp[keep_t]
        from collections import Counter
        ecnt = Counter()
        for t in simp:
            for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                ecnt[tuple(sorted(e))] += 1
        bnd = set()
        for e, cnt in ecnt.items():
            if cnt == 1:
                bnd.update(e)
        b = np.zeros(len(Q), bool)
        for i in bnd:
            b[i] = True
        idx = np.nonzero(inl)[0][b]
        edge[idx] = True
    # (c) curved / object surfaces: points on small planes or on no plane
    obj_planes = []
    for pi in range(len(planes)):
        inl = lab == pi
        if inl.sum() < 80:
            continue
        n, d = planes[pi]
        e1 = np.cross(n, [0., 0., 1.])
        if np.linalg.norm(e1) < 1e-3:
            e1 = np.cross(n, [1., 0., 0.])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(n, e1)
        Q = np.stack([Pc[inl] @ e1, Pc[inl] @ e2], 1)
        try:
            from scipy.spatial import ConvexHull
            area = float(ConvexHull(Q).volume)
        except Exception:
            area = 0.0
        if area < 1.5:
            obj_planes.append(pi)
    cand = (lab < 0) | np.isin(lab, obj_planes)
    edge |= curved_region_edges(Pc, cand)
    # surface support: keep only points with enough 3D neighbours
    support = np.array([len(tree3.query_ball_point(q, 0.08)) for q in Pc])
    edge &= support >= 8
    return Pc, lab, edge


OUT = 'idea-stage/pilots/e5v2'

VOCAB = {
    'mit_76_studyroom': ['trash can', 'plastic bag', 'door', 'whiteboard', 'wall', 'floor'],
    'hotel_umd': ['towel', 'ceiling light', 'door', 'wall', 'floor'],
    'brown_cogsci_1': ['chair', 'table', 'wall', 'floor'],
    'brown_cs_2': ['table', 'monitor', 'chair', 'door', 'wall', 'floor'],
    'scene0457_01': ['bed', 'cabinet', 'dresser', 'nightstand', 'wall', 'floor'],
}


def main():
    os.makedirs(OUT, exist_ok=True)
    pairs = json.load(open('idea-stage/pilots/hard7_pairs.json'))
    rows = []
    for pi, p in enumerate(pairs):
        img, K, cloud, T = load_pair(p)
        H, W = img.shape[:2]
        mm = np.load(f'{OUT}/masks/{pi}.npz', allow_pickle=True)
        masks = mm['masks']
        da3 = np.load(f'idea-stage/pilots/da3_depth/{pi}.npy')
        e_img = image_edges_from_instances(masks, H, W, depth=da3)
        Pc, patch, edge = cloud_surface_edges(cloud)
        Xe = Pc[edge]
        # project cloud edge points (world) into the image
        Yc = Xe @ T[:3, :3].T + T[:3, 3]
        z = Yc[:, 2]
        u = K[0, 0] * Yc[:, 0] / np.maximum(z, 1e-6) + K[0, 2]
        v = K[1, 1] * Yc[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
        ok = (z > 0.1) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        ep = np.stack(np.nonzero(e_img)[::-1], 1)
        d = np.full(len(u), 1e9)
        if ok.sum() and len(ep):
            d[ok], _ = cKDTree(ep).query(np.stack([u[ok], v[ok]], 1), k=1)
        align5 = float(np.mean(d[ok] <= 5)) if ok.any() else 0.0
        align10 = float(np.mean(d[ok] <= 10)) if ok.any() else 0.0
        obj_e = lifted_object_edges(masks, mm['classes'], cloud, K, T, H, W)
        Ye = obj_e @ T[:3, :3].T + T[:3, 3] if len(obj_e) else np.zeros((0, 3))
        if len(obj_e):
            uo = K[0, 0] * Ye[:, 0] / Ye[:, 2] + K[0, 2]
            vo = K[1, 1] * Ye[:, 1] / Ye[:, 2] + K[1, 2]
            o_ok = (Ye[:, 2] > 0) & (uo >= 0) & (uo < W) & (vo >= 0) & (vo < H)
        else:
            uo = np.zeros(0); vo = np.zeros(0); o_ok = np.zeros(0, bool)
        np.savez_compressed(
            f'{OUT}/{pi}.npz', image=img, cloud=cloud, patch=patch,
            obj_edge_3d=obj_e, obj_edge_uv=np.stack([uo, vo], 1) if len(uo) else np.zeros((0, 2)),
            obj_edge_ok=o_ok,
            edge_cloud=edge, edge_img=e_img, proj_uv=np.stack([u, v], 1),
            proj_ok=ok, proj_dist=d, cloud_pts=Pc, K=K, T=T,
            n_inst=int(len(masks)))
        rows.append(dict(pair=pi, tag=f"{p['ds']}_{p['scene']}_{p['image']}",
                         n_inst=int(len(masks)), n_img_edge=int(e_img.sum()),
                         n_cloud_edge=int(edge.sum()), align5=align5,
                         align10=align10))
        print(json.dumps(rows[-1]), flush=True)
    json.dump(rows, open(f'{OUT}/summary.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
