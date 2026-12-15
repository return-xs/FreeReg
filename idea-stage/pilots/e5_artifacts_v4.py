"""E5 v4: structural edges for SPATIAL ANCHORING (user directive 2026-12-08).

The edge set is no longer "object instance outlines": it is whatever can anchor
the same 3D place in both modalities, with the same structural language.

Image side
  - contours of ALL instances, including wall / floor / whiteboard / door
    (contour pixels on the image border are dropped: they are FOV, not anchors);
  - depth-discontinuity edges over the whole image (object silhouettes,
    floor-wall and object-wall occlusion boundaries);
  - long straight lines on a sigma=2 blurred image (wall-wall corners, door
    frames, baseboards, table edges).  Blur removes print/logo texture, and the
    minimum length removes short fabric folds.
No per-pixel RGB edge map: that is what used to inject texture.

Cloud side
  - normal creases (as in v3);
  - plane junctions: points within 2 cm of two non-parallel planes
    (wall-wall corner, wall-floor line, table-wall contact).
"""
import json
import os
import sys

import cv2
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(__file__))
from e5_artifacts_v3 import load_pair, cloud_crease_edges, project  # noqa: E402

STRUCT = {'wall', 'floor', 'ceiling', 'door', 'whiteboard', 'window',
          'floor mat', 'carpet', 'curtain', 'blind'}


def ransac_planes_core(P, thr=0.012, max_planes=10, min_pts=300, iters=700, seed=0):
    """Sequential RANSAC planes on (a subsample of) P."""
    rng = np.random.default_rng(seed)
    Q = P if len(P) <= 15000 else P[rng.choice(len(P), 15000, replace=False)]
    out = []
    for _ in range(max_planes):
        if len(Q) < min_pts:
            break
        best = None
        for _ in range(iters):
            i, j, k = rng.choice(len(Q), 3, replace=False)
            n = np.cross(Q[j] - Q[i], Q[k] - Q[i])
            nn = np.linalg.norm(n)
            if nn < 1e-9:
                continue
            n = n / nn
            d = -float(Q[i] @ n)
            inl = np.abs(Q @ n + d) < thr
            if best is None or inl.sum() > best[0]:
                best = (int(inl.sum()), n, d, inl)
        if best is None or best[0] < min_pts:
            break
        out.append((best[1], best[2]))
        Q = Q[~best[3]]
    return out


def image_plane_edges(masks, classes, depth, K, min_pts=300, thr=0.02, seed=0):
    """Top/side face boundaries from monocular depth planes inside object masks.

    The black-bag bin's top rectangle is a plane change, not an RGB edge, so it
    is invisible to texture lines; lifting DA3 depth and splitting the instance
    into planes exposes it without any pose.
    """
    import numpy as np
    H, W = depth.shape
    out = np.zeros((H, W), np.uint8)
    STRUCT_LOCAL = {'wall', 'floor', 'ceiling', 'door', 'whiteboard', 'window'}
    rng = np.random.default_rng(seed)
    for m, c in zip(masks, classes):
        if c in STRUCT_LOCAL:
            continue
        sel = (m > 0) & np.isfinite(depth) & (depth > 0.1)
        ys, xs = np.nonzero(sel)
        if len(ys) < min_pts:
            continue
        z = depth[ys, xs]
        X = np.stack([(xs - K[0, 2]) / K[0, 0] * z,
                      (ys - K[1, 2]) / K[1, 1] * z, z], 1)
        planes = []
        Q = X.copy()
        for _ in range(6):
            if len(Q) < min_pts:
                break
            best = None
            for _ in range(400):
                i, j, k = rng.choice(len(Q), 3, replace=False)
                n = np.cross(Q[j] - Q[i], Q[k] - Q[i])
                nn = np.linalg.norm(n)
                if nn < 1e-9:
                    continue
                n = n / nn
                d = -float(Q[i] @ n)
                inl = np.abs(Q @ n + d) < thr
                if best is None or inl.sum() > best[0]:
                    best = (int(inl.sum()), n, d, inl)
            if best is None or best[0] < min_pts:
                break
            planes.append((best[1], best[2]))
            Q = Q[~best[3]]
        if not planes:
            continue
        D = np.stack([np.abs(X @ n + d) for n, d in planes], 1)
        lab = D.argmin(1)
        lab[D.min(1) > thr] = -1
        # only the TOP face: among sizable patches, the one highest in the image
        # (smallest mean y).  Side-face boundaries add unstable edges.
        sizes = [int((lab == pi).sum()) for pi in range(len(planes))]
        cand = [pi for pi in range(len(planes)) if sizes[pi] >= min_pts]
        if not cand:
            continue
        top = min(cand, key=lambda pi: ys[lab == pi].mean())
        mm = np.zeros((H, W), np.uint8)
        keep = lab == top
        mm[ys[keep], xs[keep]] = 1
        mm = cv2.morphologyEx(mm, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        cnts, _ = cv2.findContours(mm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cnts, -1, 1, 2)
    return out > 0


def image_edges_structural(masks, classes, H, W, rgb, depth=None, dilate=1, K=None):
    e = np.zeros((H, W), np.uint8)
    line_mask = np.zeros((H, W), np.uint8)
    depth_edge = None
    if depth is not None:
        dd = np.where(np.isfinite(depth), depth, 0).astype(np.float32)
        dd = cv2.GaussianBlur(dd, (0, 0), 2)
        ddn = np.clip(dd / max(float(dd.max()), 1e-6) * 255, 0, 255).astype(np.uint8)
        depth_edge = cv2.Canny(ddn, 20, 60) > 0
        from scipy.ndimage import distance_transform_edt as _dte
        dist_de = _dte(~depth_edge)
    cont_struct_all = np.zeros((H, W), bool)
    for m, c in zip(masks, classes):
        cnts, _ = cv2.findContours((m > 0).astype(np.uint8),
                                   cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        tmp = np.zeros((H, W), np.uint8)
        cv2.drawContours(tmp, cnts, -1, 1, 1)
        if c in STRUCT:
            area = int((m > 0).sum())
            # small structural masks are usually colour regions on a wall
            # (blue patch / pink strip); only keep their depth-supported part.
            # Big walls keep their full contour, which restores wall corners.
            if area < 0.05 * H * W and depth_edge is not None:
                keep = (tmp > 0) & (dist_de <= 3)
                e[keep] = 1
            else:
                e[tmp > 0] = 1
        else:
            e[tmp > 0] = 1
    # drop contour pixels glued to the image border (field-of-view limits)
    b = 5
    e[:b, :] = 0; e[-b:, :] = 0; e[:, :b] = 0; e[:, -b:] = 0
    g8 = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    black = np.zeros((H, W), bool)
    rows = (g8.mean(1) < 22) & (g8.std(1) < 10); black[rows, :] = True
    cols = (g8.mean(0) < 22) & (g8.std(0) < 10); black[:, cols] = True
    e[black] = 0
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    glf = cv2.GaussianBlur(gray, (0, 0), 2)
    if depth is not None:
        d = np.where(np.isfinite(depth), depth, 0).astype(np.float32)
        d = cv2.GaussianBlur(d, (0, 0), 2)
        dn = np.clip(d / max(float(d.max()), 1e-6) * 255, 0, 255).astype(np.uint8)
        e |= cv2.Canny(dn, 20, 60)
    # top/side face boundaries from depth planes inside object masks
    USE_TOP_FACE = False          # user: ignore the top-face layer for now
    if USE_TOP_FACE and depth is not None and K is not None:
        e |= image_plane_edges(masks, classes, depth, K)
    # structural straight lines: long, low-frequency, from the blurred image and
    # the blurred depth; blur+length suppress print/logo/fabric texture
    for src in (cv2.Canny(glf, 30, 80), None):
        if src is None:
            d = np.where(np.isfinite(depth), depth, 0).astype(np.float32) \
                if depth is not None else None
            if d is None:
                continue
            d = cv2.GaussianBlur(d, (0, 0), 2)
            dn = np.clip(d / max(float(d.max()), 1e-6) * 255, 0, 255).astype(np.uint8)
            src = cv2.Canny(dn, 30, 90)
        lines = cv2.HoughLinesP(src, 1, np.pi / 360, threshold=35,
                                minLineLength=60, maxLineGap=8)
        if lines is None:
            continue
        for l in lines:
            x1, y1, x2, y2 = l[0]
            # geometry validation: a line is structural only if the surface
            # actually changes across it (depth jump or normal turn); this is
            # what rejects colour-only patches on a flat wall
            if depth is not None and K is not None:
                L = float(np.hypot(x2 - x1, y2 - y1))
                if L < 30:
                    continue
                dx, dy = (x2 - x1) / L, (y2 - y1) / L
                nx, ny = -dy, dx
                ts = np.linspace(0.15, 0.85, 10)
                xs = np.clip((x1 + (x2 - x1) * ts).astype(int), 4, W - 5)
                ys = np.clip((y1 + (y2 - y1) * ts).astype(int), 4, H - 5)
                xa = np.clip((xs + 4 * nx).astype(int), 0, W - 1)
                ya = np.clip((ys + 4 * ny).astype(int), 0, H - 1)
                xb = np.clip((xs - 4 * nx).astype(int), 0, W - 1)
                yb = np.clip((ys - 4 * ny).astype(int), 0, H - 1)
                dsm = cv2.GaussianBlur(np.where(np.isfinite(depth), depth, 0).astype(np.float32), (0, 0), 2)
                # detrended depth jump: remove the local linear trend so an
                # oblique flat surface does not look like a depth step
                gx = cv2.Sobel(dsm, cv2.CV_32F, 1, 0, ksize=3)
                gy = cv2.Sobel(dsm, cv2.CV_32F, 0, 1, ksize=3)
                pred = gx * (8.0 * nx) + gy * (8.0 * ny)     # predicted d_a - d_b on a plane
                dj = np.abs((dsm[ya, xa] - dsm[yb, xb]) - pred[ya, xa])
                # REAL 3D normals: back-project with K, cross the two tangents
                uu, vv = np.meshgrid(np.arange(W, dtype=np.float32),
                                     np.arange(H, dtype=np.float32))
                Xc = np.stack([(uu - K[0, 2]) / K[0, 0] * dsm,
                               (vv - K[1, 2]) / K[1, 1] * dsm, dsm], -1)
                du = np.gradient(Xc, axis=1)
                dv = np.gradient(Xc, axis=0)
                nr = np.cross(du, dv)
                nr /= np.linalg.norm(nr, axis=-1, keepdims=True) + 1e-9
                av = np.degrees(np.arccos(np.clip(np.abs((nr[ya, xa] * nr[yb, xb]).sum(-1)), -1, 1)))
                if not (np.nanmean(dj) > 0.02 or np.nanmean(av) > 20):
                    continue
            cv2.line(e, (x1, y1), (x2, y2), 1, 1)
            cv2.line(line_mask, (x1, y1), (x2, y2), 1, 1)
    # validity mask must constrain the FINAL output: later branches may have
    # re-added letterbox pixels
    if 'black' in locals():
        e[black] = 0
    if line_mask.any() and cont_struct_all.any():
        from scipy.ndimage import distance_transform_edt as _dte
        dl = _dte(~(line_mask > 0))
        e[cont_struct_all & (dl <= 3)] = 1
    if dilate:
        e = cv2.dilate(e, np.ones((2 * dilate + 1,) * 2, np.uint8))
    return e > 0


def cloud_plane_junctions(P, thr=0.012, max_planes=10, min_pts=300,
                          junction_thr=0.02, ang_min=25):
    """Points near two non-parallel planes: wall corners, floor-wall lines."""
    planes = ransac_planes_core(P, thr=thr, max_planes=max_planes,
                                min_pts=min_pts, iters=700, seed=0)
    if len(planes) < 2:
        return np.zeros(len(P), bool)
    groups = []
    for n, d in planes:
        hit = False
        for gn, gd in groups:
            if abs(n @ gn) > 0.98:
                hit = True
                break
        if not hit:
            groups.append((n, d))
    if len(groups) < 2:
        return np.zeros(len(P), bool)
    N = np.stack([g[0] for g in groups])
    Dv = np.stack([g[1] for g in groups])
    Dist = np.abs(P @ N.T + Dv[None, :])
    order = np.argsort(Dist, 1)
    d1 = Dist[np.arange(len(P)), order[:, 0]]
    d2 = Dist[np.arange(len(P)), order[:, 1]]
    i1, i2 = order[:, 0], order[:, 1]
    ang = np.degrees(np.arccos(np.clip(np.abs(
        (N[i1] * N[i2]).sum(1)), -1, 1)))
    return (d2 < junction_thr) & (ang > ang_min) & (d1 < 0.05)


OUT = 'idea-stage/pilots/e5v4'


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
        e_img = image_edges_structural(masks, classes, H, W, img, da3, K=K)
        crease, score = cloud_crease_edges(cloud)
        junc = cloud_plane_junctions(cloud)
        # surgical line filter: only crease points sitting on the LARGE
        # structural planes (walls / floor) must support a straight segment;
        # object creases (bins, bags, furniture) are kept untouched.
        from e5_artifacts_v5 import _line_ransac
        planes_all = ransac_planes_core(cloud, thr=0.015, max_planes=8,
                                        min_pts=300, iters=500, seed=0)
        if planes_all:
            NA = np.stack([n for n, dd in planes_all])
            DvA = np.stack([dd for n, dd in planes_all])
            DistA = np.abs(cloud @ NA.T + DvA[None, :])
            labA = DistA.argmin(1)
            sizesA = np.bincount(labA, minlength=len(planes_all))
            big = set(np.argsort(-sizesA)[:2].tolist())
            bigmask = np.isin(labA, list(big)) & (DistA.min(1) < 0.02)
            ci = np.nonzero(crease & bigmask)[0]
            if len(ci) >= 25:
                segs = _line_ransac(cloud[ci])
                keep2 = np.zeros(len(ci), bool)
                for s in segs:
                    keep2[s] = True
                crease[ci[~keep2]] = False
        edge = crease | junc
        uv, ok = project(cloud[edge], K, T, W, H)
        ep = np.stack(np.nonzero(e_img)[::-1], 1)
        d = np.full(len(uv), 1e9)
        if ok.sum() and len(ep):
            d[ok], _ = cKDTree(ep).query(uv[ok], k=1)
        from cn_crossmodal_pilot import render_depth
        dr = render_depth(cloud, K, T, H, W, splat=2)
        ui = np.clip(np.round(uv[:, 0]).astype(int), 0, W - 1)
        vi = np.clip(np.round(uv[:, 1]).astype(int), 0, H - 1)
        zc = (cloud[edge] @ T[:3, :3].T + T[:3, 3])[:, 2]
        vis = ok & ~(np.isfinite(dr[vi, ui]) & (zc > dr[vi, ui] + 0.05))
        align5 = float(np.mean(d[vis] <= 5)) if vis.any() else 0.0
        align10 = float(np.mean(d[vis] <= 10)) if vis.any() else 0.0
        np.savez_compressed(
            f'{OUT}/{pi}.npz', image=img, cloud=cloud, cloud_edge=edge,
            cloud_crease=crease, cloud_junction=junc, edge_img=e_img,
            proj_uv=uv, proj_ok=ok, proj_vis=vis, proj_dist=d, K=K, T=T,
            n_inst=int(len(masks)))
        rows.append(dict(pair=pi, tag=f"{p['ds']}_{p['scene']}_{p['image']}",
                         n_img_edge=int(e_img.sum()),
                         n_cloud_edge=int(edge.sum()),
                         n_crease=int(crease.sum()), n_junction=int(junc.sum()),
                         n_vis=int(vis.sum()), align5=align5, align10=align10))
        print(json.dumps(rows[-1]), flush=True)
    json.dump(rows, open(f'{OUT}/summary.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
