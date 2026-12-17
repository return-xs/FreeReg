"""Depth-image-first target structural-edge reconstruction (training-free, raw-depth only).

Motivation
----------
On the target side we only get a colourless sparse depth map (about 4% valid
pixels) and the upstream ``dense.depth.png`` completion is visibly corrupted in
the foreground: nearest-neighbour / fill propagation leaves far-depth stripes
inside the wooden table and chair back (see
``output/freereg_biedge/target_dense_gtd_raw_compare.png``).  Point-cloud
segmentation methods (SNAP) therefore see a shredded foreground and return
fragmented masks / wrong floor patches.

This module works directly in the depth image but reconstructs a clean piecewise
planar depth map from the *raw* sparse depth:
  1. near-layer detection: local depth-envelope filter (z below neighbourhood
     quantile) isolates true foreground points and rejects far ghost returns;
  2. two-layer RANSAC planes: near foreground planes (table top / chair back /
     ...), background planes (wall / whiteboard / floor / monitor / desk);
  3. plane-depth reconstruction: near planes are spatially clustered into 2D
     convex-hull regions and occlude background by nearest-z; background is a
     distance-transform Voronoi reconstruction of background plane supports;
  4. adjacent-label merge of near-coplanar, depth-continuous patches, then the
     existing depth-first edge extractor ``extract_edges_v2`` produces B/C
     edges and edge-intersection corners.

No RGB, no GT, no training.  Raw sparse inliers remain attached to each plane as
provenance; reconstructed pixels are never labelled as raw-observed edges.
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from experiments.freereg_multiedge.common import backproject
from experiments.freereg_biedge.edge_depth_v2 import (
    extract_edges_v2, corners_from_edges_and_junctions)


# --------------------------------------------------------------------------
# 1. near-layer point detection
# --------------------------------------------------------------------------
def select_near_layer_points(raw: np.ndarray,
                             radius_px: float = 25.0,
                             drop_abs: float = 0.25,
                             drop_rel: float = 0.80,
                             min_neighbors: int = 3,
                             kmax: int = 256) -> Dict[str, np.ndarray]:
    """Find sparse raw points that are significantly nearer than their local
    depth neighbourhood (true foreground surface vs far ghost returns).

    Vectorised kNN version: query up to ``kmax`` nearest valid pixels, mask
    those outside ``radius_px``, then compute per-row median/q75 without
    Python percentile calls.
    """
    raw = np.asarray(raw, np.float32)
    valid = np.isfinite(raw) & (raw > 0)
    ys, xs = np.nonzero(valid)
    z = raw[ys, xs].astype(np.float32)
    if len(z) == 0:
        return dict(valid=valid, ys=ys, xs=xs, z=z,
                    near=np.zeros(0, bool))
    pts2 = np.stack([ys, xs], 1).astype(np.float64)
    tree = cKDTree(pts2)
    k = int(min(kmax, len(z)))
    dist, idx = tree.query(pts2, k=k, workers=-1)
    if k == 1:
        dist = dist[:, None]; idx = idx[:, None]
    mask = dist <= radius_px
    zn = z[idx]
    vals = np.where(mask, zn, np.inf)
    vals.sort(axis=1)
    cnt = mask.sum(1)
    rows = np.arange(len(z))
    ok = cnt >= min_neighbors

    def _row_pct(p):
        pos = p * np.maximum(cnt - 1, 0).astype(np.float64)
        lo = np.floor(pos).astype(int)
        hi = np.ceil(pos).astype(int)
        w = (pos - lo).astype(np.float32)
        lo = np.clip(lo, 0, k - 1); hi = np.clip(hi, 0, k - 1)
        return vals[rows, lo] * (1.0 - w) + vals[rows, hi] * w

    med = _row_pct(0.5)
    q75 = _row_pct(0.75)
    loc_med = np.where(ok, med, z)
    loc_q75 = np.where(ok, q75, z)
    near = (z < loc_q75 - drop_abs) & (z < drop_rel * loc_med)
    return dict(valid=valid, ys=ys, xs=xs, z=z, near=near)


# --------------------------------------------------------------------------
# 2. sequential RANSAC planes
# --------------------------------------------------------------------------
def fit_ransac_planes(P: np.ndarray,
                      dist_thresh: float = 0.025,
                      refine_thresh: Optional[float] = None,
                      min_inliers: int = 60,
                      max_planes: int = 12,
                      iters: int = 1500,
                      seed: int = 0) -> List[Dict]:
    """Sequential RANSAC plane extraction on 3D points (N,3).

    Plane convention: unit normal n, offset d > 0 such that n·x = d for
    inliers; returned ``sel`` is a boolean mask over the full input array.
    """
    P = np.asarray(P, np.float64)
    if refine_thresh is None:
        refine_thresh = dist_thresh
    n_pts = len(P)
    remaining = np.ones(n_pts, bool)
    out: List[Dict] = []
    rng = np.random.default_rng(seed)
    if n_pts < min_inliers:
        return out
    for _ in range(max_planes):
        idx = np.nonzero(remaining)[0]
        if len(idx) < min_inliers:
            break
        pts = P[idx]
        best_cnt = 0
        best_inl: Optional[np.ndarray] = None
        best_model = None
        for _it in range(iters):
            s = rng.choice(len(pts), 3, replace=False)
            a, b, c = pts[s]
            n = np.cross(b - a, c - a)
            nn = float(np.linalg.norm(n))
            if nn < 1e-4:
                continue
            n = n / nn
            d = float(n @ a)
            if d < 0:
                n, d = -n, -d
            inl = np.abs(pts @ n - d) < dist_thresh
            cnt = int(inl.sum())
            if cnt > best_cnt:
                best_cnt = cnt
                best_inl = inl
                best_model = (n, d)
        if best_inl is None or best_cnt < min_inliers:
            break
        n, d = best_model
        for _ref in range(3):
            ip = pts[best_inl]
            if len(ip) < 3:
                break
            c0 = ip.mean(0)
            Q = ip - c0
            try:
                _, _sv, vt = np.linalg.svd(Q, full_matrices=False)
            except np.linalg.LinAlgError:
                break
            n = vt[2] / (np.linalg.norm(vt[2]) + 1e-12)
            d = float(n @ c0)
            if d < 0:
                n, d = -n, -d
            best_inl = np.abs(pts @ n - d) < refine_thresh
            if best_inl.sum() < min_inliers:
                break
        sel = np.zeros(n_pts, bool)
        sel[idx[best_inl]] = True
        remaining[sel] = False
        out.append(dict(n=n.astype(np.float64), d=float(d), sel=sel,
                        count=int(sel.sum())))
    return out




def reject_redundant_near_planes(planes: List[Dict],
                                 ys: np.ndarray, xs: np.ndarray,
                                 rays: np.ndarray, H: int, W: int,
                                 min_inliers: int = 40,
                                 overlap_frac: float = 0.75,
                                 depth_diff_max: float = 0.20,
                                 area_ratio_min: float = 0.15
                                 ) -> List[Dict]:
    """Drop spurious redundant near planes without a global support-fraction
    cutoff (which deterministically deletes real small objects).

    A weaker plane is redundant only if (a) >=75% of its inlier pixels fall
    inside the 2D hull region of a stronger near plane, (b) the two planes'
    predicted depths at those pixels differ by <20cm, and (c) its hull area is
    at least 15% of the stronger region (so a compact small object sitting on
    the table is not mistaken for a duplicate/noise plane).
    """
    cands = []
    for p in planes:
        cnt = int(p['sel'].sum()) if 'sel' in p else 0
        if cnt >= min_inliers:
            cands.append(dict(n=np.asarray(p['n'], np.float64).copy(),
                              d=float(p['d']),
                              sel=np.asarray(p['sel'], bool).copy(),
                              count=cnt))
    cands.sort(key=lambda p: -p['count'])
    kept: List[Dict] = []
    for p in cands:
        py, px = ys[p['sel']], xs[p['sel']]
        comps = cluster_plane_regions(py, px, H, W)
        pmask = np.zeros((H, W), bool)
        for c in comps:
            pmask |= c['mask']
        p_area = int(pmask.sum())
        redundant = False
        for q in kept:
            qmask = q.get('_region_mask')
            if qmask is None or p_area == 0:
                continue
            frac_in = float(qmask[py, px].mean())
            if frac_in < overlap_frac:
                continue
            zp = _ray_plane_depth(rays[py, px], p['n'], p['d'])
            zq = _ray_plane_depth(rays[py, px], q['n'], q['d'])
            ok = np.isfinite(zp) & np.isfinite(zq)
            med_diff = float(np.median(np.abs(zp[ok] - zq[ok]))) if ok.any() else 0.0
            q_area = int(qmask.sum())
            area_ratio = p_area / max(q_area, 1)
            if med_diff < depth_diff_max and area_ratio >= area_ratio_min:
                redundant = True
                break
        if not redundant:
            p['_region_mask'] = pmask
            kept.append(p)
    for p in kept:
        p.pop('_region_mask', None)
    return kept


def reassign_near_planes_by_depth(planes: List[Dict], P: np.ndarray,
                                  ys: np.ndarray, xs: np.ndarray,
                                  rays: np.ndarray,
                                  depth_tol: float = 0.035,
                                  refine_iters: int = 2,
                                  assign_core_tol_px: float = 40.0
                                  ) -> List[Dict]:
    """Clean near-plane point ownership using depth-residual cores.

    Two physical surfaces (horizontal tabletop, vertical chair back) can meet
    in image space where their infinite planes both pass close to the same raw
    point.  Sequential RANSAC then lets the grazing table plane steal chair
    points, extending the table mask up into the chair back.  Here:

      1. compute ray-plane depth residual for every near point;
      2. points within ``depth_tol`` of exactly one plane form unique "cores";
      3. ambiguous points (inside tolerance of multiple planes) are assigned to
         the nearest **compatible** plane core in 2D image space (candidates
         outside their depth tolerance are masked to infinity);
      4. refit planes from their assigned points and iterate.

    Returns planes whose ``sel`` masks denote clean point ownership over the
    input near-point list.
    """
    n_pts = len(P)
    if not planes or n_pts == 0:
        return []
    planes = [dict(n=np.asarray(p['n'], np.float64).copy(), d=float(p['d']),
                   sel=np.asarray(p['sel'], bool).copy(),
                   count=int(p['sel'].sum())) for p in planes
              if int(p['sel'].sum()) >= 12]
    if not planes:
        return []
    rz = rays[ys, xs]
    z_raw = P[:, 2]

    def depth_matrix():
        zpred = np.full((len(planes), n_pts), np.inf)
        for pi, p in enumerate(planes):
            nr = rz @ p['n']
            ok = nr > 1e-6
            z = np.where(ok, p['d'] / np.maximum(nr, 1e-6), np.inf)
            zpred[pi] = np.where((z > 0.2) & (z < 8.0), z, np.inf)
        return zpred

    def assign_by_core(zpred):
        within = np.abs(zpred - z_raw[None]) <= depth_tol
        n_within = within.sum(0)
        uniq = n_within == 1
        core = [uniq & within[pi] for pi in range(len(planes))]
        assign = np.full(n_pts, -1, np.int64)
        for pi in range(len(planes)):
            assign[uniq & within[pi]] = pi
        amb = np.nonzero(n_within >= 2)[0]
        if len(amb):
            q = np.stack([ys[amb], xs[amb]], 1).astype(np.float64)
            dmat = np.full((len(planes), len(amb)), np.inf)
            for pi in range(len(planes)):
                compat = within[pi, amb]
                if core[pi].sum() < 2 or not compat.any():
                    continue
                tree = cKDTree(np.stack([ys[core[pi]], xs[core[pi]]], 1)
                               .astype(np.float64))
                d, _ = tree.query(q, k=1)
                dmat[pi, compat] = d[compat]
            best = np.argmin(dmat, 0)
            bestd = dmat[best, np.arange(len(amb))]
            ok = np.isfinite(bestd) & (bestd <= assign_core_tol_px)
            assign[amb[ok]] = best[ok]
        return assign

    assign = assign_by_core(depth_matrix())
    for _it in range(refine_iters):
        for pi, p in enumerate(planes):
            sel = assign == pi
            if sel.sum() < 12:
                continue
            pts = P[sel]
            c0 = pts.mean(0); Q = pts - c0
            _, _sv, vt = np.linalg.svd(Q, full_matrices=False)
            n = vt[2] / (np.linalg.norm(vt[2]) + 1e-12)
            d = float(n @ c0)
            if d < 0:
                n, d = -n, -d
            p['n'] = n.astype(np.float64); p['d'] = float(d)
        assign = assign_by_core(depth_matrix())

    out = []
    for pi, p in enumerate(planes):
        sel = assign == pi
        if sel.sum() < 12:
            continue
        out.append(dict(n=p['n'], d=float(p['d']), sel=sel,
                        count=int(sel.sum())))
    return out


def _ray_plane_depth(rays: np.ndarray, n: np.ndarray, d: float,
                     zmin: float = 0.2, zmax: float = 8.0) -> np.ndarray:
    nr = rays @ n
    z = np.where(nr > 1e-6, d / np.maximum(nr, 1e-6), np.inf)
    z = np.where((nr > 1e-6) & (z > zmin) & (z < zmax), z, np.inf)
    return z


# --------------------------------------------------------------------------
# 3. 2D regions for near planes + reconstruction
# --------------------------------------------------------------------------
def cluster_plane_regions(py: np.ndarray, px: np.ndarray,
                          H: int, W: int,
                          dilate_r: int = 10,
                          min_pts: int = 12,
                          hull_margin: int = 2) -> List[Dict]:
    """Cluster sparse 2D inliers of one near plane and fill per-cluster
    convex hull.  Disjoint coplanar image regions (table vs right desk) are
    kept separate so their hull does not sweep background."""
    if len(py) == 0:
        return []
    m = np.zeros((H, W), np.uint8)
    m[py, px] = 255
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                     (2 * dilate_r + 1, 2 * dilate_r + 1))
    md = cv2.dilate(m, kern)
    ncomp, lab = cv2.connectedComponents(md)
    out = []
    for c in range(1, ncomp + 1):
        sel_c = lab[py, px] == c
        cnt = int(sel_c.sum())
        if cnt < min_pts:
            continue
        pts = np.stack([px[sel_c], py[sel_c]], 1).astype(np.int32)
        hull = cv2.convexHull(pts).reshape(-1, 2)
        hm = np.zeros((H, W), np.uint8)
        cv2.fillConvexPoly(hm, hull, 1)
        if hull_margin > 0:
            hk = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2 * hull_margin + 1, 2 * hull_margin + 1))
            hm = cv2.dilate(hm, hk)
        out.append(dict(count=cnt, hull=hull, mask=hm.astype(bool)))
    return out


def reconstruct_target_depth(raw_depth: np.ndarray,
                             K: np.ndarray,
                             near_kwargs: Optional[Dict] = None,
                             near_ransac_kwargs: Optional[Dict] = None,
                             near_reassign_kwargs: Optional[Dict] = None,
                             bg_ransac_kwargs: Optional[Dict] = None,
                             view_ns: str = 'target_depth_planes') -> Dict:
    """Two-layer plane reconstruction of a clean target depth map from raw.

    Depth image is primary; no RGB, no GT, no training.  Returns dict with
    D_rec (float32, 0 where uncovered), L (int32, -1 where uncovered), plane
    normals/offsets, layer support map, per-plane summaries with raw inlier
    pixel IDs, support distances and timing.
    """
    t0 = time.time()
    raw = np.asarray(raw_depth, np.float32)
    H, W = raw.shape
    nk = dict(radius_px=25.0, drop_abs=0.25, drop_rel=0.80)
    if near_kwargs:
        nk.update(near_kwargs)
    near_det = select_near_layer_points(raw, **nk)
    ys, xs, z = near_det['ys'], near_det['xs'], near_det['z']
    near_flag = near_det['near']
    X_raw = backproject(raw, K)
    P_all = X_raw[ys, xs].astype(np.float64)
    rays = backproject(np.ones((H, W), np.float32), K).astype(np.float64)

    # ---- near planes ----
    nrk = dict(dist_thresh=0.03, refine_thresh=0.035, min_inliers=40,
               max_planes=8, iters=3000, seed=1)
    if near_ransac_kwargs:
        nrk.update(near_ransac_kwargs)
    nre = dict(depth_tol=0.035, refine_iters=2, assign_core_tol_px=40.0,
               min_inliers=nrk['min_inliers'])
    if near_reassign_kwargs:
        nre.update(near_reassign_kwargs)
    ny_all, nx_all = ys[near_flag], xs[near_flag]
    n_near = int(near_flag.sum())
    near_planes: List[Dict] = []
    if n_near:
        near_planes = fit_ransac_planes(P_all[near_flag], **nrk)
        near_planes = reject_redundant_near_planes(
            near_planes, ny_all, nx_all, rays, H, W,
            min_inliers=nre['min_inliers'])
        near_planes = reassign_near_planes_by_depth(
            near_planes, P_all[near_flag], ny_all, nx_all, rays,
            depth_tol=nre['depth_tol'], refine_iters=nre['refine_iters'],
            assign_core_tol_px=nre['assign_core_tol_px'])

    # ---- background planes: all points not owned by a kept near plane ----
    # Rejected / unassigned near points get a second chance here instead of
    # being silently dropped.
    assigned_local = np.zeros(n_near, bool)
    for p in near_planes:
        assigned_local |= p['sel']
    bg_flag = ~near_flag
    if n_near:
        near_idx = np.nonzero(near_flag)[0]
        bg_flag[near_idx[~assigned_local]] = True
    brk = dict(dist_thresh=0.025, refine_thresh=0.025, min_inliers=120,
               max_planes=14, iters=1500, seed=0)
    if bg_ransac_kwargs:
        brk.update(bg_ransac_kwargs)
    if bg_flag.sum() < brk['min_inliers']:
        bg_flag = np.ones(len(P_all), bool)
    bg_planes = fit_ransac_planes(P_all[bg_flag], **brk)
    fy, fx = ys[bg_flag], xs[bg_flag]
    z_bg = z[bg_flag]

    normals: List[np.ndarray] = []
    offsets: List[float] = []
    plane_raw_px_ids: Dict[int, np.ndarray] = {}
    bg_summaries = []
    Dt_bg, Z_bg = [], []
    for pi, p in enumerate(bg_planes):
        py, px = fy[p['sel']], fx[p['sel']]
        m = np.zeros((H, W), bool)
        m[py, px] = True
        Dt_bg.append(ndi.distance_transform_edt(~m).astype(np.float32))
        Z_bg.append(_ray_plane_depth(rays, p['n'], p['d']))
        normals.append(p['n']); offsets.append(p['d'])
        raw_ids = (py.astype(np.int64) * W + px.astype(np.int64))
        plane_raw_px_ids[pi] = raw_ids
        bg_summaries.append(dict(
            id=pi, label=pi, plane_key=f'{view_ns}:plane:{pi}',
            n=p['n'].copy(), d=p['d'], count=int(p['sel'].sum()),
            zmed=float(np.median(z_bg[p['sel']])),
            bbox=(int(px.min()), int(py.min()), int(px.max()), int(py.max())),
            raw_px_count=int(len(raw_ids)), raw_px_ids=raw_ids,
            layer='background'))
    if bg_planes:
        Dt_bg = np.stack(Dt_bg); Z_bg = np.stack(Z_bg)
        dmin = Dt_bg.min(0)
        cand = Dt_bg <= dmin[None] + 3.0
        Zsel = np.where(cand, Z_bg, np.inf)
        arg = np.argmin(Zsel, axis=0)
        D_rec = np.take_along_axis(Zsel, arg[None], axis=0)[0]
        valid_bg = np.isfinite(D_rec) & (dmin < 80)
        D_rec = np.where(valid_bg, D_rec, 0).astype(np.float32)
        L = np.where(valid_bg, arg, -1).astype(np.int32)
    else:
        dmin = np.full((H, W), np.inf, np.float32)
        L = np.full((H, W), -1, np.int32)
        D_rec = np.zeros((H, W), np.float32)

    # ---- near layer overlay: hull regions; visibility = nearer valid depth ----
    near_summaries = []
    candidates = []
    for pi, p in enumerate(near_planes):
        py, px = ny_all[p['sel']], nx_all[p['sel']]
        comps = cluster_plane_regions(py, px, H, W)
        zp = _ray_plane_depth(rays, p['n'], p['d'])
        comp_info = []
        label_id = len(normals)
        if comps:
            normals.append(p['n']); offsets.append(p['d'])
        raw_ids = (py.astype(np.int64) * W + px.astype(np.int64))
        plane_raw_px_ids[label_id] = raw_ids
        for cj, comp in enumerate(comps):
            candidates.append((zp, comp['mask'], label_id,
                               p['n'], p['d'], pi, cj))
            comp_info.append(dict(count=comp['count'],
                                  mask_px=int(comp['mask'].sum())))
        near_summaries.append(dict(
            id=pi, label=label_id, plane_key=f'{view_ns}:plane:{label_id}',
            n=p['n'].copy(), d=p['d'], count=int(p['sel'].sum()),
            zmed=float(np.median(z[near_flag][p['sel']])),
            bbox=(int(px.min()), int(py.min()), int(px.max()), int(py.max())),
            components=comp_info, raw_px_count=int(len(raw_ids)),
            raw_px_ids=raw_ids, layer='near'))
    has_near = np.zeros((H, W), bool)
    near_conflict_rejected = np.zeros((H, W), bool)
    if candidates:
        Zmask = np.stack([c[0] for c in candidates])
        Mmask = np.stack([c[1] for c in candidates])
        Zmask = np.where(Mmask, Zmask, np.inf)
        narg = np.argmin(Zmask, axis=0)
        nz = np.take_along_axis(Zmask, narg[None], axis=0)[0]
        has_near = Mmask.any(0) & np.isfinite(nz)
        cand_lab = np.array([c[2] for c in candidates], np.int32)
        nans_label = cand_lab[np.clip(narg, 0, len(candidates) - 1)]
        # Near is a local statistical class, NOT guaranteed closer than the
        # background reconstruction everywhere: only overwrite when nearer.
        take = has_near & ((D_rec <= 0) | (nz < D_rec))
        near_conflict_rejected = has_near & ~take
        D_rec[take] = nz[take].astype(np.float32)
        L[take] = nans_label[take]

    # ---- plane support map: 1 = near inlier, 2 = background inlier ----
    layer_map = np.zeros((H, W), np.uint8)
    if bg_planes:
        bsupp = np.zeros((H, W), bool)
        for p in bg_planes:
            py = fy[p['sel']]; px = fx[p['sel']]
            bsupp[py, px] = True
        layer_map[bsupp] = 2
    for p in near_planes:
        py = ny_all[p['sel']]; px = nx_all[p['sel']]
        layer_map[py, px] = 1

    label_layer = np.full(len(normals), 2, np.int8)
    if near_planes:
        label_layer[len(bg_planes):] = 1
    elapsed = time.time() - t0
    return dict(
        D_rec=D_rec, L=L,
        plane_normals=np.stack(normals) if normals else np.zeros((0, 3)),
        plane_d=np.array(offsets, dtype=np.float64), layer_map=layer_map,
        label_layer=label_layer, plane_raw_px_ids=plane_raw_px_ids,
        bg_support_dist=dmin,
        near_mask=near_flag, near_ys=ny_all, near_xs=nx_all,
        raw_valid=raw > 0, raw_depth=raw,
        near_planes=near_summaries, bg_planes=bg_summaries,
        has_near=has_near, near_conflict_rejected=near_conflict_rejected,
        elapsed=elapsed,
        meta=dict(H=H, W=W, n_valid=int(len(ys)), n_near=n_near,
                  n_near_planes=len(near_planes), n_bg_planes=len(bg_planes),
                  near_covered_frac=float(has_near.mean()),
                  near_conflict_rejected_frac=float(near_conflict_rejected.mean()),
                  rec_valid_frac=float((D_rec > 0).mean()),
                  view_ns=view_ns,
                  depth_tol=nre['depth_tol'], near_radius_px=nk['radius_px'],
                  near_drop_abs=nk['drop_abs'], near_drop_rel=nk['drop_rel']))


# --------------------------------------------------------------------------
# 4. adjacent-label merge + edge extraction
# --------------------------------------------------------------------------
def merge_adjacent_planes(D_rec: np.ndarray, L: np.ndarray,
                          plane_normals: np.ndarray, plane_d: np.ndarray,
                          K: np.ndarray,
                          angle_deg: float = 10.0,
                          depth_tol: float = 0.06,
                          label_layer: Optional[np.ndarray] = None) -> Dict:
    """Merge adjacent labels whose planes meet with small dihedral angle and
    negligible depth discontinuity along the shared boundary (oversegmented
    wall patches); keep true occlusions / creases separate.  Returns clean
    contiguous labels, refit normals/offsets, and merge log."""
    H, W = D_rec.shape
    rays = backproject(np.ones((H, W), np.float32), K).astype(np.float64)
    normals = np.asarray(plane_normals, np.float64)
    offsets = np.asarray(plane_d, np.float64)
    nlab = len(normals)
    if nlab == 0:
        return dict(L=L, plane_normals=normals, plane_d=offsets, merged=[])
    parent = list(range(nlab))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    def pz(p, ys, xs):
        n = normals[p]
        nr = rays[ys, xs] @ n
        if offsets[p] > 0:
            d = offsets[p]
        else:
            d = float(np.median(D_rec[ys, xs] * nr)) if len(ys) else 0.0
        z = np.where(nr > 1e-6, d / np.maximum(nr, 1e-6), np.inf)
        return z

    # collect adjacent label pairs with their boundary pixel coordinates
    pair_pix: Dict[Tuple[int, int], List[Tuple[np.ndarray, np.ndarray]]] = {}
    Ah, Bh = L[:, :-1], L[:, 1:]
    m = (Ah != Bh) & (Ah >= 0) & (Bh >= 0)
    yy, xx = np.nonzero(m)
    for y, x in zip(yy, xx):
        a, b = int(Ah[y, x]), int(Bh[y, x])
        key = (min(a, b), max(a, b))
        pair_pix.setdefault(key, []).append((np.array([y]), np.array([x + 1])))
    Av, Bv = L[:-1, :], L[1:, :]
    m = (Av != Bv) & (Av >= 0) & (Bv >= 0)
    yy, xx = np.nonzero(m)
    for y, x in zip(yy, xx):
        a, b = int(Av[y, x]), int(Bv[y, x])
        key = (min(a, b), max(a, b))
        pair_pix.setdefault(key, []).append((np.array([y + 1]), np.array([x])))

    merge_log = []
    for (a, b), chunks in sorted(pair_pix.items()):
        ang = float(np.degrees(np.arccos(np.clip(
            abs(float(normals[a] @ normals[b])), -1.0, 1.0))))
        ys_ = np.concatenate([c[0] for c in chunks])
        xs_ = np.concatenate([c[1] for c in chunks])
        za = pz(a, ys_, xs_); zb = pz(b, ys_, xs_)
        ok = np.isfinite(za) & np.isfinite(zb)
        med_diff = float(np.median(np.abs(za[ok] - zb[ok]))) if ok.any() else 0.0
        same_layer = True
        if label_layer is not None:
            same_layer = (label_layer[a] == label_layer[b])
        do_merge = same_layer and (ang < angle_deg) and (med_diff < depth_tol)
        merge_log.append(dict(a=a, b=b, angle=ang, med_diff=med_diff,
                              n=int(ok.sum()), same_layer=bool(same_layer),
                              merged=bool(do_merge)))
        if do_merge:
            union(a, b)

    roots = [find(i) for i in range(nlab)]
    used = sorted(set(roots[int(v)] for v in np.unique(L[L >= 0])))
    remap = {r: i for i, r in enumerate(used)}
    Lm = np.full_like(L, -1)
    valid_l = L >= 0
    Lm[valid_l] = [remap[roots[int(v)]] for v in L[valid_l]]
    Lm = Lm.astype(np.int32)

    # refit merged normals/offsets from reconstructed 3D points
    Xrec = backproject(D_rec, K)
    new_normals = []
    new_offsets = []
    for r in used:
        members = [i for i in range(nlab) if roots[i] == r]
        new_id = remap[r]
        mask = (Lm == new_id) & (D_rec > 0)
        pts = Xrec[mask]
        if len(pts) >= 3:
            c0 = pts.mean(0)
            Q = pts - c0
            _, _sv, vt = np.linalg.svd(Q[::max(1, len(pts) // 5000)],
                                        full_matrices=False)
            n = vt[2] / (np.linalg.norm(vt[2]) + 1e-12)
            d = float(n @ c0)
            if d < 0:
                n, d = -n, -d
            new_normals.append(n.astype(np.float64))
            new_offsets.append(d)
        else:
            new_normals.append(normals[members[0]].copy())
            new_offsets.append(float(offsets[members[0]]))
    old_to_new = np.full(nlab, -1, np.int32)
    for i in range(nlab):
        r = roots[i]
        if r in remap:
            old_to_new[i] = remap[r]
    return dict(L=Lm, plane_normals=np.stack(new_normals),
                plane_d=np.array(new_offsets, np.float64),
                old_to_new=old_to_new,
                merged=[m for m in merge_log if m['merged']],
                all_pairs=merge_log, n_before=nlab, n_after=len(used))


def edge_geometry_valid(e: Dict, D_rec: np.ndarray, K: np.ndarray) -> bool:
    """Geometry validity test for an edge fitted on reconstructed depth.

    (1) mixed-layer rejection: along the edge support, adjacent pixels (<=2px)
        must not jump across a large depth discontinuity;
    (2) reprojection consistency: projected 3D endpoints must lie within the
        projective scale of the 3D RANSAC tolerance (2 + 0.05*fx/z_med px) of
        all support pixels.  No fixed 3D-length upper bound is used because
        edges running along the viewing ray are legitimate.
    """
    H, W = D_rec.shape
    px = np.asarray(e.get('fit_px_ids', ()), np.float64).ravel()
    if px.size < 2:
        return False
    yy = (px // W).astype(int); xx = (px % W).astype(int)
    z = D_rec[yy, xx].astype(np.float64)
    z_med = max(float(np.median(z)), 0.1)
    pts = np.stack([yy, xx], 1).astype(np.float64)
    d2 = ((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1)
    adj = (d2 > 0) & (d2 <= 8.0)
    max_adj_dz = float(np.abs(z[:, None] - z[None, :])[adj].max()) if adj.any() else 0.0
    if max_adj_dz > max(0.25, 0.20 * z_med):
        return False
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    p0 = np.asarray(e['p0'], float); p1 = np.asarray(e['p1'], float)
    if p0[2] <= 1e-6 or p1[2] <= 1e-6:
        return False
    a = np.array([fx * p0[0] / p0[2] + cx, fy * p0[1] / p0[2] + cy])
    b = np.array([fx * p1[0] / p1[2] + cx, fy * p1[1] / p1[2] + cy])
    q = np.stack([xx, yy], 1).astype(np.float64)
    ab = b - a; denom = float(ab @ ab)
    if denom < 1e-6:
        dist = np.linalg.norm(q - a, axis=1)
    else:
        t = np.clip(((q - a) @ ab) / denom, 0.0, 1.0)
        proj = a[None, :] + t[:, None] * ab[None, :]
        dist = np.linalg.norm(q - proj, axis=1)
    reproj_tol = 2.0 + 0.05 * float(K[0, 0]) / z_med
    if float(np.max(dist)) > reproj_tol:
        return False
    return True


def extract_target_structure_edges(raw_depth: np.ndarray,
                                   K: np.ndarray,
                                   max_edges: int = 120,
                                   view_ns: str = 'target_depth_planes',
                                   reconstruct_kwargs: Optional[Dict] = None,
                                   merge_kwargs: Optional[Dict] = None,
                                   edge_kwargs: Optional[Dict] = None) -> Dict:
    """End-to-end target-side depth-plane reconstruction -> B/C edges + corners.

    Provenance is explicit and truthful:
      * geometry_origin is always 'plane_reconstruction' for reconstructed
        depth (we pass raw_valid=all-False to extract_edges_v2 so no pixel can
        ever be promoted to observed_raw by numeric agreement);
      * raw_agreement_frac records how close reconstructed depth matches raw;
      * parent_plane_ids / plane_raw_px_ids (namespaced view_ns) record actual
        raw-plane inlier ancestry;
      * boundary_origin records reconstructed label-boundary provenance;
      * raw_verified is based on nearby parent-plane raw inlier support.
    """
    t0 = time.time()
    rec = reconstruct_target_depth(raw_depth, K, view_ns=view_ns,
                                   **(reconstruct_kwargs or {}))
    t_rec = time.time() - t0
    D_rec, L0 = rec['D_rec'], rec['L']
    mk = dict(label_layer=rec.get('label_layer'))
    if merge_kwargs:
        mk.update(merge_kwargs)
    tm = time.time()
    mg = merge_adjacent_planes(D_rec, L0, rec['plane_normals'],
                               rec['plane_d'], K, **mk)
    t_merge = time.time() - tm
    Lm, Nm = mg['L'], mg['plane_normals']
    H, W = D_rec.shape
    raw = np.asarray(raw_depth, np.float32)
    raw_valid = raw > 0

    # merge raw inlier pixel IDs into merged-label namespace
    plane_ids_merged: Dict[int, np.ndarray] = {}
    old_to_new = mg.get('old_to_new')
    for old_lab, ids in rec.get('plane_raw_px_ids', {}).items():
        if old_to_new is None:
            new_lab = old_lab if 0 <= old_lab < len(old_to_new) else old_lab
        else:
            new_lab = int(old_to_new[old_lab]) if 0 <= old_lab < len(old_to_new) else -1
        if new_lab < 0:
            continue
        plane_ids_merged.setdefault(new_lab, []).append(ids)
    plane_ids_merged = {k: np.concatenate(v) for k, v in plane_ids_merged.items()}

    te = time.time()
    ek = dict(L=Lm, plane_normals=Nm, is_source=False, max_edges=max_edges,
              raw_valid=np.zeros((H, W), bool), raw_depth=None,
              view_ns=view_ns)
    if edge_kwargs:
        ek.update(edge_kwargs)
    edges, _corners_unfiltered, info = extract_edges_v2(D_rec, K, **ek)
    t_extract = time.time() - te

    tp = time.time()
    n_edges_before_geom = len(edges)
    edges = [e for e in edges if edge_geometry_valid(e, D_rec, K)]

    # truthful provenance + plane ancestry annotation
    for i, e in enumerate(edges):
        e['id'] = i
        px = np.asarray(e.get('fit_px_ids', ()), np.int64).ravel()
        e['geometry_origin'] = 'plane_reconstruction'
        e['boundary_origin'] = 'reconstructed_label_boundary'
        if px.size:
            yy, xx = px // W, px % W
            labs = Lm[yy, xx]
            labs = labs[labs >= 0]
            uniq_labs = sorted(set(int(v) for v in np.unique(labs)))
            e['parent_plane_ids'] = uniq_labs
            e['plane_label'] = int(np.bincount(labs).argmax()) if labs.size else -1
            e['plane_area_px'] = int(np.sum(Lm == e['plane_label'])) if e['plane_label'] >= 0 else 0
            e['plane_key'] = f'{view_ns}:plane:{e["plane_label"]}' if e['plane_label'] >= 0 else ''
            agree = raw_valid[yy, xx] & (np.abs(D_rec[yy, xx] - raw[yy, xx]) <= 0.15)
            e['raw_agreement_frac'] = float(np.mean(agree))
            e['raw_support_frac'] = float(e.get('raw_support_frac', 0.0))
            lm = rec['layer_map'][yy, xx]
            e['near_inlier_frac'] = float(np.mean(lm == 1))
            e['bg_inlier_frac'] = float(np.mean(lm == 2))
            # craft: nearest raw inlier of parent plane within 3px
            par_ids = None
            if e['plane_label'] in plane_ids_merged:
                par_ids = plane_ids_merged[e['plane_label']]
            if par_ids is not None and len(par_ids) > 0:
                py = (par_ids // W).astype(np.float64)
                pxx = (par_ids % W).astype(np.float64)
                tree = cKDTree(np.stack([py, pxx], 1))
                dmin_par, _ = tree.query(np.stack([yy, xx], 1).astype(np.float64), k=1)
                e['raw_plane_support_frac'] = float(np.mean(dmin_par <= 3.0))
            else:
                e['raw_plane_support_frac'] = 0.0
            e['raw_verified'] = bool(e['raw_plane_support_frac'] >= 0.25)
        else:
            e['parent_plane_ids'] = []; e['plane_label'] = -1
            e['plane_area_px'] = 0; e['plane_key'] = ''
            e['raw_agreement_frac'] = 0.0; e['raw_support_frac'] = 0.0
            e['near_inlier_frac'] = 0.0; e['bg_inlier_frac'] = 0.0
            e['raw_plane_support_frac'] = 0.0; e['raw_verified'] = False

    # rebuild corners AFTER filtering/budget so references are consistent
    corners = corners_from_edges_and_junctions(edges, info['skeleton'], D_rec, K)
    edge_by_id = {e['id']: e for e in edges}
    clean_corners = []
    for c in corners:
        eids = [eid for eid in c.get('edge_ids', []) if eid in edge_by_id]
        if len(eids) < 2 or int(c.get('degree', 0)) < 2:
            continue
        c = dict(c)
        c['edge_ids'] = eids
        c['degree'] = len(eids)
        c['geometry_origin'] = 'plane_reconstruction'
        c['boundary_origin'] = 'reconstructed_edge_intersection_or_junction'
        parent = set()
        for eid in eids:
            parent.update(edge_by_id[eid].get('parent_plane_ids', []))
        c['parent_plane_ids'] = sorted(parent)
        c['raw_verified'] = bool(all(edge_by_id[eid].get('raw_verified', False)
                                     for eid in eids))
        clean_corners.append(c)
    corners = clean_corners
    t_post = time.time() - tp
    total = t_rec + t_merge + t_extract + t_post
    return dict(rec=rec, merge=mg, edges=edges, corners=corners,
                edge_info=info, plane_raw_px_ids=plane_ids_merged,
                extract_time=t_extract, merge_time=t_merge, post_time=t_post,
                total_time=total,
                stage_times=dict(reconstruct=t_rec, merge=t_merge,
                                 extract=t_extract, postprocess=t_post),
                n_edges_before_geom=n_edges_before_geom,
                n_edges_geom_dropped=n_edges_before_geom - len(edges))
