"""P0 source/target structure cleaning: multi-instance + border clipping +
target corner cleanup with aligned incident-edge descriptors.

No GT, no training, no FreeReg branch.
"""
from __future__ import annotations

from itertools import combinations
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy import ndimage as ndi

from experiments.freereg_arch.struct_match import make_corner

SOURCE_OBJECTS = ('table', 'chair', 'whiteboard', 'computer desk',
                  'monitor', 'water bottle')


def _unit(v):
    v = np.asarray(v, float)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else np.zeros(3)


def select_instances(meta: Dict, masks: np.ndarray,
                     min_area: int = 250,
                     iou_dup: float = 0.65,
                     contain_dup: float = 0.90,
                     size_ratio_dup: float = 1.5,
                     max_per_prompt: int = 4) -> List[Dict]:
    """Multi-instance mask selection.

    Keeps multiple disjoint instances of the same prompt and removes
    near-duplicate masks (same object detected by synonymous prompts).
    """
    dets = meta.get('detections', [])
    order = sorted(range(len(dets)), key=lambda i: -float(dets[i].get('score', 0.0)))
    kept = []
    counts = {}
    for di in order:
        d = dets[di]
        idx = int(d.get('i', di))
        if idx < 0 or idx >= len(masks):
            continue
        m = np.asarray(masks[idx], bool)
        area = int(m.sum())
        if area < min_area:
            continue
        prompt = str(d.get('prompt', 'object'))
        if counts.get(prompt, 0) >= max_per_prompt:
            continue
        dup = False
        for k in kept:
            km = k['mask']
            inter = int(np.logical_and(m, km).sum())
            if inter == 0:
                continue
            union = area + k['area'] - inter
            iou = inter / max(union, 1)
            contain = inter / max(min(area, k['area']), 1)
            ratio = max(area, k['area']) / max(min(area, k['area']), 1)
            if iou >= iou_dup or (contain >= contain_dup and ratio <= size_ratio_dup):
                dup = True
                break
        if dup:
            continue
        ci = counts.get(prompt, 0)
        counts[prompt] = ci + 1
        kept.append(dict(key=f'{prompt}#{ci}', prompt=prompt, instance_idx=ci,
                         score=float(d.get('score', 0.0)), det_idx=di,
                         mask_idx=idx, mask=m, area=area))
    return kept


def synthetic_instance_inputs(meta: Dict, masks: np.ndarray,
                              instances: List[Dict]) -> Tuple[Dict, np.ndarray, List[str], Dict[str, str]]:
    """Build (meta_inst, masks_inst, keys, key_to_prompt) where each kept
    instance becomes a unique pseudo-prompt so existing render/verify helpers
    keep all instances instead of one-best-per-prompt.
    """
    new_masks = np.stack([m['mask'] for m in instances]) if instances else \
        np.zeros((0,) + masks.shape[1:], bool)
    dets = []
    keys = []
    key_to_prompt = {}
    for i, inst in enumerate(instances):
        dets.append(dict(i=i, prompt=inst['key'], score=inst['score'],
                         bbox=[0, 0, 0, 0], area=inst['area']))
        keys.append(inst['key'])
        key_to_prompt[inst['key']] = inst['prompt']
    meta_inst = dict(meta)
    meta_inst['detections'] = dets
    return meta_inst, new_masks, keys, key_to_prompt


def source_corners_clean(meta: Dict, masks: np.ndarray,
                         Ds: np.ndarray, Ks: np.ndarray,
                         instances: Optional[List[Dict]] = None,
                         object_names: Tuple[str, ...] = SOURCE_OBJECTS,
                         eps_frac: float = 0.035,
                         depth_pool: int = 5,
                         border_margin: float = 8.0,
                         min_edge_3d: float = 0.04,
                         min_edge_px: float = 8.0,
                         max_corners: int = 120) -> List[Dict]:
    """Source polygon corners with border-clipped vertices removed,
    multi-instance retained, aligned incident-edge descriptors.

    A vertex is kept only if BOTH adjacent polygon edges are valid: both
    endpoints lie inside the image border margin (so neither the mask nor its
    polygon is clipped by the frame) and edge length passes 3D/pixel minimums.
    """
    if instances is None:
        instances = select_instances(meta, masks)
    from experiments.freereg_multiedge.common import backproject
    X = backproject(Ds.astype(np.float32), Ks)
    Hs, Ws = Ds.shape
    out = []
    for inst in instances:
        prompt = inst['prompt']
        if object_names is not None and prompt not in object_names:
            continue
        m = inst['mask'].astype(np.uint8)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            continue
        c = max(cnts, key=cv2.contourArea)
        eps = eps_frac * cv2.arcLength(c, True)
        ap = cv2.approxPolyDP(c, max(2.0, eps), True).reshape(-1, 2)
        if len(ap) < 3:
            continue
        n = len(ap)
        pts3 = []
        for u, v in ap:
            y0, y1 = max(0, v - depth_pool), min(Hs, v + depth_pool + 1)
            x0, x1 = max(0, u - depth_pool), min(Ws, u + depth_pool + 1)
            subx = X[y0:y1, x0:x1]
            subm = m[y0:y1, x0:x1] > 0
            if subm.any():
                p = np.median(subx[subm], axis=0)
            else:
                p = X[v, u]
            pts3.append(np.asarray(p, float))
        pts3 = np.stack(pts3)
        # polygon edge validity
        edge_valid = []
        edge_info = []
        for j in range(n):
            k = (j + 1) % n
            p_j, p_k = pts3[j], pts3[k]
            d3 = float(np.linalg.norm(p_k - p_j))
            dpx = float(np.linalg.norm(ap[k] - ap[j]))
            # an edge is a border-clipping artifact when BOTH endpoints sit on
            # the SAME image border; an edge from an interior vertex to a
            # clipped neighbour is still a real partial contour side.
            both_left = (ap[j, 0] <= border_margin and ap[k, 0] <= border_margin)
            both_right = (ap[j, 0] >= Ws - 1 - border_margin and
                          ap[k, 0] >= Ws - 1 - border_margin)
            both_top = (ap[j, 1] <= border_margin and ap[k, 1] <= border_margin)
            both_bottom = (ap[j, 1] >= Hs - 1 - border_margin and
                           ap[k, 1] >= Hs - 1 - border_margin)
            along_border = both_left or both_right or both_top or both_bottom
            ok = bool((not along_border) and d3 >= min_edge_3d and
                      dpx >= min_edge_px and
                      np.isfinite(p_j).all() and np.isfinite(p_k).all() and
                      p_j[2] > 0.05 and p_k[2] > 0.05)
            edge_valid.append(ok)
            edge_info.append((d3, _unit(p_k - p_j), f"{inst['key']}:e{j}"))
        for j in range(n):
            prev_e = (j - 1) % n
            cur_e = j
            # drop the vertex itself if it lies on/near the image border
            if not (border_margin <= ap[j, 0] <= Ws - 1 - border_margin and
                    border_margin <= ap[j, 1] <= Hs - 1 - border_margin):
                continue
            if not (edge_valid[prev_e] and edge_valid[cur_e]):
                continue  # degenerate/border-parallel adjacency -> drop vertex
            p = pts3[j]
            # incident edge directions pointing away from the vertex
            d_prev = _unit(pts3[prev_e] - p)
            d_next = _unit(pts3[(j + 1) % n] - p)
            if np.linalg.norm(d_prev) < 0.5 or np.linalg.norm(d_next) < 0.5:
                continue
            # straight/near-collinear polygon vertices are not corners
            vang = float(np.degrees(np.arccos(np.clip(
                abs(float(d_prev @ d_next)), 0, 1))))
            if vang < 12.0:
                continue
            inc = [
                dict(type='B', dir=d_prev, edge_id=edge_info[prev_e][2],
                     length=edge_info[prev_e][0],
                     ancestry=(inst['key'], edge_info[prev_e][2]),
                     instance=inst['key'], raw_verified=True),
                dict(type='B', dir=d_next, edge_id=edge_info[cur_e][2],
                     length=edge_info[cur_e][0],
                     ancestry=(inst['key'], edge_info[cur_e][2]),
                     instance=inst['key'], raw_verified=True),
            ]
            c2 = make_corner(p, inc, source=prompt, prompt=prompt,
                             instance_id=inst['key'],
                             corner_uid=f"{inst['key']}:v{j}",
                             orig_source='source_mask_polygon',
                             pix=[float(ap[j, 0]), float(ap[j, 1])],
                             raw_verified=True)
            out.append(c2)
    out.sort(key=lambda c: (-c['degree'], -c['sup']))
    return out[:max_corners]


def source_boundary_points(meta: Dict, masks: np.ndarray,
                           Ds: np.ndarray, Ks: np.ndarray,
                           instances: Optional[List[Dict]] = None,
                           max_points: int = 5000,
                           per_mask_cap: int = 500) -> np.ndarray:
    """3D source mask-boundary point cloud for independent acceptance."""
    if instances is None:
        instances = select_instances(meta, masks)
    from experiments.freereg_multiedge.common import backproject
    X = backproject(Ds.astype(np.float32), Ks)
    pts = []
    if not instances:
        return np.zeros((0, 3), float)
    for inst in instances:
        m = inst['mask']
        er = ndi.binary_erosion(m, structure=np.ones((3, 3)))
        bd = m & ~er
        ys, xs = np.nonzero(bd)
        if len(ys) == 0:
            continue
        z = Ds[ys, xs]
        Hs, Ws = Ds.shape
        ok = (np.isfinite(z) & (z > 0) &
              (ys >= 8) & (ys < Hs - 8) & (xs >= 8) & (xs < Ws - 8))
        ys, xs = ys[ok], xs[ok]
        if len(ys) == 0:
            continue
        step = max(1, len(ys) // per_mask_cap)
        ys, xs = ys[::step], xs[::step]
        pts.append(X[ys, xs])
    if not pts:
        return np.zeros((0, 3), float)
    P = np.concatenate(pts, axis=0)
    P = P[np.isfinite(P).all(1) & (P[:, 2] > 0.05)]
    if len(P) > max_points:
        step = max(1, len(P) // max_points)
        P = P[::step][:max_points]
    return P


def _closest_segments(e1, e2, margin=0.04):
    p1, u1, L1 = np.asarray(e1['p0'], float), _unit(e1['u']), float(e1['length'])
    p2, u2, L2 = np.asarray(e2['p0'], float), _unit(e2['u']), float(e2['length'])
    w0 = p1 - p2
    b = float(u1 @ u2)
    den = 1.0 - b * b
    if den < 1e-6:
        return None
    d = float(u1 @ w0)
    e = float(u2 @ w0)
    t1 = (b * e - d) / den
    t2 = e + b * t1
    if not (-margin <= t1 <= L1 + margin and -margin <= t2 <= L2 + margin):
        return None
    q1 = p1 + t1 * u1
    q2 = p2 + t2 * u2
    return dict(point=0.5 * (q1 + q2), dist=float(np.linalg.norm(q1 - q2)))


def corners_from_edges_unmerged(edges: List[Dict], skel: Optional[np.ndarray],
                               D: np.ndarray, Kt: np.ndarray,
                               tau: float = 0.12) -> List[Dict]:
    """Raw intersection + skeleton-junction corners WITHOUT spatial merging.

    Upstream ``corners_from_edges_and_junctions`` merges any corners within
    0.10 m before our identity-aware cleaner can see them; this function keeps
    all candidates with their incident edges so multi-instance/ancestry
    protection happens before any merge.
    """
    from experiments.freereg_biedge.edge_depth_v2 import (
        crossing_number, _bp, _closest_segments as _cs_up)
    raw = []
    for e1, e2 in combinations(edges, 2):
        ang = float(np.degrees(np.arccos(np.clip(
            abs(e1['u'] @ e2['u']), -1, 1))))
        if ang < 18.0:
            continue
        cl = _cs_up(e1, e2)
        if cl is None:
            continue
        point, dist = cl
        if dist > tau:
            continue
        if e1['type'] == 'B' and e2['type'] == 'B':
            ok_depth = True
            for e in (e1, e2):
                z0, z1 = float(e['p0'][2]), float(e['p1'][2])
                zlo, zhi = min(z0, z1), max(z0, z1)
                slack = max(0.10, 0.15 * max(zlo, 0.1))
                if not (zlo - slack <= float(point[2]) <= zhi + slack):
                    ok_depth = False
                    break
            if not ok_depth:
                continue
        raw.append(dict(x=np.asarray(point, float),
                        edges_obj=[e1, e2],
                        edge_ids=[e1['id'], e2['id']],
                        angle=ang, dist=dist, source='intersection',
                        degree=2))
    if skel is not None and skel.any():
        cn_map = crossing_number(skel)
        jm = skel & (cn_map >= 3)
        jlab, jn = ndi.label(ndi.binary_dilation(jm, np.ones((3, 3))),
                             structure=np.ones((3, 3)))
        X = _bp(D, Kt)
        for ci in range(1, jn + 1):
            ys, xs = np.nonzero((jlab == ci) & skel)
            if len(ys) == 0:
                continue
            P3 = X[ys, xs]
            ok = np.isfinite(P3).all(1) & (P3[:, 2] > 0.05)
            if ok.sum() == 0:
                continue
            x = np.median(P3[ok], axis=0)
            near = []
            for e in edges:
                w = x - e['p0']
                t_raw = float(w @ e['u'])
                if t_raw < -0.08 or t_raw > e['length'] + 0.08:
                    continue
                d = float(np.linalg.norm(e['p0'] + t_raw * e['u'] - x))
                if d < 0.10:
                    near.append(e)
            if len(near) >= 2:
                raw.append(dict(x=np.asarray(x, float), edges_obj=near,
                                edge_ids=[e['id'] for e in near],
                                source='junction', degree=len(near)))
    return raw


def target_corners_clean(corners: List[Dict], edges: List[Dict],
                         Kt: np.ndarray, image_hw: Tuple[int, int],
                         D: Optional[np.ndarray] = None,
                         border_margin: float = 4.0,
                         min_angle_deg: float = 18.0,
                         min_edge_len: float = 0.04,
                         max_edge_len_keep: int = 4,
                         merge_dist: float = 0.08,
                         max_corners: int = 120) -> List[Dict]:
    """Target corner cleanup with aligned incident-edge descriptors.

    - drop corners near the image border (depth FOV clipping);
    - cluster near-parallel incident edges (<min_angle_deg apart) and keep the
      longest/support edge per cluster;
    - require >=2 distinct incident edges passing min_edge_len;
    - for 2-edge intersection corners snap to the actual finite segment
      intersection when consistent;
    - merge spatially close corners only when they share an incident edge or
      are geometric duplicates with overlapping plane ancestry (multi-instance
      corners from different planes/instances are preserved).
    """
    edge_by_id = {e['id']: e for e in edges}
    H, W = image_hw
    cos_thr = float(np.cos(np.radians(min_angle_deg)))
    items = []
    for c in corners:
        eids = [eid for eid in c.get('edge_ids', []) if eid in edge_by_id]
        if len(eids) < 2:
            continue
        es = [edge_by_id[e] for e in eids]
        # directional dedup by undirected angle, prefer longer / raw_verified
        es.sort(key=lambda e: (-float(e['length']),
                               -bool(e.get('raw_verified', False))))
        uniq = []
        for e in es:
            dup = False
            for q in uniq:
                if abs(float(e['u'] @ q['u'])) > cos_thr - 1e-9:
                    dup = True
                    break
            if not dup:
                uniq.append(e)
        uniq = [e for e in uniq if float(e['length']) >= min_edge_len]
        uniq = uniq[:max_edge_len_keep]
        if len(uniq) < 2:
            continue
        # ensure pairwise angles satisfy min_angle_deg
        ang_ok = True
        for a in range(len(uniq)):
            for b in range(a + 1, len(uniq)):
                ang = np.degrees(np.arccos(np.clip(
                    abs(float(uniq[a]['u'] @ uniq[b]['u'])), 0, 1)))
                if ang < min_angle_deg - 1e-6:
                    ang_ok = False
                    break
            if not ang_ok:
                break
        if not ang_ok:
            continue
        x = np.asarray(c['x'], float)
        if c.get('source') == 'intersection' and len(uniq) == 2:
            cl = _closest_segments(uniq[0], uniq[1])
            if cl is not None and cl['dist'] <= 0.08:
                if (np.linalg.norm(cl['point'] - x) <= 0.15 and
                        cl['point'][2] > 0.1):
                    x = cl['point']
        if not np.isfinite(x).all() or x[2] <= 0.1:
            continue
        u = float(Kt[0, 0] * x[0] / x[2] + Kt[0, 2])
        v = float(Kt[1, 1] * x[1] / x[2] + Kt[1, 2])
        if not (border_margin <= u <= W - 1 - border_margin and
                border_margin <= v <= H - 1 - border_margin):
            continue
        plane_labels = sorted(set(
            pl for e in uniq for pl in e.get('parent_plane_ids', [])))
        inc = []
        for e in uniq:
            typ = str(e['type'])
            inc.append(dict(
                type=typ, dir=_unit(e['u']),
                dihedral=float(e.get('dihedral', 0.0)) if typ == 'C' else None,
                edge_id=e['id'], length=float(e['length']),
                raw_verified=bool(e.get('raw_verified', False)),
                plane_label=int(e.get('plane_label', -1)),
                ancestry=tuple(e.get('parent_plane_ids', [])),
                boundary_origin=e.get('geometry_origin', ''),
            ))
        item = make_corner(
            x, inc, source=c.get('source', 'intersection'),
            plane_labels=plane_labels,
            pix=[float(u), float(v)],
            raw_verified=bool(any(e.get('raw_verified', False) for e in uniq)),
            raw_verified_all=bool(all(e.get('raw_verified', False) for e in uniq)),
            orig_degree=int(c.get('degree', len(eids))))
        items.append(item)

    # spatial merge preserving distinct instances
    items.sort(key=lambda c: (-c['degree'], -c['sup']))
    merged = []
    for c in items:
        hit = None
        ceids = {e['edge_id'] for e in c['incident']}
        for m in merged:
            if np.linalg.norm(c['x'] - m['x']) >= merge_dist:
                continue
            meids = {e['edge_id'] for e in m['incident']}
            shared = ceids & meids
            planes_c = set(c.get('plane_labels', []))
            planes_m = set(m.get('plane_labels', []))
            # geometric duplicate edges from same plane ancestry
            geo_dup = bool(planes_c & planes_m) and len(ceids) == 2 and len(meids) == 2
            # multi-instance guard: never merge purely by proximity when
            # incident edges and plane ancestry are disjoint
            if shared or (geo_dup and (planes_c & planes_m)):
                hit = m
                break
        if hit is None:
            merged.append(c)
        else:
            # union incident edges (compare against EXISTING hit edge ids),
            # then rebuild ALL derived descriptor fields from the final set
            hit_eids = {e['edge_id'] for e in hit['incident']}
            all_inc = hit['incident'] + [e for e in c['incident']
                                         if e['edge_id'] not in hit_eids]
            all_inc.sort(key=lambda e: (-float(e.get('length', 0.0)),))
            uniq = []
            for e in all_inc:
                dup = False
                for q in uniq:
                    if abs(float(e['dir'] @ q['dir'])) > cos_thr - 1e-9:
                        dup = True
                        break
                if not dup:
                    uniq.append(e)
            uniq = uniq[:max_edge_len_keep]
            if len(uniq) >= 2:
                hit['incident'] = uniq
                hit['types'] = [e['type'] for e in uniq]
                hit['dirs'] = [e['dir'] for e in uniq]
                angs = []
                for a in range(len(uniq)):
                    for b in range(a + 1, len(uniq)):
                        angs.append(float(np.degrees(np.arccos(np.clip(
                            abs(float(uniq[a]['dir'] @ uniq[b]['dir'])), 0, 1)))))
                hit['angles'] = sorted(angs)
                hit['dihedrals'] = sorted(
                    float(e['dihedral']) for e in uniq
                    if e.get('type') == 'C' and
                    e.get('dihedral') is not None)
                hit['degree'] = len(uniq)
                hit['sup'] = float(sum(float(e.get('length', 0.0)) for e in uniq))
                hit['plane_labels'] = sorted(set(hit.get('plane_labels', [])) |
                                             planes_c)
                hit['raw_verified'] = bool(any(e.get('raw_verified', False)
                                               for e in uniq))
                hit['raw_verified_all'] = bool(all(e.get('raw_verified', False)
                                                   for e in uniq))
                hit['edge_ids'] = [e['edge_id'] for e in uniq]

    out = []
    for i, c in enumerate(merged):
        c = dict(c)
        c['cid'] = i
        c['edge_ids'] = [e['edge_id'] for e in c['incident']]
        c['ancestry_key'] = tuple(sorted(
            (e.get('edge_id'), round(float(e.get('length', 0.0)), 3))
            for e in c['incident']))
        out.append(c)
    out.sort(key=lambda c: (-c['degree'], -c['sup']))
    for i, c in enumerate(out):
        c['cid'] = i
    return out[:max_corners]
