"""Edge-point key-structure sampling for cross-modal correspondence (EdgePX).

Training-free, no GT, no FreeReg branch/features/cache.
Source key structures are organized by SAM3 instances (objects/planes); DA3
metric depth provides 3D lifting, tangents, side plane normals, typed
B/C/P edges and supplementary edges explicitly tied to SAM3 key structures
(boundary band / inside instance / near-boundary relation).
Target: raw_recon depth-plane edges only (raw_holdout is NEVER used here).
Every edge point carries type, tangent, side normals, dihedral, jump,
edge id/length/position, pixel and neighborhood structure
(mid / endpoint / corner / T-junction).
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from experiments.freereg_arch import state_clean as SC
from experiments.freereg_multiedge.common import backproject
from experiments.freereg_biedge.depth_plane_target import extract_target_structure_edges

EDGEPX_CFG = dict(
    source_mode='da3+sam3',      # da3+sam3 | da3 | sam3
    source_step=0.06,
    target_step=0.06,
    source_budget=500,
    sam3_budget=250,
    da3_budget=250,
    target_maxpts=500,
    sam3_per_instance_cap=80,
    src_resize=(640, 480),
    seed=0,
    max_side_normals=3,
    border_margin_px=4.0,
    source_max_edges=160,
    nbr_radius=0.10,
    sam3_boundary_near_px=10.0,
    da3_supplement_near_px=14.0,
)


def _unit(v):
    v = np.asarray(v, float)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else np.zeros(3, float)


def _normals_from_planes(parent_ids, plane_normals, max_k=3):
    rows = np.zeros((max_k, 3), float)
    mask = np.zeros(max_k, bool)
    if plane_normals is None:
        return rows, mask
    k = 0
    for p in sorted(set(int(x) for x in (parent_ids or []))):
        if 0 <= p < len(plane_normals) and k < max_k:
            n = _unit(plane_normals[p])
            if np.linalg.norm(n) > 0.5:
                rows[k] = n; mask[k] = True; k += 1
    return rows, mask


def _endpoint_graph(edges, radius=0.10, angle_deg=20.0):
    ends, dirs, eids = [], [], []
    for e in edges:
        p0 = np.asarray(e['p0'], float); p1 = np.asarray(e['p1'], float)
        u = _unit(e['u']); lid = e.get('id', len(ends) // 2)
        ends.extend([p0, p1]); dirs.extend([u, u]); eids.extend([lid, lid])
    if not ends:
        return dict(end_pts=np.zeros((0, 3)), end_dir=np.zeros((0, 3)),
                    end_edge=np.zeros(0), node_type=[], node_deg=np.zeros(0),
                    node_turn=np.zeros(0), tree=None)
    EP = np.stack(ends); UD = np.stack(dirs); EE = np.array(eids)
    tree = cKDTree(EP)
    cos_thr = float(np.cos(np.radians(angle_deg)))
    node_type, node_deg, node_turn = [], [], []
    for i in range(len(EP)):
        j = tree.query_ball_point(EP[i], radius)
        other = [jj for jj in j if EE[jj] != EE[i] and
                 abs(float(UD[i] @ UD[jj])) < cos_thr - 1e-9]
        deg = 1 + len(other)
        turns = [float(np.degrees(np.arccos(np.clip(
            abs(float(UD[i] @ UD[jj])), 0, 1)))) for jj in other]
        node_deg.append(deg)
        node_turn.append(float(max(turns)) if turns else 0.0)
        if deg >= 3:
            node_type.append('T')
        elif deg == 2 and node_turn[-1] >= 25.0:
            node_type.append('corner')
        else:
            node_type.append('end' if deg == 2 else 'none')
    return dict(end_pts=EP, end_dir=UD, end_edge=EE,
                node_type=node_type, node_deg=np.asarray(node_deg),
                node_turn=np.asarray(node_turn), tree=tree)


def _package_records(records: List[Dict]) -> Dict:
    if not records:
        return dict(P=np.zeros((0, 3)), U=np.zeros((0, 3)),
                    T=np.zeros(0, dtype=object), D=np.zeros(0),
                    J=np.zeros(0), E=np.zeros(0, dtype=object),
                    EL=np.zeros(0), F=np.zeros(0),
                    NS=np.zeros((0, 3, 3)), NSM=np.zeros((0, 3), bool),
                    PIX=np.zeros((0, 2)), KIND=np.zeros(0, dtype=object),
                    NDEG=np.zeros(0), NTURN=np.zeros(0), NCD=np.zeros(0),
                    SRC_KIND=np.zeros(0, dtype=object),
                    SAM3_PROMPT=np.zeros(0, dtype=object),
                    SAM3_INST=np.zeros(0, dtype=object),
                    SAM3_REL=np.zeros(0, dtype=object),
                    KEY=np.zeros(0, bool), records=[])
    return dict(
        P=np.stack([r['x'] for r in records]),
        U=np.stack([r['u'] for r in records]),
        T=np.array([r['type'] for r in records], dtype=object),
        D=np.array([r['dihedral'] for r in records], float),
        J=np.array([r['depth_jump'] for r in records], float),
        E=np.array([r['edge_id'] for r in records], dtype=object),
        EL=np.array([r['edge_len'] for r in records], float),
        F=np.array([r['f'] for r in records], float),
        NS=np.stack([r['side_normals'] for r in records]),
        NSM=np.stack([r['side_mask'] for r in records]),
        PIX=np.stack([r['pix'] for r in records]),
        KIND=np.array([r['kind'] for r in records], dtype=object),
        NDEG=np.array([r['nbr_deg'] for r in records], float),
        NTURN=np.array([r['nbr_turn'] for r in records], float),
        NCD=np.array([r['nbr_corner_dist'] for r in records], float),
        SRC_KIND=np.array([r['source_kind'] for r in records], dtype=object),
        SAM3_PROMPT=np.array([r.get('sam3_prompt', '') for r in records], dtype=object),
        SAM3_INST=np.array([r.get('sam3_instance', '') for r in records], dtype=object),
        SAM3_REL=np.array([r.get('sam3_rel', '') for r in records], dtype=object),
        KEY=np.array([r.get('key_structure', False) for r in records], bool),
        records=records,
    )


def _concat_clouds(a: Dict, b: Dict) -> Dict:
    if len(a['P']) == 0:
        return b
    if len(b['P']) == 0:
        return a
    out = {}
    for k in a:
        if k == 'records':
            out[k] = a[k] + b[k]
        elif isinstance(a[k], np.ndarray) and a[k].ndim >= 1:
            out[k] = np.concatenate([a[k], b[k]], axis=0)
        else:
            out[k] = a[k]
    return out


def _sample_edges(edges, plane_normals, K, img_hw, step, maxpts, seed,
                  max_side=3, pix_scale=None, border_margin=4.0,
                  source_kind='da3_structure'):
    H, W = img_hw
    eg = _endpoint_graph(edges)
    corner_pos = [eg['end_pts'][i] for i, tp in enumerate(eg['node_type'])
                  if tp in ('corner', 'T')]
    ctree = cKDTree(np.stack(corner_pos)) if corner_pos else None
    records = []
    for e in edges:
        L = float(e.get('length', 0.0))
        if L < 0.06:
            continue
        p0 = np.asarray(e['p0'], float); u = _unit(e['u'])
        if np.linalg.norm(u) < 0.5:
            continue
        pids = e.get('parent_plane_ids', None) or [e.get('plane_label', -1)]
        ns, nmask = _normals_from_planes(pids, plane_normals, max_k=max_side)
        n_samp = max(2, int(np.ceil(L / max(step, 1e-6))))
        for ti in range(n_samp):
            f = (ti + 0.5) / n_samp
            p = p0 + f * L * u
            if not np.isfinite(p).all() or p[2] <= 0.05:
                continue
            uv = K @ p
            if uv[2] <= 1e-6:
                continue
            up, vp = float(uv[0] / uv[2]), float(uv[1] / uv[2])
            pix = ([up * pix_scale[0], vp * pix_scale[1]] if pix_scale is not None
                   else [up, vp])
            d0 = f * L; d1 = (1.0 - f) * L
            end_pos = p0 if d0 <= d1 else (p0 + L * u)
            ntp, ndeg, nturn = 'none', 1, 0.0
            if eg['tree'] is not None:
                jj = eg['tree'].query_ball_point(end_pos, 0.02)
                eid = e.get('id', None)
                own = [k for k in jj if eid is not None and eg['end_edge'][k] == eid]
                if not own:
                    own = jj
                if own:
                    k0 = own[0]
                    ntp = eg['node_type'][k0]; ndeg = int(eg['node_deg'][k0])
                    nturn = float(eg['node_turn'][k0])
            d_end = min(d0, d1)
            kind = ((ntp if ntp in ('T', 'corner') else 'endpoint')
                    if d_end <= 0.08 else 'mid')
            ncd = float(ctree.query(p)[0]) if ctree is not None else 999.0
            records.append(dict(
                x=p, u=u, type=str(e.get('type', 'B')),
                dihedral=float(e.get('dihedral', 0.0) or 0.0),
                depth_jump=float(e.get('depth_jump', 0.0) or 0.0),
                edge_id=str(e.get('id', -1)), edge_len=L, f=float(f),
                side_normals=ns, side_mask=nmask, pix=np.asarray(pix, float),
                kind=str(kind), nbr_deg=ndeg, nbr_turn=nturn,
                nbr_corner_dist=ncd, source_kind=source_kind,
                sam3_prompt='', sam3_instance='', sam3_rel='',
                key_structure=False))
    if not records:
        return _package_records([])
    if len(records) > maxpts:
        rng = np.random.RandomState(seed)
        sel = rng.choice(len(records), maxpts, replace=False)
        records = [records[i] for i in sel]
    return _package_records(records)


def _stratified_take(records: List[Dict], budget: int, key: str, seed: int):
    """Deterministic per-key proportional allocation of a point budget."""
    if budget <= 0 or not records:
        return []
    budget = min(int(budget), len(records))
    groups = {}
    for r in records:
        groups.setdefault(str(r.get(key, '') or '_none'), []).append(r)
    names = sorted(groups)
    total = len(records)
    quotas = {}
    frac = {}
    used = 0
    for n in names:
        exact = budget * len(groups[n]) / float(total)
        q = int(np.floor(exact))
        quotas[n] = q; frac[n] = exact - q; used += q
    rem = budget - used
    for n in sorted(names, key=lambda z: (-frac[z], z)):
        if rem <= 0:
            break
        quotas[n] += 1; rem -= 1
    out = []
    used_idx = set()
    for n in names:
        g = groups[n]; q = min(quotas[n], len(g))
        if q <= 0:
            continue
        if q >= len(g):
            picks = list(range(len(g)))
        else:
            picks = sorted(set(int(i) for i in np.round(
                np.linspace(0, len(g) - 1, q)).astype(int)))
            # fill any rounding-collapsed positions deterministically
            if len(picks) < q:
                for i in range(len(g)):
                    if i not in set(picks):
                        picks.append(i)
                        if len(picks) >= q:
                            break
                picks = sorted(picks[:q])
        for i in picks:
            out.append(g[i])
            used_idx.add((id(g), i))
    if len(out) < budget:
        for r in records:
            if len(out) >= budget:
                break
            if r not in out:
                out.append(r)
    if len(out) > budget:
        out = out[:budget]
    return out


def _depth_gradient_normals(D, K):
    X = backproject(D.astype(np.float32), K)
    gx = cv2.Sobel(X, cv2.CV_32F, 1, 0, ksize=5)
    gy = cv2.Sobel(X, cv2.CV_32F, 0, 1, ksize=5)
    N = cv2.GaussianBlur(np.cross(gx, gy), (5, 5), 0)
    N = N / np.maximum(np.linalg.norm(N, axis=2, keepdims=True), 1e-9)
    return X, N


def _local_inside_depth(Ds, m, u, v, rad=3):
    """Local same-side valid depth at contour pixel (mask-interior side)."""
    y0, y1 = max(0, v - rad), min(Ds.shape[0], v + rad + 1)
    x0, x1 = max(0, u - rad), min(Ds.shape[1], u + rad + 1)
    sub = Ds[y0:y1, x0:x1]
    msub = np.asarray(m[y0:y1, x0:x1], bool)
    vals = sub[msub & np.isfinite(sub) & (sub > 0.05)]
    if vals.size:
        return float(np.median(vals))
    z = float(Ds[v, u])
    if np.isfinite(z) and z > 0.05:
        return z
    # nearest valid inside mask pixel in small window
    ys, xs = np.nonzero(msub & np.isfinite(sub) & (sub > 0.05))
    if len(ys):
        return float(np.median(sub[ys, xs]))
    return None


def _sam3_masks_resized(instances, Wr, Hr):
    out = []
    for inst in instances:
        m = cv2.resize(inst['mask'].astype(np.uint8), (Wr, Hr),
                       interpolation=cv2.INTER_NEAREST).astype(bool)
        out.append((inst, m))
    return out


def _annotate_da3_sam3(cloud: Dict, instances, W0, H0, Wr, Hr,
                       near_px=10.0, adjacent_px=14.0):
    """Attach explicit SAM3 association to DA3 structural edge samples.

    Relations: inside_instance / boundary_band / adjacent_plane; samples with
    no SAM3 relation remain unassociated unless source_mode=='da3'.
    """
    if len(cloud['P']) == 0 or not instances:
        return cloud
    mlist = _sam3_masks_resized(instances, Wr, Hr)
    dts = []
    for inst, m in mlist:
        er = ndi.binary_erosion(m, structure=np.ones((3, 3)))
        bd = m & ~er
        dts.append(ndi.distance_transform_edt(~bd).astype(np.float32)
                   if bd.any() else np.full((Hr, Wr), 1e6, np.float32))
    for r in cloud['records']:
        u0 = r['pix'][0] * (Wr / float(W0))
        v0 = r['pix'][1] * (Hr / float(H0))
        ui = int(np.clip(round(u0), 0, Wr - 1))
        vi = int(np.clip(round(v0), 0, Hr - 1))
        inside_i = None; best_i = None; best_d = 1e9
        for k, (inst, m) in enumerate(mlist):
            if m[vi, ui] and inside_i is None:
                inside_i = k
            d = float(dts[k][vi, ui])
            if d < best_d:
                best_d = d; best_i = k
        if inside_i is not None:
            inst = mlist[inside_i][0]
            r['sam3_prompt'] = str(inst['prompt'])
            r['sam3_instance'] = str(inst['key'])
            r['sam3_rel'] = 'inside_instance'
            r['key_structure'] = True
        elif best_i is not None and best_d <= near_px:
            inst = mlist[best_i][0]
            r['sam3_prompt'] = str(inst['prompt'])
            r['sam3_instance'] = str(inst['key'])
            r['sam3_rel'] = 'boundary_band'
            r['key_structure'] = True
        elif best_i is not None and best_d <= adjacent_px:
            inst = mlist[best_i][0]
            r['sam3_prompt'] = str(inst['prompt'])
            r['sam3_instance'] = str(inst['key'])
            r['sam3_rel'] = 'near_boundary'
            r['key_structure'] = True
        else:
            r['sam3_rel'] = 'unassociated'
            r['key_structure'] = False
    for i, r in enumerate(cloud['records']):
        cloud['SAM3_PROMPT'][i] = r['sam3_prompt']
        cloud['SAM3_INST'][i] = r['sam3_instance']
        cloud['SAM3_REL'][i] = r['sam3_rel']
        cloud['KEY'][i] = bool(r['key_structure'])
    return cloud


def _local_plane_normal(X3, sel_mask):
    """Fit a local plane normal from same-side valid 3D points only."""
    pts = X3[sel_mask]
    pts = pts[np.isfinite(pts).all(1) & (pts[:, 2] > 0.05)]
    if len(pts) < 6:
        return np.zeros(3)
    c = pts.mean(0)
    Q = pts - c
    try:
        _, _, Vt = np.linalg.svd(Q, full_matrices=False)
    except np.linalg.LinAlgError:
        return np.zeros(3)
    n = _unit(Vt[-1])
    if n[2] < 0:
        n = -n
    return n


def _sam3_contour_cloud(instances, Ds_r, Ks_r, st, W0, H0, Wr, Hr,
                        step=0.06, budget=250, per_instance_cap=80,
                        seed=0, near_px=8.0):
    """Sample SAM3 mask-boundary pixels with geometry lifted by DA3 depth.

    Guarantees: 3D point lies on the PIXEL ray (pix_s consistency); depth is
    local same-side mask-interior valid depth (no whole-instance median);
    tangent comes from the same-side 3D contour; side normals are fitted from
    same-side valid depth patches (not cross-edge gradient); type is
    B(depth jump>0.10) / C(no jump & dihedral>=25deg) / P(planar/semantic).
    """
    if not instances or Ds_r is None or Ds_r.size == 0:
        return _package_records([])
    Xmap, Ngrid = _depth_gradient_normals(Ds_r, Ks_r)
    fx, fy, cx, cy = float(Ks_r[0, 0]), float(Ks_r[1, 1]), \
        float(Ks_r[0, 2]), float(Ks_r[1, 2])
    records_by_inst = []
    for inst in instances:
        m = cv2.resize(inst['mask'].astype(np.uint8), (Wr, Hr),
                       interpolation=cv2.INTER_NEAREST)
        mb = m.astype(bool)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            continue
        c = max(cnts, key=cv2.contourArea)[:, 0, :]
        Nc = len(c)
        if Nc < 12:
            continue
        zs_c = Ds_r[c[:, 1], c[:, 0]]
        zmed = float(np.nanmedian(zs_c[zs_c > 0])) if np.any(zs_c > 0) else 2.0
        px_m = zmed / max(fx, 1.0)
        stride = max(2, int(round(max(step, 0.04) / max(px_m, 1e-3))))
        recs = []
        for idx in range(0, Nc, stride):
            u, v = int(c[idx, 0]), int(c[idx, 1])
            if not (near_px <= u < Wr - near_px and near_px <= v < Hr - near_px):
                continue
            z_in = _local_inside_depth(Ds_r, mb, u, v, rad=3)
            if z_in is None:
                continue
            ray = np.array([(u - cx) / fx, (v - cy) / fy, 1.0], float)
            p = ray * z_in
            if not (np.isfinite(p).all() and p[2] > 0.08):
                continue

            def _contour_p(k):
                uk, vk = int(c[k % Nc, 0]), int(c[k % Nc, 1])
                zk = _local_inside_depth(Ds_r, mb, uk, vk, rad=2)
                if zk is None:
                    return None
                return np.array([(uk - cx) / fx, (vk - cy) / fy, 1.0]) * zk
            pa = _contour_p(idx - stride); pb = _contour_p(idx + stride)
            if pa is None or pb is None:
                continue
            tang = _unit(pb - pa)
            if np.linalg.norm(tang) < 0.5:
                continue
            # local inside/outside same-side masks
            rad = 6
            y0, y1 = max(0, v - rad), min(Hr, v + rad + 1)
            x0, x1 = max(0, u - rad), min(Wr, u + rad + 1)
            yy, xx = np.mgrid[y0:y1, x0:x1]
            sub_m = mb[y0:y1, x0:x1]
            dist2 = (yy - v) ** 2 + (xx - u) ** 2
            valid_d = np.isfinite(Ds_r[y0:y1, x0:x1]) & (Ds_r[y0:y1, x0:x1] > 0.05)
            in_sel = sub_m & (dist2 <= 25) & valid_d
            out_sel = (~sub_m) & (dist2 >= 9) & (dist2 <= 49) & valid_d
            n_in = _local_plane_normal(Xmap[y0:y1, x0:x1], in_sel)
            if np.linalg.norm(n_in) < 0.5:
                n_in = _unit(Ngrid[v, u])
            n_out = _local_plane_normal(Xmap[y0:y1, x0:x1], out_sel)
            if np.linalg.norm(n_out) < 0.5:
                zo_g = Ds_r[y0:y1, x0:x1][out_sel]
                zo_g = zo_g[zo_g > 0.05]
                if len(zo_g) >= 3:
                    n_out = _unit(np.median(Ngrid[y0:y1, x0:x1][out_sel], axis=0))
            jump = 0.0
            zo = Ds_r[y0:y1, x0:x1][out_sel]
            if len(zo) >= 3:
                jump = abs(z_in - float(np.median(zo)))
            ns_rows = np.zeros((3, 3), float); nmask = np.zeros(3, bool)
            if np.linalg.norm(n_in) > 0.5:
                ns_rows[0] = n_in; nmask[0] = True
            if np.linalg.norm(n_out) > 0.5:
                ns_rows[1] = n_out; nmask[1] = True
            dih = 0.0
            if nmask.sum() >= 2:
                dih = float(np.degrees(np.arccos(np.clip(
                    abs(float(ns_rows[0] @ ns_rows[1])), 0, 1))))
            if jump > 0.10:
                typ = 'B'
            elif dih >= 25.0:
                typ = 'C'
            else:
                typ = 'P'
            turn = 0.0
            p_a2 = _contour_p(idx - 2 * stride); p_b2 = _contour_p(idx + 2 * stride)
            if p_a2 is not None and p_b2 is not None:
                va2 = _unit(p - p_a2); vb2 = _unit(p_b2 - p)
                if np.linalg.norm(va2) > .5 and np.linalg.norm(vb2) > .5:
                    turn = float(np.degrees(np.arccos(np.clip(
                        abs(float(va2 @ vb2)), 0, 1))))
            kind = 'corner' if turn >= 25.0 else 'mid'
            recs.append(dict(
                x=p, u=tang, type=typ, dihedral=dih, depth_jump=float(jump),
                edge_id=f"sam3:{inst['key']}:{idx}",
                edge_len=float(stride * px_m * 2.0), f=0.5,
                side_normals=ns_rows, side_mask=nmask,
                pix=np.asarray([u * (W0 / float(Wr)), v * (H0 / float(Hr))], float),
                kind=kind, nbr_deg=2, nbr_turn=turn,
                nbr_corner_dist=0.0 if kind == 'corner' else 999.0,
                source_kind='sam3_contour', sam3_prompt=str(inst['prompt']),
                sam3_instance=str(inst['key']), sam3_rel='contour',
                key_structure=True))
        if per_instance_cap > 0 and len(recs) > per_instance_cap:
            idxs = np.round(np.linspace(0, len(recs) - 1,
                                        per_instance_cap)).astype(int)
            recs = [recs[i] for i in sorted(set(idxs.tolist()))]
        records_by_inst.append((str(inst['key']), recs))
    all_recs = [r for _, recs in records_by_inst for r in recs]
    if not all_recs:
        return _package_records([])
    if budget <= 0:
        return _package_records([])
    budget = min(int(budget), len(all_recs))
    # per-instance proportional quota (deterministic; total == budget)
    sizes = {k: len(recs) for k, recs in records_by_inst}
    total = len(all_recs)
    quotas = {}
    used = 0; frac = {}
    for k in sorted(sizes):
        exact = budget * sizes[k] / float(total)
        q = int(np.floor(exact)); quotas[k] = q
        frac[k] = exact - q; used += q
    rem = budget - used
    for k in sorted(sizes, key=lambda z: (-frac[z], z)):
        if rem <= 0:
            break
        quotas[k] += 1; rem -= 1
    out = []
    for k, recs in records_by_inst:
        q = min(quotas.get(k, 0), len(recs))
        if q <= 0:
            continue
        if q >= len(recs):
            out.extend(recs)
        else:
            idxs = sorted(set(int(i) for i in np.round(
                np.linspace(0, len(recs) - 1, q)).astype(int)))
            if len(idxs) < q:
                for i in range(len(recs)):
                    if i not in set(idxs):
                        idxs.append(i)
                        if len(idxs) >= q:
                            break
                idxs = sorted(idxs[:q])
            out.extend([recs[i] for i in idxs])
    return _package_records(out[:budget])


def build_source_cloud(assets: Dict, cfg: Optional[Dict] = None):
    c = dict(EDGEPX_CFG, **(cfg or {}))
    t0 = time.time()
    Ds = assets['Ds']; Ks = assets['Ks']
    H0, W0 = Ds.shape
    Wr, Hr = c['src_resize']
    ds = cv2.resize(Ds, (Wr, Hr), interpolation=cv2.INTER_NEAREST)
    Ks_r = Ks.copy()
    Ks_r[0, 0] *= Wr / float(W0); Ks_r[1, 1] *= Hr / float(H0)
    Ks_r[0, 2] *= Wr / float(W0); Ks_r[1, 2] *= Hr / float(H0)
    instances = SC.select_instances(assets['meta'], assets['masks'])
    t1 = time.time()
    st = None
    if c['source_mode'] in ('da3', 'da3+sam3'):
        st = extract_target_structure_edges(ds, Ks_r,
                                            max_edges=c['source_max_edges'],
                                            view_ns='src_da3')
    t_struct = time.time() - t1
    t2 = time.time()
    cloud = _package_records([])
    budget_total = int(c['source_budget'])
    if c['source_mode'] in ('da3', 'da3+sam3') and st is not None:
        da3_budget = (budget_total - int(c['sam3_budget'])
                      if c['source_mode'] == 'da3+sam3' else budget_total)
        c_da3 = _sample_edges(
            st['edges'], st['merge']['plane_normals'], Ks_r, (Hr, Wr),
            step=c['source_step'], maxpts=max(da3_budget * 3, 300),
            seed=c['seed'], max_side=c['max_side_normals'],
            pix_scale=(W0 / float(Wr), H0 / float(Hr)),
            border_margin=c['border_margin_px'], source_kind='da3_structure')
        c_da3 = _annotate_da3_sam3(
            c_da3, instances, W0, H0, Wr, Hr,
            near_px=c['sam3_boundary_near_px'],
            adjacent_px=c['da3_supplement_near_px'])
        if c['source_mode'] == 'da3+sam3':
            # DA3 supplement must be explicitly tied to SAM3 key structures;
            # no silent fallback to unassociated DA3 points.
            rel_keep = {'inside_instance', 'boundary_band', 'near_boundary'}
            if instances:
                kept = [r for r in c_da3['records']
                        if r.get('sam3_rel') in rel_keep]
                kept = _stratified_take(kept, da3_budget, 'sam3_instance',
                                        c['seed'] + 3) if kept else []
            else:
                kept = []
            c_da3 = _package_records(kept)
        elif c['source_mode'] == 'da3':
            recs = _stratified_take(c_da3['records'], da3_budget,
                                    'edge_id', c['seed'] + 3)
            c_da3 = _package_records(recs)
        cloud = c_da3
    if c['source_mode'] in ('sam3', 'da3+sam3'):
        sam_budget = (int(c['sam3_budget']) if c['source_mode'] == 'da3+sam3'
                      else budget_total)
        c_sam = _sam3_contour_cloud(
            instances, ds, Ks_r, st, W0, H0, Wr, Hr,
            step=c['source_step'], budget=sam_budget,
            per_instance_cap=max(12, min(int(c['sam3_per_instance_cap']),
                                         int(sam_budget))),
            seed=c['seed'], near_px=c['border_margin_px'] + 4)
        cloud = _concat_clouds(cloud, c_sam)
    if len(cloud['P']) > budget_total:
        recs = _stratified_take(cloud['records'], budget_total,
                                'source_kind', c['seed'] + 11)
        cloud = _package_records(recs)
    t_samp = time.time() - t2
    rel_counts = {}
    kind_counts = {}
    for r in cloud['records']:
        rel_counts[r.get('sam3_rel', '')] = rel_counts.get(r.get('sam3_rel', ''), 0) + 1
        kind_counts[r.get('kind', '')] = kind_counts.get(r.get('kind', ''), 0) + 1
    info = dict(
        source_mode=c['source_mode'],
        n_instances=len(instances),
        instance_prompts={k: sum(1 for z in instances if z['prompt'] == k)
                          for k in sorted(set(z['prompt'] for z in instances))},
        n_edges=len(st['edges']) if st is not None else 0,
        n_points=len(cloud['P']),
        n_points_da3=int(np.sum(cloud['SRC_KIND'] == 'da3_structure')),
        n_points_sam3=int(np.sum(cloud['SRC_KIND'] == 'sam3_contour')),
        budget_total=budget_total,
        sam3_budget=int(c['sam3_budget']),
        da3_budget=int(c['da3_budget']),
        rel_counts=rel_counts, kind_counts=kind_counts,
        source_load_time_s=t1 - t0,
        source_structure_time_s=t_struct,
        source_sampling_time_s=t_samp,
        source_total_time_s=time.time() - t0,
    )
    return cloud, info


def build_target_cloud(assets: Dict, cfg: Optional[Dict] = None):
    c = dict(EDGEPX_CFG, **(cfg or {}))
    t0 = time.time()
    base = assets['base']
    Kt = assets['Kt']
    Ht, Wt = assets['raw'].shape
    cloud = _sample_edges(
        base['edges'], base['merge']['plane_normals'], Kt, (Ht, Wt),
        step=c['target_step'], maxpts=int(c['target_maxpts']),
        seed=c['seed'] + 7, max_side=c['max_side_normals'],
        pix_scale=None, border_margin=c['border_margin_px'],
        source_kind='target_base')
    info = dict(n_edges=len(base['edges']), n_points=len(cloud['P']),
                target_sampling_time_s=time.time() - t0)
    return cloud, info
