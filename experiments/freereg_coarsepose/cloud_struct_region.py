"""Cloud-side structural boundaries: region growth + boundary containment.

Wrapper around region_sample_probe.extract_regions producing the same cloud/maps
schema as cloud_struct.py for matching/validation. No GT / no manual labels.
"""
from __future__ import annotations
import time
import numpy as np
import cv2
from skimage.morphology import skeletonize
from experiments.freereg_biedge.edge_depth_v2 import crossing_number
from experiments.freereg_coarsepose import region_sample_probe as RP
from experiments.freereg_coarsepose import cloud_utils as CU
from experiments.freereg_coarsepose import cloud_region_edges as CE

CFG = dict(
    stride=2, local_ang=16.0, global_ang=32.0, jump_thr=0.08,
    plane_tol=0.12, min_px=180, max_rms=0.10,
    merge_ang=20.0, merge_rms=0.12, merge_dist=0.12, merge_iters=20,
    absorb_ang=32.0, absorb_tol=0.12, absorb_iters=4,
    contain_ratio=0.80, contain_frac=0.55, crease_deg=22.0,
    occl_jump=0.085, suppress_inner_boundary=True, min_boundary_comp=8,
    target_max_points=180, boundary_cell_px=8, max_node_points=70, seed=0,
    noise_adaptive=False, sigma_ref=0.0023, sigma_clip=(0.5, 2.0),
)


def build_target_cloud_region(assets, target_depth, cfg=None, target_mode='dense'):
    c = dict(CFG, **(cfg or {}))
    t0 = time.time()
    K = np.asarray(assets['Kt'], float)
    D = np.asarray(target_depth, np.float32)
    valid_full = np.isfinite(D) & (D > 0.1)
    out = RP.extract_regions(
        np.where(valid_full, D, 0.0), K,
        stride=int(c['stride']), local_ang=float(c['local_ang']),
        global_ang=float(c['global_ang']), jump_thr=float(c['jump_thr']),
        plane_tol=float(c['plane_tol']), min_px=int(c['min_px']),
        max_rms=float(c['max_rms']), contain_ratio=float(c['contain_ratio']),
        contain_frac=float(c['contain_frac']), crease_deg=float(c['crease_deg']),
        occl_jump=float(c['occl_jump']), merge_ang=float(c['merge_ang']),
        merge_rms=float(c['merge_rms']), merge_dist=float(c['merge_dist']),
        merge_iters=int(c['merge_iters']), absorb_ang=float(c['absorb_ang']),
        absorb_tol=float(c['absorb_tol']), absorb_iters=int(c['absorb_iters']),
        suppress_inner_boundary=bool(c['suppress_inner_boundary']),
        min_boundary_comp=int(c['min_boundary_comp']),
        noise_adaptive=bool(c['noise_adaptive']),
        sigma_ref=float(c['sigma_ref']),
        sigma_clip=tuple(c['sigma_clip']))
    lab = out['labels']; meta = out['meta']
    Dc = out['Dc']; vc = out['vc']; X = out['X']; Nc = out['Nc']
    # key-structure edges extracted from the final retained regions
    oscale = float(meta.get('adaptive_scale', 1.0)) if bool(c['noise_adaptive']) else 1.0
    edges = CE.extract_region_edges(lab, out['info'], Dc, vc,
                                    occl_jump=float(c['occl_jump']) * oscale,
                                    crease_deg=float(c['crease_deg']),
                                    min_comp=int(c['min_boundary_comp']))
    bmask = edges['edge_mask']; btype = edges['edge_type']
    rinfo = out['info']; suppressed = out['suppressed']
    H, W = Dc.shape
    ys0, xs0 = meta['ys0'], meta['xs0']
    border = 2
    # candidate pixels: boundary nodes + grid-cell samples
    sk_c = skeletonize(bmask & vc)
    cn = crossing_number(sk_c) if sk_c.any() else np.zeros((H, W), np.int32)
    node_cands = []
    ys_n, xs_n = np.nonzero(sk_c & vc & (cn != 2))
    for y, x in zip(ys_n, xs_n):
        if border <= y < H - border and border <= x < W - border:
            node_cands.append((int(y), int(x), 'endpoint' if cn[y, x] == 1 else ('T' if cn[y, x] >= 3 else 'corner')))
    mid_cands = []
    ys_b, xs_b = np.nonzero(bmask & vc)
    cell = max(2, int(c['boundary_cell_px']))
    cells = {}
    for y, x in zip(ys_b, xs_b):
        if border <= y < H - border and border <= x < W - border:
            cells.setdefault((int(y) // cell, int(x) // cell), []).append((int(y), int(x)))
    for key in sorted(cells):
        arr = np.asarray(cells[key], float); cxy = arr.mean(0)
        j = int(np.argmin(np.linalg.norm(arr - cxy, axis=1)))
        mid_cands.append((int(arr[j, 0]), int(arr[j, 1]), 'mid'))
    # interleave structural nodes and boundary samples so edge pixels are not
    # crowded out by the many T-junction nodes on thick region boundaries.
    cands = []
    max_nodes = int(c.get('max_node_points', 70))
    ni = mi = 0
    while ni < min(len(node_cands), max_nodes) or mi < len(mid_cands):
        if ni < min(len(node_cands), max_nodes):
            cands.append(node_cands[ni]); ni += 1
        if mi < len(mid_cands):
            cands.append(mid_cands[mi]); mi += 1

    records = []; used = []; min_sep = max(2, cell // 3)
    for y, x, kind in cands:
        if len(records) >= int(c['target_max_points']):
            break
        if any(abs(y - q[0]) + abs(x - q[1]) < min_sep for q in used):
            continue
        if not vc[y, x] or not np.isfinite(X[y, x]).all():
            continue
        p = X[y, x].astype(float)
        # local boundary tangent from nearby boundary 3D points
        y0, y1 = max(0, y - 6), min(H, y + 7); x0, x1 = max(0, x - 6), min(W, x + 7)
        sy, sx = np.nonzero(bmask[y0:y1, x0:x1] & vc[y0:y1, x0:x1])
        P3 = X[sy + y0, sx + x0]
        tang = CU.tangent_from_points(P3) if len(P3) >= 2 else None
        if tang is None:
            # fallback 2D boundary local direction
            pts2 = np.stack([sx + x0, sy + y0], 1).astype(float)
            if len(pts2) >= 2:
                _, _, vt = np.linalg.svd(pts2 - pts2.mean(0), full_matrices=False)
                t2 = vt[0]; t3 = np.array([t2[0], t2[1], 0.0])
                tang = t3 / max(np.linalg.norm(t3), 1e-9)
            else:
                continue
        typ = str(btype[y, x]) if btype[y, x] is not None else 'P'
        # neighboring region normals -> side normals / dihedral
        ns = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                qy, qx = y + dy, x + dx
                if 0 <= qy < H and 0 <= qx < W:
                    l = int(lab[qy, qx])
                    if l in rinfo:
                        nrm = rinfo[l]['normal'].astype(float)
                        nrm = nrm / max(np.linalg.norm(nrm), 1e-9)
                        if all(abs(float(nrm @ q)) < 0.95 for q in ns):
                            ns.append(nrm)
                        if len(ns) >= 2:
                            break
            if len(ns) >= 2:
                break
        ns_arr = np.stack(ns) if ns else np.zeros((0, 3))
        dih = CU.dihedral(ns_arr) if len(ns_arr) >= 2 else 0.0
        gx, gy = int(xs0[x]), int(ys0[y])
        # neighborhood structure from skeleton crossing number
        cvn = int(cn[y, x]) if cn is not None else 2
        if kind == 'endpoint' or cvn == 1:
            struct = 'endpoint'
        elif kind == 'T' or cvn >= 3:
            struct = 'T'
        elif kind == 'corner':
            struct = 'corner'
        else:
            struct = 'mid'
        # plane membership: labels of adjacent coarse pixels
        pls = []
        for dy in (-2, -1, 0, 1, 2):
            for dx in (-2, -1, 0, 1, 2):
                qy, qx = y + dy, x + dx
                if 0 <= qy < H and 0 <= qx < W:
                    l = int(lab[qy, qx])
                    if l in rinfo and l not in pls:
                        pls.append(l)
        records.append(dict(
            uv=[float(gx), float(gy)], x=p, u=tang, type=typ, kind=kind,
            struct=struct, plane_id='+'.join(str(z) for z in sorted(pls)[:2]),
            dihedral=float(dih), depth_jump=0.0,
            side_normals=ns_arr, side_mask=np.ones(len(ns_arr), bool),
            edge_id=f"region:{typ}:{int(y)}:{int(x)}",
            source_kind='cloud_region_boundary',
        ))
        used.append((y, x))
    cloud = CU.package_cloud(records, max_side=3)
    # full-resolution skeleton maps for validation edge alignment / visualization
    sk_full = np.zeros(D.shape, bool); skB_full = np.zeros(D.shape, bool); skC_full = np.zeros(D.shape, bool)
    for y, x in zip(ys0, range(len(ys0))):
        pass
    bmask_full = np.zeros(D.shape, bool); bB_full = np.zeros(D.shape, bool); bC_full = np.zeros(D.shape, bool)
    for yi in range(H):
        gy = int(ys0[yi])
        if gy >= D.shape[0]: continue
        for xi in range(W):
            if not (bmask[yi, xi] and vc[yi, xi]): continue
            gx = int(xs0[xi])
            if gx >= D.shape[1]: continue
            bmask_full[gy, gx] = True
            typ = btype[yi, xi]
            if typ == 'B': bB_full[gy, gx] = True
            elif typ == 'C': bC_full[gy, gx] = True
    info = dict(
        target_time_s=time.time() - t0, target_mode=target_mode,
        n_points=len(records),
        n_regions=int(meta['n_regions']), n_suppressed=int(meta['n_suppressed']),
        n_boundary_px=int(edges['info']['n_edge_px']),
        n_edge_seg_B=int(edges['info']['n_seg_B']),
        n_edge_seg_C=int(edges['info']['n_seg_C']),
        n_edge_seg_P=int(edges['info']['n_seg_P']),
        n_type_B=int(sum(1 for r in records if r['type'] == 'B')),
        n_type_C=int(sum(1 for r in records if r['type'] == 'C')),
        n_type_P=int(sum(1 for r in records if r['type'] == 'P')),
        n_struct_T=int(sum(1 for r in records if r.get('struct') == 'T')),
        n_struct_endpoint=int(sum(1 for r in records if r.get('struct') == 'endpoint')),
        n_struct_corner=int(sum(1 for r in records if r.get('struct') == 'corner')),
        n_struct_mid=int(sum(1 for r in records if r.get('struct') == 'mid')),
        target_impl='region_growth_containment',
        noise_adaptive=bool(c['noise_adaptive']),
        adaptive_scale=float(oscale),
        sigma_med=meta.get('sigma_med'),
    )
    maps = dict(D=D, valid=valid_full, N=Nc, sk=bmask_full,
                skB=bB_full, skC=bC_full,
                labels=lab, btype=btype, region_info=rinfo, suppressed=suppressed,
                Ds=Dc, vs=vc, ys0=ys0, xs0=xs0, K=K)
    return cloud, info, maps
