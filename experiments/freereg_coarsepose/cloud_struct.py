"""Point-cloud-side structural edge/corner/plane-intersection extraction.

Input option A: target dense depth map (preferred; holes -> +inf ignored).
Input option B: target native sparse/raw depth map (zeros/holes ignored).
Pipeline_flow-style native geometry: 25px moment normals, inverse-depth
discontinuity, point-cloud normal discontinuity, 3D RANSAC planes + supported
plane-intersection segments, skeleton endpoints/junctions/material corners.
NO GT pose, NO manual ROI/annotations, NO projection with GT.
"""
from __future__ import annotations
import time, math
from pathlib import Path
import numpy as np
import cv2
from scipy import ndimage as ndi
from skimage.feature import canny
from skimage.morphology import skeletonize
from experiments.freereg_biedge.edge_depth_v2 import moment_normals_valid, crossing_number
from experiments.freereg_coarsepose import cloud_utils as CU

CFG = dict(
    smooth_sigma=1.5, normal_win=25, normal_sigma=1.5,
    canny_sigma=1.0, canny_low=0.050, canny_high=0.100,
    normal_step=3, normal_ang_thr=35.0,
    min_comp_px=35, border_margin=4.0,
    target_max_points=180, plane_max_points=40,
    skeleton_cell_px=28,
    depth_jump_thr=0.10, crease_deg_thr=20.0,
    plane_stride=5, plane_max_planes=4, plane_thr=0.025, plane_min_inl=180,
    plane_iters=140, plane_min_support=25, plane_seg_max=28, seed=0,
    dedupe_px=2.5,
)


def _norm_smooth(D, valid, sigma):
    Dv = np.where(valid, D, 0.0).astype(np.float32)
    num = cv2.GaussianBlur(Dv * valid.astype(np.float32), (0, 0), sigma)
    den = cv2.GaussianBlur(valid.astype(np.float32), (0, 0), sigma)
    return np.where(valid & (den > 1e-3), num / np.maximum(den, 1e-6), 0.0).astype(np.float32)


def _clean_mask(m, min_area, close=2):
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE,
                         np.ones((close, close), np.uint8)).astype(bool)
    lab, n = ndi.label(m, structure=np.ones((3, 3)))
    if n:
        sizes = ndi.sum(m, lab, range(1, n + 1))
        m = m & np.isin(lab, np.nonzero(sizes >= min_area)[0] + 1)
    return m


def _local_tangent_2d(sk, u, v, rad=7):
    H, W = sk.shape
    ui, vi = int(round(u)), int(round(v))
    y0, y1 = max(0, vi - rad), min(H, vi + rad + 1)
    x0, x1 = max(0, ui - rad), min(W, ui + rad + 1)
    ys, xs = np.nonzero(sk[y0:y1, x0:x1])
    if len(xs) < 2:
        return None
    pts = np.stack([xs + x0, ys + y0], 1).astype(float)
    _, _, vt = np.linalg.svd(pts - pts.mean(0), full_matrices=False)
    t = vt[0]
    n = float(np.linalg.norm(t))
    return t / n if n > 1e-9 else None


def _ransac_planes(Q, rng, max_planes, thr, min_inl, iters):
    remain = Q.copy()
    planes = []
    for _ in range(int(max_planes)):
        if len(remain) < int(min_inl):
            break
        best = (-1, None, None)
        R = remain
        nR = len(R)
        for _it in range(int(iters)):
            S = R[rng.randint(0, nR, 3)]
            n = np.cross(S[1] - S[0], S[2] - S[0])
            L = float(np.linalg.norm(n))
            if L < 1e-9:
                continue
            n = n / L
            d = float(n @ S[0])
            k = int((np.abs(R @ n - d) < thr).sum())
            if k > best[0]:
                best = (k, n, d)
        if best[0] < int(min_inl):
            break
        k, n, d = best
        I = R[np.abs(R @ n - d) < thr]
        c = I.mean(0)
        _, _, vt = np.linalg.svd(I - c, full_matrices=False)
        n = vt[2] / np.linalg.norm(vt[2])
        d = float(n @ c)
        inl = np.abs(R @ n - d) < thr
        planes.append(dict(n=n, d=d, npx=int(k)))
        remain = R[~inl]
    return planes


def _line_from_planes(n1, d1, n2, d2):
    dirv = np.cross(n1, n2)
    L = float(np.linalg.norm(dirv))
    if L < 1e-9:
        return None, None
    dirv = dirv / L
    # solve [n1;n2;dirv] p = [d1;d2;0]
    A = np.stack([n1, n2, dirv], 0)
    try:
        p0 = np.linalg.solve(A, np.array([d1, d2, 0.0]))
    except Exception:
        return None, None
    return p0, dirv


def _project_point(p, K):
    z = float(p[2])
    if z <= 0.1:
        return None
    u = K[0, 0] * p[0] / z + K[0, 2]
    v = K[1, 1] * p[1] / z + K[1, 2]
    return np.array([u, v], float)


def build_target_cloud(assets, target_depth, cfg=None, target_mode='dense'):
    """target_depth: 2D array; valid finite & >0.1 (holes inf/0 ignored)."""
    c = dict(CFG, **(cfg or {}))
    t0 = time.time()
    K = np.asarray(assets['Kt'], float)
    D = np.asarray(target_depth, np.float32)
    valid = np.isfinite(D) & (D > 0.1)
    D = np.where(valid, D, 0.0).astype(np.float32)
    H, W = D.shape
    Dsm = _norm_smooth(D, valid, float(c['smooth_sigma']))
    N, plan, supp, X = moment_normals_valid(Dsm, valid, K, win=int(c['normal_win']))
    dot = np.sum(N * X, axis=2)
    N[(dot > 0) & valid] *= -1.0
    Ns = np.zeros_like(N)
    for k in range(3):
        Ns[..., k] = cv2.GaussianBlur(N[..., k] * valid.astype(np.float32),
                                      (0, 0), float(c['normal_sigma']))
    Ns /= np.maximum(np.linalg.norm(Ns, axis=2, keepdims=True), 1e-9)
    Ns[~valid] = 0.0

    # B: inverse-depth discontinuity (holes excluded via normalized convolution;
    # both sides must be valid after morphological ops)
    inv = np.where(valid, 1.0 / np.maximum(Dsm, 0.2), 0.0).astype(np.float32)
    vf = valid.astype(np.float32)
    inv_s = cv2.GaussianBlur(inv * vf, (0, 0), 0.8) / np.maximum(
        cv2.GaussianBlur(vf, (0, 0), 0.8), 1e-3)
    valid_er = cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    edge_b = canny(inv_s, sigma=float(c['canny_sigma']),
                   low_threshold=float(c['canny_low']),
                   high_threshold=float(c['canny_high'])) & valid_er
    edge_b = _clean_mask(edge_b, int(c['min_comp_px'])) & valid_er
    edge_b = skeletonize(edge_b)

    # normal discontinuity channel (pipeline_flow cloud-channels style)
    step = int(c['normal_step'])
    ang_max = np.zeros((H, W), np.float32)
    for dy, dx in ((0, step), (step, 0), (step, step), (step, -step)):
        y0, y1 = max(0, -dy), min(H, H - dy)
        x0, x1 = max(0, -dx), min(W, W - dx)
        a = Ns[y0:y1, x0:x1]; b = Ns[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
        vv = valid[y0:y1, x0:x1] & valid[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
        ang = np.degrees(np.arccos(np.clip(np.abs(np.sum(a * b, -1)), 0, 1)))
        sub = np.zeros((H, W), np.float32)
        sub[y0:y1, x0:x1] = np.where(vv, ang, 0.0)
        ang_max = np.maximum(ang_max, sub)
    nmask = (ang_max > float(c['normal_ang_thr'])) & valid_er
    nmask = _clean_mask(nmask, int(c['min_comp_px'])) & valid_er
    # exclude near B edges so C channel is normal creases not occlusion halos
    bdil = cv2.dilate(edge_b.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    sk_c = skeletonize(nmask & ~bdil & valid_er)
    sk_c = _clean_components(sk_c, 18) & valid_er
    sk_b = skeletonize(edge_b)
    sk = sk_b | sk_c
    sk = _clean_components(sk, 18)
    skB = sk & cv2.dilate(sk_b.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    skC = sk & ~skB

    records = []
    used = []
    # nodes (endpoints/junctions) priority
    cn = crossing_number(sk)
    ys_n, xs_n = np.nonzero(sk & valid & (cn != 2))
    node_cands = []
    for y, x in zip(ys_n, xs_n):
        if not (c['border_margin'] <= x < W - c['border_margin'] and
                c['border_margin'] <= y < H - c['border_margin']):
            continue
        node_cands.append((int(x), int(y), int(cn[y, x])))
    # also grid-cell spatial coverage
    ys_s, xs_s = np.nonzero(sk & valid)
    cell = max(8, int(c['skeleton_cell_px']))
    cell_map = {}
    for y, x in zip(ys_s, xs_s):
        if not (c['border_margin'] <= x < W - c['border_margin'] and
                c['border_margin'] <= y < H - c['border_margin']):
            continue
        key = (int(y) // cell, int(x) // cell)
        cell_map.setdefault(key, []).append((int(x), int(y)))
    grid_cands = []
    for key in sorted(cell_map):
        arr = np.asarray(cell_map[key], float)
        # choose pixel closest to cell's skeleton centroid
        cxy = arr.mean(0)
        j = int(np.argmin(np.linalg.norm(arr - cxy, axis=1)))
        grid_cands.append((int(arr[j, 0]), int(arr[j, 1])))
    cand_all = []
    for x, y, cnv in node_cands:
        cand_all.append((x, y, 'endpoint' if cnv == 1 else ('T' if cnv >= 3 else 'corner')))
    for x, y in grid_cands:
        cand_all.append((x, y, 'mid'))

    def _add_skeleton_point(u, v, kind):
        if len(records) >= int(c['target_max_points']):
            return False
        if any(np.hypot(u - q[0], v - q[1]) < float(c['dedupe_px']) for q in used):
            return False
        p, ui, vi = CU.strict_ray_point(D, valid, K, u, v)
        if p is None:
            return False
        P3 = CU.lift_mask_points(sk, D, valid, K, (u, v), rad=7)
        tang = CU.tangent_from_points(P3)
        if tang is None:
            return False
        t2d = _local_tangent_2d(sk, u, v, rad=7)
        if t2d is None:
            t2d = np.array([1.0, 0.0])
        ns, nm = CU.sample_normals_side(Ns, valid, u, v, tangent_uv=t2d, max_k=3)
        dih = CU.dihedral(ns) if len(ns) else 0.0
        jump = CU.depth_jump_sides(D, valid, u, v, tangent_uv=t2d, offs=(3.0, 6.0))
        if bool(skB[vi, ui]) or jump > float(c['depth_jump_thr']):
            typ = 'B'
        elif bool(skC[vi, ui]) or dih >= float(c['crease_deg_thr']):
            typ = 'C'
        else:
            typ = 'P'
        cvn = int(cn[vi, ui])
        if kind == 'endpoint' or cvn == 1:
            struct = 'endpoint'
        elif kind == 'T' or cvn >= 3:
            struct = 'T'
        elif kind == 'corner':
            struct = 'corner'
        else:
            struct = 'mid'
        records.append(dict(
            uv=[float(u), float(v)], x=p, u=tang, type=typ, kind=kind,
            struct=struct, plane_id='',
            dihedral=float(dih), depth_jump=float(jump),
            side_normals=ns, side_mask=nm,
            edge_id=f"cloud:{typ}:{len(records)}",
            source_kind='cloud_normal_discontinuity',
        ))
        used.append((float(u), float(v)))
        return True

    for x, y, kind in cand_all:
        _add_skeleton_point(float(x), float(y), kind)

    # 3D RANSAC planes + supported intersection segments
    n_plane_pts = 0
    stride = max(1, int(c['plane_stride']))
    ys_p, xs_p = np.nonzero(valid[::stride, ::stride])
    if len(ys_p) > 600:
        ys_p = ys_p * stride; xs_p = xs_p * stride
        z = D[ys_p, xs_p]
        Q = np.stack([(xs_p - K[0, 2]) / K[0, 0] * z,
                      (ys_p - K[1, 2]) / K[1, 1] * z, z], 1).astype(np.float64)
        rng = np.random.RandomState(int(c['seed']))
        planes = _ransac_planes(Q, rng, int(c['plane_max_planes']),
                                float(c['plane_thr']), int(c['plane_min_inl']),
                                int(c['plane_iters']))
        # assign plane membership / nearest plane id to skeleton edge points
        for r in records:
            if r.get('source_kind') != 'cloud_normal_discontinuity':
                continue
            p3 = np.asarray(r['x'], float)
            best = None; best_d = 0.07
            for pi, pl in enumerate(planes):
                dd = abs(float(p3 @ pl['n'] - pl['d']))
                if dd < best_d:
                    best_d = dd; best = pi
            r['plane_id'] = str(best) if best is not None else ''
        # full-ish cloud for support (stride 2)
        ys_f, xs_f = np.nonzero(valid[::2, ::2])
        ys_f = ys_f * 2; xs_f = xs_f * 2
        zf = D[ys_f, xs_f]
        Qf = np.stack([(xs_f - K[0, 2]) / K[0, 0] * zf,
                       (ys_f - K[1, 2]) / K[1, 1] * zf, zf], 1)
        for i in range(len(planes)):
            for j in range(i + 1, len(planes)):
                n1, d1 = planes[i]['n'], planes[i]['d']
                n2, d2 = planes[j]['n'], planes[j]['d']
                ang = float(np.degrees(np.arccos(np.clip(abs(n1 @ n2), 0, 1))))
                if abs(n1 @ n2) > np.cos(np.radians(25)):
                    continue
                p0, dirv = _line_from_planes(n1, d1, n2, d2)
                if p0 is None:
                    continue
                t = (Qf - p0) @ dirv
                perp = np.linalg.norm((Qf - p0) - np.outer(t, dirv), axis=1)
                near = perp < 0.06
                if near.sum() < int(c['plane_min_support']):
                    continue
                inl1 = near & (np.abs(Qf @ n1 - d1) < 0.045)
                inl2 = near & (np.abs(Qf @ n2 - d2) < 0.045)
                if inl1.sum() < int(c['plane_min_support']) or inl2.sum() < int(c['plane_min_support']):
                    continue
                supp = near & (np.abs(Qf @ n1 - d1) < 0.04) & (np.abs(Qf @ n2 - d2) < 0.04)
                if supp.sum() < 15:
                    continue
                ts = np.sort(t[supp])
                brk = np.nonzero(np.diff(ts) > 0.10)[0]
                runs = np.split(ts, brk + 1)
                for run in runs:
                    if len(run) < 15 or run[-1] - run[0] < 0.10:
                        continue
                    n_take = int(min(int(c['plane_seg_max']), max(2, len(run) // 10)))
                    tvals = np.linspace(run[0], run[-1], n_take)
                    for tv in tvals:
                        if len(records) >= int(c['target_max_points']) + int(c['plane_max_points']):
                            break
                        if n_plane_pts >= int(c['plane_max_points']):
                            break
                        Xp = p0 + float(tv) * dirv
                        uv = _project_point(Xp, K)
                        if uv is None:
                            continue
                        if not (c['border_margin'] <= uv[0] < W - c['border_margin'] and
                                c['border_margin'] <= uv[1] < H - c['border_margin']):
                            continue
                        if any(np.hypot(uv[0] - q[0], uv[1] - q[1]) < 2.0 for q in used):
                            continue
                        ns = np.stack([n1 / np.linalg.norm(n1), n2 / np.linalg.norm(n2)], 0)
                        records.append(dict(
                            uv=[float(uv[0]), float(uv[1])], x=Xp.astype(float),
                            u=dirv.astype(float), type='C', kind='mid',
                            struct='mid', plane_id=f'{i}-{j}',
                            dihedral=max(ang, 20.0), depth_jump=0.0,
                            side_normals=ns, side_mask=np.ones(2, bool),
                            edge_id=f"cloud_plane:{i}-{j}:{n_plane_pts}",
                            source_kind='cloud_plane_intersection',
                        ))
                        used.append((float(uv[0]), float(uv[1]))); n_plane_pts += 1
                if n_plane_pts >= int(c['plane_max_points']):
                    break
            if n_plane_pts >= int(c['plane_max_points']):
                break

    cloud = CU.package_cloud(records, max_side=3)
    info = dict(
        target_time_s=time.time() - t0, target_mode=target_mode,
        n_points=len(records),
        n_skel=int(sk.sum()), n_edges_B=int(edge_b.sum()), n_edges_C=int(sk_c.sum()),
        n_plane_pts=n_plane_pts,
        n_type_B=int(sum(1 for r in records if r['type'] == 'B')),
        n_type_C=int(sum(1 for r in records if r['type'] == 'C')),
        n_type_P=int(sum(1 for r in records if r['type'] == 'P')),
        n_plane_intersection=int(sum(1 for r in records if r['source_kind'] == 'cloud_plane_intersection')),
        n_struct_T=int(sum(1 for r in records if r.get('struct') == 'T')),
        n_struct_endpoint=int(sum(1 for r in records if r.get('struct') == 'endpoint')),
        n_struct_corner=int(sum(1 for r in records if r.get('struct') == 'corner')),
        n_struct_mid=int(sum(1 for r in records if r.get('struct') == 'mid')),
    )
    maps = dict(D=D, Dsm=Dsm, valid=valid, N=Ns, sk=sk, skB=skB, skC=skC,
                edge_b=edge_b, K=K)
    return cloud, info, maps


def _clean_components(mask, min_size):
    lab, n = ndi.label(mask, structure=np.ones((3, 3)))
    if n:
        sizes = ndi.sum(mask, lab, range(1, n + 1))
        return mask & np.isin(lab, np.nonzero(sizes >= min_size)[0] + 1)
    return mask
