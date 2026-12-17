"""Dense-depth + normal-map key-structure change-point extraction (EdgePX v2).

User-directed changes:
- use dense depth maps directly (source/target <frame>.dense.depth.png);
  invalid holes are represented as +inf and ignored (no reconstruction);
- compute dense depth normal maps (moment normals) for both sides and use
  them for crease detection, side-normal attributes, dihedral / type and
  structural-change descriptors;
- sample key structure points ONLY at structural changes (edge endpoints,
  junctions, corners, B/C type changes, SAM3 contour corners/junctions), not
  uniformly along smooth straight edges.
No GT, no training, no FreeReg branch/features/cache.
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.feature import canny
from skimage.morphology import skeletonize

from experiments.freereg_biedge.edge_depth_v2 import (
    moment_normals_valid, normal_crease_map, depth_jump_map, crossing_number)
from experiments.freereg_arch import state_clean as SC

DENSE_CFG = dict(
    smooth_sigma=1.5,
    normal_win=25,
    normal_sigma=1.5,
    canny_sigma=1.0,
    canny_low=0.050,
    canny_high=0.100,
    crease_ang_thr=35.0,
    crease_plan_max=0.012,
    sharp_normal_win=9,
    sharp_crease_ang_thr=35.0,
    sharp_crease_plan_max=0.002,
    sharp_crease_step=6,
    crease_min_area=60,
    min_comp_px=35,
    min_chain_px=18,
    rdp_eps_px=6.0,
    corner_deg=35.0,
    dedupe_px=6.0,
    sam3_poly_eps_px=10.0,
    sam3_min_turn_deg=45.0,
    source_sam3_max=90,
    source_dense_max=90,
    target_max=120,
    border_margin=6.0,
    seed=0,
)


def load_dense_depth(path) -> Tuple[np.ndarray, np.ndarray]:
    """Load dense depth PNG (mm) -> metric float32 with holes=+inf.

    Returns (D_inf, valid). Invalid/zero pixels are +inf as requested.
    """
    arr = np.array(Image.open(path)).astype(np.float32) / 1000.0
    valid = np.isfinite(arr) & (arr > 0.1)
    D = np.where(valid, arr, np.inf).astype(np.float32)
    return D, valid


def _norm_conv(D, valid, sigma):
    Dv = np.where(valid, D, 0.0).astype(np.float32)
    num = cv2.GaussianBlur(Dv * valid.astype(np.float32), (0, 0), sigma)
    den = cv2.GaussianBlur(valid.astype(np.float32), (0, 0), sigma)
    return np.where(valid & (den > 1e-3), num / np.maximum(den, 1e-6),
                    0.0).astype(np.float32)


def _clean_mask(m, min_area, close):
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE,
                         np.ones((close, close), np.uint8)).astype(bool)
    lab, n = ndi.label(m, structure=np.ones((3, 3)))
    if n:
        sizes = ndi.sum(m, lab, range(1, n + 1))
        m = m & np.isin(lab, np.nonzero(sizes >= min_area)[0] + 1)
    return m


def dense_structure_maps(D_inf: np.ndarray, K: np.ndarray,
                         cfg: Optional[Dict] = None) -> Dict:
    """Dense depth + normal map -> structural edge mask B/C (thin).

    Geometry coordinates use UN-SMOOTHED valid dense depth (holes stay +inf);
    smoothed depth is used ONLY for normal estimation / descriptor stability.
    """
    c = dict(DENSE_CFG, **(cfg or {}))
    valid = np.isfinite(D_inf) & (D_inf > 0.1)
    H, W = D_inf.shape
    D_geom = np.where(valid, np.where(np.isfinite(D_inf), D_inf, 0.0), 0.0).astype(np.float32)
    Dsm = _norm_conv(D_inf, valid, float(c['smooth_sigma']))
    N, plan, supp, X = moment_normals_valid(Dsm, valid, K,
                                           win=int(c['normal_win']))
    dot = np.sum(N * X, axis=2)
    N[(dot > 0) & valid] *= -1.0
    Ns = np.zeros_like(N)
    for k in range(3):
        Ns[..., k] = cv2.GaussianBlur(N[..., k] * valid.astype(np.float32),
                                      (0, 0), float(c['normal_sigma']))
    Ns /= np.maximum(np.linalg.norm(Ns, axis=2, keepdims=True), 1e-9)
    Ns[~valid] = 0.0

    # B: inverse-depth Canny (sharp depth discontinuities; holes excluded)
    inv = np.where(valid, 1.0 / np.maximum(Dsm, 0.2), 0.0).astype(np.float32)
    inv_s = cv2.GaussianBlur(inv, (0, 0), 0.8)
    edge_b = canny(inv_s, sigma=float(c['canny_sigma']),
                   low_threshold=float(c['canny_low']),
                   high_threshold=float(c['canny_high'])) & valid
    # remove tiny B edge components
    edge_b = _clean_mask(edge_b, int(c['min_comp_px']), close=2)

    # C: strong normal creases on flat valid regions; exclude near B edges
    cm, _ = normal_crease_map(Dsm, valid, Ns, plan, step=4,
                              ang_thr=float(c['crease_ang_thr']), max_dz=0.06,
                              planarity_max=float(c['crease_plan_max']),
                              support_win=7, min_support=12)
    # sharp-fold detector with smaller normal window / stricter planarity
    # (win25+step4 misses ideal 90-degree folds; see test_edgepx_v2)
    Ns2 = None
    if int(c.get('sharp_normal_win', 0)) > 0:
        N2, plan2, _, X2 = moment_normals_valid(Dsm, valid, K,
                                                win=int(c['sharp_normal_win']))
        d2 = np.sum(N2 * X2, axis=2)
        N2[(d2 > 0) & valid] *= -1.0
        Ns2 = np.zeros_like(N2)
        for k in range(3):
            Ns2[..., k] = cv2.GaussianBlur(N2[..., k] * valid.astype(np.float32),
                                           (0, 0), float(c['normal_sigma']))
        Ns2 /= np.maximum(np.linalg.norm(Ns2, axis=2, keepdims=True), 1e-9)
        Ns2[~valid] = 0.0
        cm2, _ = normal_crease_map(Dsm, valid, Ns2, plan2,
                                   step=int(c['sharp_crease_step']),
                                   ang_thr=float(c['sharp_crease_ang_thr']),
                                   max_dz=0.06,
                                   planarity_max=float(c['sharp_crease_plan_max']),
                                   support_win=7, min_support=12)
        cm = cm | cm2
    cm = _clean_mask(cm, int(c['crease_min_area']), close=2)
    b_dil = cv2.dilate(edge_b.astype(np.uint8),
                       np.ones((5, 5), np.uint8)).astype(bool)
    cm = cm & ~b_dil
    sk_c = skeletonize(cm)
    sk_c = _clean_components(sk_c, int(c['min_chain_px']))

    sk = edge_b | sk_c
    sk = _prune_spurs(sk, max_len=10, rounds=6)
    sk = _clean_components(sk, int(c['min_chain_px']))
    b_near = cv2.dilate(edge_b.astype(np.uint8),
                        np.ones((3, 3), np.uint8)).astype(bool)
    return dict(D=Dsm, D_geom=D_geom, D_inf=D_inf, valid=valid, X=X, N=Ns,
                plan=plan, B=edge_b, C=sk_c, skel=sk, skB=sk & b_near,
                skC=sk & ~b_near)


def _clean_components(mask, min_size):
    lab, n = ndi.label(mask, structure=np.ones((3, 3)))
    if n:
        sizes = ndi.sum(mask, lab, range(1, n + 1))
        return mask & np.isin(lab, np.nonzero(sizes >= min_size)[0] + 1)
    return mask


def _prune_spurs(sk, max_len=10, rounds=6):
    sk = sk.copy(); H, W = sk.shape
    for _ in range(rounds):
        cn = crossing_number(sk)
        ends = list(zip(*np.nonzero(sk & (cn == 1))))
        if not ends:
            break
        removed = False
        for (y, x) in ends:
            path = [(y, x)]; prev = None; cur = (y, x)
            while len(path) <= max_len:
                nbrs = [(cur[0] + dy, cur[1] + dx)
                        for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                        if (dy != 0 or dx != 0) and
                        0 <= cur[0] + dy < H and 0 <= cur[1] + dx < W and
                        sk[cur[0] + dy, cur[1] + dx] and
                        (cur[0] + dy, cur[1] + dx) != prev]
                if len(nbrs) != 1:
                    break
                nxt = nbrs[0]
                if cn[nxt[0], nxt[1]] >= 3:
                    if len(path) < max_len:
                        for (py, px) in path:
                            sk[py, px] = False
                        removed = True
                    break
                if cn[nxt[0], nxt[1]] == 1:
                    break
                prev = cur; cur = nxt; path.append(cur)
        if not removed:
            break
    return sk


def _trace_chains(sk, skB):
    cn = crossing_number(sk)
    node_mask = sk & ((cn == 1) | (cn >= 3))
    branch = sk & ~node_mask
    lab, n = ndi.label(branch, structure=np.ones((3, 3)))
    node_dil = ndi.binary_dilation(node_mask, np.ones((3, 3)))
    chains = []
    for ci in range(1, n + 1):
        ys, xs = np.nonzero(lab == ci)
        if len(ys) < 5:
            continue
        pix = set(zip(ys.tolist(), xs.tolist()))
        adj = {p: [] for p in pix}
        for (y, x) in pix:
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    q = (y + dy, x + dx)
                    if q in pix:
                        adj[(y, x)].append(q)
        ends = [p for p in pix if len(adj[p]) <= 1 or node_dil[p[0], p[1]]]
        closed = False
        if not ends:
            # closed loop (no endpoints/junctions): traverse cycle from any pixel
            start = min(pix)
            closed = True
        else:
            start = max(ends, key=lambda p: (node_dil[p[0], p[1]],
                                             -len(adj[p])))
        chain = []; cur = start; visited = set()
        while True:
            chain.append(cur); visited.add(cur)
            nxts = [q for q in adj[cur] if q not in visited]
            if closed and len(chain) > 2 and start in adj[cur]:
                # close the cycle explicitly for corner detection
                if len(nxts) == 0:
                    chain.append(start)
                    break
            if not nxts:
                break
            cur = nxts[0]
            if len(chain) > 6000:
                break
        if len(chain) < 5:
            continue
        pts = np.stack([[p[1] for p in chain], [p[0] for p in chain]],
                       1).astype(np.float32)
        if len(pts) >= 5:
            ker = np.ones(5) / 5.0
            px = np.convolve(pts[:, 0], ker, mode='same')
            py = np.convolve(pts[:, 1], ker, mode='same')
            ps = np.stack([px, py], 1).astype(np.float32)
            ps[:2] = pts[:2]; ps[-2:] = pts[-2:]
        else:
            ps = pts
        yy = np.clip(pts[:, 1].astype(int), 0, sk.shape[0] - 1)
        xx = np.clip(pts[:, 0].astype(int), 0, sk.shape[1] - 1)
        chains.append(dict(pts=ps, orig=pts, type='B' if skB[yy, xx].mean() >= 0.5 else 'C',
                           n=len(pts), closed=bool(closed)))
    return node_mask, cn, chains


def _cyclic_corners(pts, k=4, corner_deg=35.0):
    """Turn angles at all points of a closed polyline (directed, no abs)."""
    n = len(pts) - 1  # last == first for closed loop
    if n < 2 * k + 1:
        return []
    out = []
    for i in range(n):
        a = pts[(i - k) % n]; b = pts[i % n]; c = pts[(i + k) % n]
        v1 = b - a; v2 = c - b
        nm = float(np.linalg.norm(v1) * np.linalg.norm(v2))
        if nm < 1e-6:
            continue
        turn = float(np.degrees(np.arccos(np.clip(float(v1 @ v2) / nm, -1, 1))))
        if turn >= float(corner_deg):
            out.append((i % n, turn))
    # keep local maxima within 2k window
    keep = []
    for i, t in out:
        # non-max suppress near duplicates along loop
        if any(abs(min(abs(i - j), n - abs(i - j))) <= k and t < tj
               for j, tj in out):
            continue
        keep.append((i, t))
    return keep


def _type_changes(pts, tp_b, min_run=2):
    """All sustained B/C type-transition indices along a chain."""
    n = len(tp_b)
    if n < 2 * min_run:
        return []
    out = []
    # smooth binary with run-length check: find indices where label changes
    # and both adjacent runs have >= min_run pixels
    idx = np.nonzero(tp_b[1:] != tp_b[:-1])[0] + 1
    for i in idx:
        if i < min_run or n - i < min_run:
            continue
        if np.all(tp_b[i - min_run:i] == tp_b[i - 1]) and \
                np.all(tp_b[i:i + min_run] == tp_b[i]):
            out.append(int(i))
    return out


def _rdp(points: np.ndarray, eps: float):
    if len(points) < 3:
        return [0, len(points) - 1]
    a = points[0]; b = points[-1]; ab = b - a
    L = float(np.linalg.norm(ab))
    if L < 1e-6:
        d = np.linalg.norm(points - a, axis=1)
    else:
        d = np.abs(ab[0] * (points[:, 1] - a[1]) -
                   ab[1] * (points[:, 0] - a[0])) / L
    i = int(np.argmax(d))
    if d[i] > eps:
        left = _rdp(points[:i + 1], eps)
        right = _rdp(points[i:], eps)
        return left[:-1] + [i + k for k in right]
    return [0, len(points) - 1]


def _pixel_ray_point(maps, u, v, K):
    """Strict backprojection using unsmoothed valid dense depth.

    Holes (+inf / invalid) have NO 3D point; no neighborhood depth borrowing,
    so returned pixel and 3D point always agree.
    """
    H, W = maps['valid'].shape
    ui = int(round(float(u))); vi = int(round(float(v)))
    if not (0 <= ui < W and 0 <= vi < H):
        return None, ui, vi
    if not bool(maps['valid'][vi, ui]):
        return None, ui, vi
    z = float(maps['D_geom'][vi, ui])
    if not np.isfinite(z) or z <= 0.1:
        return None, ui, vi
    return np.array([(ui - K[0, 2]) / K[0, 0] * z,
                     (vi - K[1, 2]) / K[1, 1] * z, z]), ui, vi


def _sample_side_normals(maps, u, v, tangent_uv=None, max_k=3):
    """Sample distinct normals on both sides of the edge around (u,v)."""
    H, W = maps['valid'].shape
    ns = []
    if tangent_uv is not None and np.linalg.norm(tangent_uv) > 1e-6:
        t = tangent_uv / np.linalg.norm(tangent_uv)
        perp = np.array([-t[1], t[0]])
        dirs = [perp, -perp]
        offs = (3.0, 6.0)
    else:
        dirs = [np.array([np.cos(a), np.sin(a)])
                for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
        offs = (4.0, 7.0)
    for d in dirs:
        for rr in offs:
            sx = int(round(u + rr * d[0])); sy = int(round(v + rr * d[1]))
            if 0 <= sx < W and 0 <= sy < H and maps['valid'][sy, sx]:
                n = maps['N'][sy, sx]
                if np.linalg.norm(n) > 0.4 and \
                        all(abs(float(n @ q)) < 0.94 for q in ns):
                    ns.append(n)
                    if len(ns) >= max_k:
                        return np.stack(ns), np.ones(len(ns), bool)
    if not ns:
        y0, y1 = max(0, int(v) - 3), min(H, int(v) + 4)
        x0, x1 = max(0, int(u) - 3), min(W, int(u) + 4)
        subv = maps['valid'][y0:y1, x0:x1]
        ys, xs = np.nonzero(subv)
        if len(ys):
            vals = [maps['N'][y0 + yy, x0 + xx] for yy, xx in zip(ys, xs)
                    if np.linalg.norm(maps['N'][y0 + yy, x0 + xx]) > 0.4]
            if vals:
                n = np.median(np.stack(vals), axis=0)
                n = n / max(np.linalg.norm(n), 1e-9)
                ns.append(n)
    if not ns:
        return np.zeros((0, 3)), np.zeros(0, bool)
    return np.stack(ns), np.ones(len(ns), bool)


def _dihedral_from_normals(ns):
    dih = 0.0
    for a in range(len(ns)):
        for b in range(a + 1, len(ns)):
            dih = max(dih, float(np.degrees(np.arccos(np.clip(
                abs(float(ns[a] @ ns[b])), 0, 1)))))
    return dih


def _local_tangent_3d(maps, sk, u, v, K, rad=7):
    H, W = maps['valid'].shape
    ui, vi = int(round(u)), int(round(v))
    y0, y1 = max(0, vi - rad), min(H, vi + rad + 1)
    x0, x1 = max(0, ui - rad), min(W, ui + rad + 1)
    ys, xs = np.nonzero(sk[y0:y1, x0:x1])
    P3 = []
    for yy, xx in zip(ys + y0, xs + x0):
        if maps['valid'][yy, xx]:
            z = maps['D_geom'][yy, xx]
            if np.isfinite(z) and z > 0.1:
                P3.append([(xx - K[0, 2]) / K[0, 0] * z,
                           (yy - K[1, 2]) / K[1, 1] * z, z])
    if len(P3) < 3:
        return None
    P3 = np.stack(P3)
    _, _, vt = np.linalg.svd(P3 - P3.mean(0), full_matrices=False)
    t = vt[0]
    n = float(np.linalg.norm(t))
    return (t / n) if n > 1e-9 else None


def extract_dense_keys(maps: Dict, K: np.ndarray, cfg: Optional[Dict] = None,
                       source_kind='dense_key'):
    """Extract key structure points at structural changes (not uniform edge)."""
    c = dict(DENSE_CFG, **(cfg or {}))
    H, W = maps['valid'].shape
    sk, skB, skC = maps['skel'], maps['skB'], maps['skC']
    node_mask, cn, chains = _trace_chains(sk, skB)
    keypts = []
    # 1) chain interior corners via RDP + turn-angle threshold
    for ch in chains:
        if ch['n'] < int(c['min_chain_px']):
            continue
        pts = ch['pts']
        # split at ALL sustained B/C type changes along chain pixels
        yy = np.clip(ch['orig'][:, 1].astype(int), 0, H - 1)
        xx = np.clip(ch['orig'][:, 0].astype(int), 0, W - 1)
        tp_b = skB[yy, xx]
        for idx_ch in _type_changes(pts, tp_b, min_run=2):
            keypts.append(dict(uv=pts[idx_ch], kind='type_change',
                               type='B' if tp_b[idx_ch] else 'C', turn=0.0))
        if ch.get('closed', False):
            for i, turn in _cyclic_corners(pts, k=4,
                                           corner_deg=float(c['corner_deg'])):
                keypts.append(dict(uv=pts[i], kind='corner', type=ch['type'],
                                   turn=turn))
        else:
            idxs = _rdp(pts, float(c['rdp_eps_px']))
            for k in range(1, len(idxs) - 1):
                i = idxs[k]; p = pts[i]
                v1 = pts[i] - pts[idxs[k - 1]]
                v2 = pts[idxs[k + 1]] - pts[i]
                nm = float(np.linalg.norm(v1) * np.linalg.norm(v2))
                if nm < 1e-6:
                    continue
                # directed turn: do NOT use abs() (150 deg would become 30 deg)
                turn = float(np.degrees(np.arccos(np.clip(
                    float(v1 @ v2) / nm, -1, 1))))
                if turn >= float(c['corner_deg']):
                    keypts.append(dict(uv=p, kind='corner', type=ch['type'],
                                       turn=turn))
    # 2) endpoints and junction nodes
    nlab, nn = ndi.label(ndi.binary_dilation(node_mask, np.ones((3, 3))),
                         structure=np.ones((3, 3)))
    for ni in range(1, nn + 1):
        ysn, xsn = np.nonzero((nlab == ni) & node_mask)
        if len(ysn) == 0:
            continue
        cy, cx = float(np.mean(ysn)), float(np.mean(xsn))
        cnmax = int(cn[ysn, xsn].max())
        kind = 'endpoint' if cnmax <= 1 else ('T' if cnmax >= 3 else 'corner')
        y0, y1 = max(0, int(cy) - 3), min(H, int(cy) + 4)
        x0, x1 = max(0, int(cx) - 3), min(W, int(cx) + 4)
        sb = int(skB[y0:y1, x0:x1].sum()); st = int(sk[y0:y1, x0:x1].sum())
        typ = 'B' if st > 0 and sb >= 0.5 * st else 'C'
        keypts.append(dict(uv=np.array([cx, cy]), kind=kind, type=typ,
                           turn=0.0))
    # dedupe keep priority T > corner/type_change > endpoint
    pr = {'T': 3, 'corner': 2, 'type_change': 2, 'endpoint': 1}
    keypts.sort(key=lambda z: -pr.get(z['kind'], 0))
    ded = []
    for kp in keypts:
        if any(np.linalg.norm(kp['uv'] - q['uv']) < float(c['dedupe_px'])
               for q in ded):
            continue
        ded.append(kp)
    out = []
    for kp in ded:
        if len(out) >= int(c.get('max_dense_keys', 10 ** 9)):
            break
        u, v = kp['uv']
        if not (c['border_margin'] <= u < W - c['border_margin'] and
                c['border_margin'] <= v < H - c['border_margin']):
            continue
        p, ui, vi = _pixel_ray_point(maps, u, v, K)
        if p is None:
            continue
        tang = _local_tangent_3d(maps, sk, u, v, K)
        if tang is None:
            continue
        # tangent in image plane for side-normal perpendicular
        uv2 = np.array([tang[0] / max(tang[2], 1e-6) * K[0, 0],
                        tang[1] / max(tang[2], 1e-6) * K[1, 1]])
        ns, nmask = _sample_side_normals(maps, u, v, uv2,
                                         max_k=c.get('max_side_normals', 3))
        if len(ns) == 0:
            continue
        dih = _dihedral_from_normals(ns)
        out.append(dict(
            uv=np.array([float(u), float(v)]), x=p, u=tang,
            type=str(kp['type']), kind=str(kp['kind']),
            dihedral=float(dih), depth_jump=0.0,
            side_normals=ns, side_mask=nmask,
            turn=float(kp.get('turn', 0.0)),
            edge_id=f"dense:{kp['type']}:{len(out)}",
            source_kind=source_kind, sam3_prompt='', sam3_instance='',
            sam3_rel='', key_structure=True,
        ))
    return out



def _mask_to_dense_grid(mask, H, W, maps, K_dense):
    """Resample an RGB-grid SAM3 mask to the dense-depth grid using the
    calibrated intrinsic ray mapping (not naive resize when K_rgb known)."""
    raw = np.asarray(mask).astype(bool)
    if raw.shape[:2] == (H, W):
        return raw
    K_rgb = maps.get('K_rgb') if isinstance(maps, dict) else None
    if K_rgb is not None and K_dense is not None:
        yy, xx = np.mgrid[0:H, 0:W]
        un = (xx.astype(np.float64) - K_dense[0, 2]) / K_dense[0, 0]
        vn = (yy.astype(np.float64) - K_dense[1, 2]) / K_dense[1, 1]
        ur = (K_rgb[0, 0] * un + K_rgb[0, 2]).astype(np.float32)
        vr = (K_rgb[1, 1] * vn + K_rgb[1, 2]).astype(np.float32)
        out = cv2.remap(raw.astype(np.float32), ur, vr, cv2.INTER_NEAREST,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return out > 0.5
    return cv2.resize(raw.astype(np.uint8), (W, H),
                      interpolation=cv2.INTER_NEAREST).astype(bool)


def _contour_tangent_3d(maps, cnt, u, v, K, radius_px=12):
    """Estimate 3D tangent from valid original contour pixels near (u,v)."""
    if cnt is None or len(cnt) < 2:
        return None
    cpts = cnt[:, 0, :].astype(float)
    i0 = int(np.argmin(np.linalg.norm(cpts - np.array([u, v]), axis=1)))
    N = len(cpts)
    P = []
    for k in range(-int(radius_px), int(radius_px) + 1):
        pu, pv = cpts[(i0 + k) % N]
        p, _, _ = _pixel_ray_point(maps, pu, pv, K)
        if p is not None:
            P.append(p)
    if len(P) < 2:
        return None
    P = np.stack(P, 0)
    if len(P) >= 3:
        _, _, vt = np.linalg.svd(P - P.mean(0), full_matrices=False)
        t = vt[0]
    else:
        t = P[-1] - P[0]
    n = float(np.linalg.norm(t))
    if not np.isfinite(n) or n < 1e-9:
        return None
    return t / n

def extract_sam3_contour_keys(maps: Dict, instances: List[Dict], K,
                              cfg: Optional[Dict] = None):
    """SAM3 mask contour -> simplified structural vertices (not dense samples)."""
    c = dict(DENSE_CFG, **(cfg or {}))
    H, W = maps['valid'].shape
    out = []
    for inst in instances:
        m_bool = _mask_to_dense_grid(inst['mask'], H, W, maps, K)
        m = m_bool.astype(np.uint8)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
        if not cnts:
            continue
        cnt = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(cnt) < 60:
            continue
        ap = cv2.approxPolyDP(cnt, float(c['sam3_poly_eps_px']),
                              True).reshape(-1, 2)
        if len(ap) < 3:
            continue
        mb = m.astype(bool)
        for j, (u, v) in enumerate(ap):
            u = float(u); v = float(v)
            if not (c['border_margin'] <= u < W - c['border_margin'] and
                    c['border_margin'] <= v < H - c['border_margin']):
                continue
            # strict geometric depth at the vertex pixel (hooks=+inf skipped)
            p, ui, vi = _pixel_ray_point(maps, u, v, K)
            if p is None:
                continue
            z = float(p[2])
            prev = ap[(j - 1) % len(ap)]; nxt = ap[(j + 1) % len(ap)]
            v1 = np.array([u - prev[0], v - prev[1]])
            v2 = np.array([nxt[0] - u, nxt[1] - v])
            nm = float(np.linalg.norm(v1) * np.linalg.norm(v2))
            turn = (float(np.degrees(np.arccos(np.clip(
                float(v1 @ v2) / nm, -1, 1)))) if nm > 1e-6 else 0.0)
            if turn < float(c['sam3_min_turn_deg']):
                # skip smooth mid-edge vertices (e.g., monitor lower edge)
                continue
            # 3D tangents from adjacent simplified vertices (use local depth)
            dirs3 = []
            for a, b in ((prev, ap[j]), (ap[j], nxt)):
                pa, _, _ = _pixel_ray_point(maps, float(a[0]), float(a[1]), K)
                pb, _, _ = _pixel_ray_point(maps, float(b[0]), float(b[1]), K)
                if pa is not None and pb is not None:
                    d = pb - pa; nn = float(np.linalg.norm(d))
                    if nn > 1e-6:
                        dirs3.append(d / nn)
            if not dirs3:
                tloc = _contour_tangent_3d(maps, cnt, u, v, K,
                                           radius_px=int(c['sam3_poly_eps_px']) + 4)
                if tloc is None:
                    # no valid local contour depth support -> reject point
                    continue
                dirs3 = [tloc]
            # side normals from normal map on inside/outside patches
            ns = []
            for inside in (True, False):
                y0, y1 = max(0, int(v) - 5), min(H, int(v) + 6)
                x0, x1 = max(0, int(u) - 5), min(W, int(u) + 6)
                mm = mb[y0:y1, x0:x1]
                if not inside:
                    mm = ~mm
                sel = mm & maps['valid'][y0:y1, x0:x1]
                vals = []
                for yy, xx in zip(*np.nonzero(sel)):
                    n = maps['N'][y0 + yy, x0 + xx]
                    if np.linalg.norm(n) > 0.4:
                        vals.append(n)
                if vals:
                    nn_ = np.median(np.stack(vals), axis=0)
                    nn_ /= max(np.linalg.norm(nn_), 1e-9)
                    if all(abs(float(nn_ @ q)) < 0.96 for q in ns):
                        ns.append(nn_)
                    if len(ns) >= 3:
                        break
            if not ns:
                continue
            dih = _dihedral_from_normals(ns)
            # depth jump across boundary ring
            y0, y1 = max(0, int(v) - 8), min(H, int(v) + 9)
            x0, x1 = max(0, int(u) - 8), min(W, int(u) + 9)
            subo = (~mb[y0:y1, x0:x1]) & maps['valid'][y0:y1, x0:x1]
            jump = (abs(z - float(np.median(maps['D_geom'][y0:y1, x0:x1][subo])))
                    if subo.any() else 0.0)
            typ = 'B' if jump > 0.10 else ('C' if dih >= 25.0 else 'P')
            out.append(dict(
                uv=np.array([u, v]), x=p, u=dirs3[0], type=typ,
                kind='corner' if turn >= 25.0 else 'endpoint',
                dihedral=float(dih), depth_jump=float(jump),
                side_normals=np.stack(ns), side_mask=np.ones(len(ns), bool),
                turn=float(turn),
                edge_id=f"sam3:{inst['key']}:{j}", source_kind='sam3_contour',
                sam3_prompt=str(inst['prompt']),
                sam3_instance=str(inst['key']), sam3_rel='contour',
                key_structure=True, incident_dirs=dirs3,
            ))
    out.sort(key=lambda z: (-{'corner': 2, 'endpoint': 1}.get(z['kind'], 0),
                            -z['turn']))
    return out[:int(c['source_sam3_max'])]


def _package(records: List[Dict], max_side=3) -> Dict:
    if not records:
        return dict(P=np.zeros((0, 3)), U=np.zeros((0, 3)),
                    T=np.zeros(0, dtype=object), D=np.zeros(0),
                    J=np.zeros(0), E=np.zeros(0, dtype=object),
                    EL=np.zeros(0), F=np.zeros(0),
                    NS=np.zeros((0, max_side, 3)),
                    NSM=np.zeros((0, max_side), bool),
                    PIX=np.zeros((0, 2)), KIND=np.zeros(0, dtype=object),
                    NDEG=np.zeros(0), NTURN=np.zeros(0),
                    NCD=np.zeros(0), SRC_KIND=np.zeros(0, dtype=object),
                    SAM3_PROMPT=np.zeros(0, dtype=object),
                    SAM3_INST=np.zeros(0, dtype=object),
                    SAM3_REL=np.zeros(0, dtype=object),
                    KEY=np.zeros(0, bool), records=[])
    P, U, T, D, J, E, EL, PIX, KIND, NTURN = [], [], [], [], [], [], [], [], [], []
    NS = []; NSM = []; SRCK = []; SP = []; SI = []; SR = []
    for r in records:
        P.append(r['x']); U.append(r['u']); T.append(r['type'])
        D.append(r['dihedral']); J.append(r.get('depth_jump', 0.0))
        E.append(r['edge_id']); EL.append(r.get('edge_len', 0.0))
        PIX.append(r['uv']); KIND.append(r['kind']); NTURN.append(r.get('turn', 0.0))
        n = np.zeros((max_side, 3)); m = np.zeros(max_side, bool)
        ns = r['side_normals']; mm = r.get('side_mask', np.ones(len(ns), bool))
        k = min(len(ns), max_side)
        if k:
            n[:k] = ns[:k]; m[:k] = mm[:k]
        NS.append(n); NSM.append(m)
        SRCK.append(r.get('source_kind', '')); SP.append(r.get('sam3_prompt', ''))
        SI.append(r.get('sam3_instance', '')); SR.append(r.get('sam3_rel', ''))
    return dict(
        P=np.stack(P), U=np.stack(U), T=np.array(T, object),
        D=np.array(D, float), J=np.array(J, float),
        E=np.array(E, object), EL=np.array(EL, float),
        F=np.full(len(P), 0.5, float),
        NS=np.stack(NS), NSM=np.stack(NSM), PIX=np.stack(PIX),
        KIND=np.array(KIND, object), NDEG=np.ones(len(P)),
        NTURN=np.array(NTURN, float), NCD=np.zeros(len(P)),
        SRC_KIND=np.array(SRCK, object),
        SAM3_PROMPT=np.array(SP, object), SAM3_INST=np.array(SI, object),
        SAM3_REL=np.array(SR, object), KEY=np.ones(len(P), bool),
        records=records,
    )


def build_dense_source_cloud(assets: Dict, dense_src: np.ndarray,
                             instances: List[Dict], K: np.ndarray,
                             cfg: Optional[Dict] = None):
    c = dict(DENSE_CFG, **(cfg or {}))
    t0 = time.time()
    maps = dense_structure_maps(dense_src, K, c)
    if isinstance(assets, dict) and 'Ks' in assets:
        maps['K_rgb'] = np.asarray(assets['Ks'], float)
    dense_keys = extract_dense_keys(maps, K, dict(c, max_dense_keys=c['source_dense_max']),
                                    source_kind='dense_key')
    sam_keys = extract_sam3_contour_keys(maps, instances, K, c)
    merged = list(sam_keys)
    for k in dense_keys:
        if any(np.linalg.norm(k['uv'] - q['uv']) < float(c['dedupe_px'])
               for q in merged):
            continue
        merged.append(k)
    cloud = _package(merged, max_side=3)
    info = dict(source_time_s=time.time() - t0,
                n_points=len(merged),
                n_sam3=sum(1 for r in merged if r['source_kind'] == 'sam3_contour'),
                n_dense=sum(1 for r in merged if r['source_kind'] == 'dense_key'),
                n_edges_B=int(maps['B'].sum()), n_edges_C=int(maps['C'].sum()),
                n_skeleton=int(maps['skel'].sum()),
                n_instances=len(instances))
    return cloud, info, maps


def build_dense_target_cloud(assets: Dict, dense_tgt: np.ndarray,
                             K: np.ndarray, cfg: Optional[Dict] = None):
    c = dict(DENSE_CFG, **(cfg or {}))
    t0 = time.time()
    maps = dense_structure_maps(dense_tgt, K, c)
    keys = extract_dense_keys(maps, K, dict(c, max_dense_keys=c['target_max']),
                              source_kind='dense_key')
    cloud = _package(keys, max_side=3)
    info = dict(target_time_s=time.time() - t0, n_points=len(keys),
                n_edges_B=int(maps['B'].sum()), n_edges_C=int(maps['C'].sum()),
                n_skeleton=int(maps['skel'].sum()))
    return cloud, info, maps


def collect_event_locations(maps: Dict, K, instances: Optional[List[Dict]] = None,
                            is_source: bool = False, cfg: Optional[Dict] = None):
    """All structural-change locations (un-capped event universe) for mutual snapping."""
    c = dict(DENSE_CFG, **(cfg or {}))
    H, W = maps['valid'].shape
    sk, skB = maps['skel'], maps['skB']
    node_mask, cn, chains = _trace_chains(sk, skB)
    ev = []
    # chain corners + type changes
    for ch in chains:
        if ch['n'] < int(c['min_chain_px']):
            continue
        pts = ch['pts']
        yy = np.clip(ch['orig'][:, 1].astype(int), 0, H - 1)
        xx = np.clip(ch['orig'][:, 0].astype(int), 0, W - 1)
        tp_b = skB[yy, xx]
        for idx_ch in _type_changes(pts, tp_b, min_run=2):
            ev.append(dict(uv=np.asarray(pts[idx_ch], float),
                           type='B' if tp_b[idx_ch] else 'C',
                           kind='type_change', edge_id=f"dense_ev:{len(ev)}"))
        if ch.get('closed', False):
            for i, turn in _cyclic_corners(pts, k=4,
                                           corner_deg=float(c['corner_deg'])):
                ev.append(dict(uv=np.asarray(pts[i], float), type=ch['type'],
                               kind='corner', edge_id=f"dense_ev:{len(ev)}"))
        else:
            idxs = _rdp(pts, float(c['rdp_eps_px']))
            for k in range(1, len(idxs) - 1):
                i = idxs[k]
                v1 = pts[i] - pts[idxs[k - 1]]; v2 = pts[idxs[k + 1]] - pts[i]
                nm = float(np.linalg.norm(v1) * np.linalg.norm(v2))
                if nm < 1e-6:
                    continue
                turn = float(np.degrees(np.arccos(np.clip(
                    float(v1 @ v2) / nm, -1, 1))))
                if turn >= float(c['corner_deg']):
                    ev.append(dict(uv=np.asarray(pts[i], float), type=ch['type'],
                                   kind='corner', edge_id=f"dense_ev:{len(ev)}"))
    # endpoints / junctions
    nlab, nn = ndi.label(ndi.binary_dilation(node_mask, np.ones((3, 3))), structure=np.ones((3, 3)))
    for ni in range(1, nn + 1):
        ysn, xsn = np.nonzero((nlab == ni) & node_mask)
        if len(ysn) == 0:
            continue
        cy, cx = float(np.mean(ysn)), float(np.mean(xsn))
        cnmax = int(cn[ysn, xsn].max())
        kind = 'endpoint' if cnmax <= 1 else ('T' if cnmax >= 3 else 'corner')
        y0, y1 = max(0, int(cy) - 3), min(H, int(cy) + 4)
        x0, x1 = max(0, int(cx) - 3), min(W, int(cx) + 4)
        sb = int(skB[y0:y1, x0:x1].sum()); st = int(sk[y0:y1, x0:x1].sum())
        typ = 'B' if st > 0 and sb >= 0.5 * st else 'C'
        ev.append(dict(uv=np.array([cx, cy], float), type=typ, kind=kind,
                       edge_id=f"dense_ev:{len(ev)}"))
    # SAM3 contour vertices (all structural corners; for source only)
    if is_source and instances:
        for inst in instances:
            m_bool = _mask_to_dense_grid(inst['mask'], H, W, maps, K)
            m = m_bool.astype(np.uint8)
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if not cnts:
                continue
            cnt = max(cnts, key=cv2.contourArea)
            if cv2.contourArea(cnt) < 60:
                continue
            ap = cv2.approxPolyDP(cnt, float(c['sam3_poly_eps_px']), True).reshape(-1, 2)
            for j, (u, v) in enumerate(ap):
                u = float(u); v = float(v)
                if not (c['border_margin'] <= u < W - c['border_margin'] and
                        c['border_margin'] <= v < H - c['border_margin']):
                    continue
                prev = ap[(j - 1) % len(ap)]; nxt = ap[(j + 1) % len(ap)]
                v1 = np.array([u - prev[0], v - prev[1]]); v2 = np.array([nxt[0] - u, nxt[1] - v])
                nm = float(np.linalg.norm(v1) * np.linalg.norm(v2))
                turn = float(np.degrees(np.arccos(np.clip(float(v1 @ v2) / nm, -1, 1)))) if nm > 1e-6 else 0.0
                if turn < float(c['sam3_min_turn_deg']):
                    continue
                ev.append(dict(uv=np.array([u, v]), type='P', kind='corner',
                               edge_id=f"sam3_ev:{inst['key']}:{j}",
                               sam3_prompt=str(inst['prompt']),
                               sam3_instance=str(inst['key']), sam3_rel='contour',
                               is_sam3=True))
    # dedupe within dedupe_px
    pr = {'T': 3, 'corner': 2, 'type_change': 2, 'endpoint': 1}
    ev.sort(key=lambda z: -pr.get(z['kind'], 0))
    out = []
    for e in ev:
        if any(np.linalg.norm(e['uv'] - q['uv']) < float(c['dedupe_px']) for q in out):
            continue
        out.append(e)
    return out
