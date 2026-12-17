"""Shared cloud packaging + grid geometry helpers for coarsepose pipeline."""
from __future__ import annotations
import numpy as np
import cv2
from scipy.spatial import cKDTree


def package_cloud(records, max_side=3):
    if not records:
        return dict(P=np.zeros((0, 3)), U=np.zeros((0, 3)),
                    T=np.zeros(0, dtype=object), D=np.zeros(0), J=np.zeros(0),
                    E=np.zeros(0, dtype=object), EL=np.zeros(0), F=np.zeros(0),
                    NS=np.zeros((0, max_side, 3)), NSM=np.zeros((0, max_side), bool),
                    PIX=np.zeros((0, 2)), KIND=np.zeros(0, dtype=object),
                    NDEG=np.zeros(0), NTURN=np.zeros(0), NCD=np.zeros(0),
                    SRC_KIND=np.zeros(0, dtype=object),
                    SAM3_PROMPT=np.zeros(0, dtype=object),
                    SAM3_INST=np.zeros(0, dtype=object),
                    SAM3_REL=np.zeros(0, dtype=object),
                    STRUCT=np.zeros(0, dtype=object),
                    PLANE_ID=np.zeros(0, dtype=object),
                    KEY=np.zeros(0, bool), records=[])
    P, U, T, D, J, E, EL, PIX, KIND = [], [], [], [], [], [], [], [], []
    NS, NSM, SRCK, SP, SI, SR, TURN = [], [], [], [], [], [], []
    STRUCT, PLANE_ID = [], []
    for r in records:
        P.append(r['x']); U.append(r['u']); T.append(r['type'])
        D.append(r.get('dihedral', 0.0)); J.append(r.get('depth_jump', 0.0))
        E.append(r.get('edge_id', '')); EL.append(r.get('edge_len', 0.0))
        PIX.append(r['uv']); KIND.append(r.get('kind', 'mid'))
        TURN.append(r.get('turn', 0.0))
        n = np.zeros((max_side, 3)); m = np.zeros(max_side, bool)
        ns = np.asarray(r.get('side_normals', np.zeros((0, 3))), float)
        mm = np.asarray(r.get('side_mask', np.ones(len(ns), bool)), bool)
        k = min(len(ns), max_side)
        if k:
            n[:k] = ns[:k]; m[:k] = mm[:k]
        NS.append(n); NSM.append(m)
        SRCK.append(r.get('source_kind', ''))
        SP.append(r.get('sam3_prompt', ''))
        SI.append(r.get('sam3_instance', ''))
        SR.append(r.get('sam3_rel', ''))
        STRUCT.append(r.get('struct', ''))
        PLANE_ID.append(r.get('plane_id', ''))
    P = np.stack(P).astype(float)
    U = np.stack(U).astype(float)
    U = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-9)
    return dict(
        P=P, U=U, T=np.array(T, object), D=np.array(D, float), J=np.array(J, float),
        E=np.array(E, object), EL=np.array(EL, float), F=np.full(len(P), 0.5, float),
        NS=np.stack(NS), NSM=np.stack(NSM), PIX=np.stack(PIX).astype(float),
        KIND=np.array(KIND, object), NDEG=np.ones(len(P)), NTURN=np.array(TURN, float),
        NCD=np.zeros(len(P)), SRC_KIND=np.array(SRCK, object),
        SAM3_PROMPT=np.array(SP, object), SAM3_INST=np.array(SI, object),
        SAM3_REL=np.array(SR, object),
        STRUCT=np.array(STRUCT, object), PLANE_ID=np.array(PLANE_ID, object),
        KEY=np.ones(len(P), bool), records=records)


def strict_ray_point(D, valid, K, u, v):
    """Exact valid depth pixel -> 3D point (no hole borrowing / smoothing)."""
    H, W = D.shape
    ui = int(round(float(u))); vi = int(round(float(v)))
    if not (0 <= ui < W and 0 <= vi < H):
        return None, ui, vi
    if not bool(valid[vi, ui]):
        return None, ui, vi
    z = float(D[vi, ui])
    if not np.isfinite(z) or z <= 0.1:
        return None, ui, vi
    return np.array([(ui - K[0, 2]) / K[0, 0] * z,
                     (vi - K[1, 2]) / K[1, 1] * z, z]), ui, vi


def lift_mask_points(mask, D, valid, K, pts, rad=7):
    """Lift valid pixels of mask near (u,v) to 3D, return array (N,3)."""
    H, W = D.shape
    ui, vi = int(round(float(pts[0]))), int(round(float(pts[1])))
    y0, y1 = max(0, vi - rad), min(H, vi + rad + 1)
    x0, x1 = max(0, ui - rad), min(W, ui + rad + 1)
    ys, xs = np.nonzero(mask[y0:y1, x0:x1] & valid[y0:y1, x0:x1])
    P = []
    for yy, xx in zip(ys + y0, xs + x0):
        z = float(D[yy, xx])
        if np.isfinite(z) and z > 0.1:
            P.append([(xx - K[0, 2]) / K[0, 0] * z,
                      (yy - K[1, 2]) / K[1, 1] * z, z])
    return np.stack(P) if P else np.zeros((0, 3))


def tangent_from_points(P):
    if len(P) < 2:
        return None
    if len(P) >= 3:
        _, _, vt = np.linalg.svd(P - P.mean(0), full_matrices=False)
        t = vt[0]
    else:
        t = P[-1] - P[0]
    n = float(np.linalg.norm(t))
    return t / n if (np.isfinite(n) and n > 1e-9) else None


def sample_normals_side(N, valid, u, v, tangent_uv=None, max_k=3):
    H, W = valid.shape
    ns = []
    if tangent_uv is not None and np.linalg.norm(tangent_uv) > 1e-6:
        t = np.asarray(tangent_uv, float) / np.linalg.norm(tangent_uv)
        perp = np.array([-t[1], t[0]])
        dirs = [perp, -perp]; offs = (3.0, 6.0, 10.0)
    else:
        dirs = [np.array([np.cos(a), np.sin(a)]) for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
        offs = (4.0, 7.0)
    for d in dirs:
        for rr in offs:
            sx = int(round(u + rr * d[0])); sy = int(round(v + rr * d[1]))
            if 0 <= sx < W and 0 <= sy < H and valid[sy, sx]:
                n = N[sy, sx]
                if np.linalg.norm(n) > 0.4 and all(abs(float(n @ q)) < 0.94 for q in ns):
                    ns.append(n)
                    if len(ns) >= max_k:
                        return np.stack(ns), np.ones(len(ns), bool)
    if len(ns) > 0:
        return np.stack(ns), np.ones(len(ns), bool)
    if not ns:
        y0, y1 = max(0, int(v) - 3), min(H, int(v) + 4)
        x0, x1 = max(0, int(u) - 3), min(W, int(u) + 4)
        vals = []
        ys, xs = np.nonzero(valid[y0:y1, x0:x1])
        for yy, xx in zip(ys, xs):
            nn = N[y0 + yy, x0 + xx]
            if np.linalg.norm(nn) > 0.4:
                vals.append(nn)
        if vals:
            n = np.median(np.stack(vals), 0); n /= max(np.linalg.norm(n), 1e-9)
            return np.stack([n]), np.ones(1, bool)
    return np.zeros((0, 3)), np.zeros(0, bool)


def dihedral(ns):
    v = 0.0
    for i in range(len(ns)):
        for j in range(i + 1, len(ns)):
            v = max(v, float(np.degrees(np.arccos(np.clip(abs(float(ns[i] @ ns[j])), 0, 1)))))
    return v


def depth_jump_sides(D, valid, u, v, tangent_uv=None, offs=(3.0, 6.0, 9.0)):
    H, W = valid.shape
    if tangent_uv is not None and np.linalg.norm(tangent_uv) > 1e-6:
        t = np.asarray(tangent_uv, float) / np.linalg.norm(tangent_uv)
        perp = np.array([-t[1], t[0]])
    else:
        perp = np.array([1.0, 0.0])
    va, vb = [], []
    for rr in offs:
        for sign, arr in ((1.0, va), (-1.0, vb)):
            sx = int(round(u + sign * rr * perp[0])); sy = int(round(v + sign * rr * perp[1]))
            if 0 <= sx < W and 0 <= sy < H and valid[sy, sx]:
                z = float(D[sy, sx])
                if np.isfinite(z) and z > 0.1:
                    arr.append(z)
    if va and vb:
        return abs(float(np.median(va) - np.median(vb)))
    # fallback: max local difference in small window
    y0, y1 = max(0, int(v) - 5), min(H, int(v) + 6)
    x0, x1 = max(0, int(u) - 5), min(W, int(u) + 6)
    sub = D[y0:y1, x0:x1][valid[y0:y1, x0:x1]]
    sub = sub[np.isfinite(sub) & (sub > 0.1)]
    return float(sub.max() - sub.min()) if len(sub) >= 2 else 0.0
