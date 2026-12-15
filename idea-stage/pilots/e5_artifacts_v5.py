"""E5 v5: STRUCTURAL LINE-SEGMENT framework (user directive 2026-12-08 night).

Common idea on both sides: a structural edge is a straight segment that is
supported by geometry, and junctions are where such segments meet.  No dense
pixel-wise edge maps, no scattered points on planes:

Image side
  - Hough segments on the sigma=2 blurred RGB;
  - a segment is kept only if the geometry CHANGES across it: DA3 depth jump
    > 2 cm OR surface-normal turn > 20 deg.  This removes colour-only patches
    (blue/pink areas on a flat wall) and printed texture;
  - segments on the image border / inside detected black letterbox bars are
    dropped;
  - contours of OBJECT instances are added (structural classes excluded);
  - junctions = segment endpoints within 5 px / segment intersections.

Cloud side
  - candidate points = plane-pair junctions (two non-parallel planes within
    2 cm) + alpha-shape boundaries of object-sized planes;
  - 3D line RANSAC keeps only long straight segments (>= 0.20 m, 2 cm tol,
    >= 25 inliers), so noisy points on a plane that do not form a line vanish;
  - junctions = segment endpoints within 5 cm.
"""
import json
import os
import sys

import cv2
import numpy as np
from scipy.spatial import Delaunay
from collections import Counter
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(__file__))
from e5_artifacts_v3 import load_pair, project  # noqa: E402

STRUCT = {'wall', 'floor', 'ceiling', 'door', 'whiteboard', 'window',
          'floor mat', 'carpet', 'curtain', 'blind'}


# ---------------------------------------------------------------- image side
def _black_border_mask(img, thr=22, std_thr=10):
    """Rows/cols that are uniform near-black letterbox bars."""
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    bad = np.zeros(g.shape, bool)
    rows = (g.mean(1) < thr) & (g.std(1) < std_thr)
    bad[rows, :] = True
    cols = (g.mean(0) < thr) & (g.std(0) < std_thr)
    bad[:, cols] = True
    return bad


def image_segment_edges(img, depth, masks, classes, H, W, min_len=25,
                        border=5, jump=0.02, ang=20.0):
    black = _black_border_mask(img)
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), (0, 0), 2)
    g[black] = 0
    e_can = cv2.Canny(g, 30, 80)
    d = cv2.GaussianBlur(np.where(np.isfinite(depth), depth, 0).astype(np.float32),
                         (0, 0), 2)
    gx = cv2.Sobel(d, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(d, cv2.CV_32F, 0, 1, ksize=3)
    nrm = np.stack([gx, gy, -np.ones_like(gx)], -1)
    nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True) + 1e-9
    segs = cv2.HoughLinesP(e_can, 1, np.pi / 360, threshold=30,
                           minLineLength=min_len, maxLineGap=4)
    out = np.zeros((H, W), np.uint8)
    kept = []
    if segs is not None:
        for s in segs:
            x1, y1, x2, y2 = s[0]
            if (min(x1, y1, x2, y2) < border or max(x1, x2) >= W - border
                    or max(y1, y2) >= H - border):
                continue
            if black[int(round((y1 + y2) / 2)), int(round((x1 + x2) / 2))]:
                continue
            L = float(np.hypot(x2 - x1, y2 - y1))
            if L < min_len:
                continue
            dx, dy = (x2 - x1) / L, (y2 - y1) / L
            nx, ny = -dy, dx
            ts = np.linspace(0.15, 0.85, 12)
            xs = np.clip((x1 + (x2 - x1) * ts).astype(int), 4, W - 5)
            ys = np.clip((y1 + (y2 - y1) * ts).astype(int), 4, H - 5)
            xa = np.clip((xs + 4 * nx).astype(int), 0, W - 1)
            ya = np.clip((ys + 4 * ny).astype(int), 0, H - 1)
            xb = np.clip((xs - 4 * nx).astype(int), 0, W - 1)
            yb = np.clip((ys - 4 * ny).astype(int), 0, H - 1)
            dj = np.abs(d[ya, xa] - d[yb, xb])
            na = nrm[ya, xa]; nb = nrm[yb, xb]
            av = np.degrees(np.arccos(np.clip(np.abs((na * nb).sum(-1)), -1, 1)))
            if np.nanmean(dj) > jump or np.nanmean(av) > ang:
                cv2.line(out, (x1, y1), (x2, y2), 1, 1)
                kept.append((x1, y1, x2, y2))
    # object-instance contours only (structural classes excluded)
    for m, c in zip(masks, classes):
        if c in STRUCT:
            continue
        cnts, _ = cv2.findContours((m > 0).astype(np.uint8),
                                   cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cnts, -1, 1, 1)
    out[black] = 0
    out[:border, :] = 0; out[-border:, :] = 0
    out[:, :border] = 0; out[:, -border:] = 0
    # junctions: endpoints of kept segments that meet within 5 px
    E = np.array([(x1, y1, x2, y2) for x1, y1, x2, y2 in kept], float)
    junc = np.zeros((H, W), np.uint8)
    if len(E):
        ep = np.concatenate([E[:, :2], E[:, 2:]], 0)
        tree = cKDTree(ep)
        for i in range(len(ep)):
            js = tree.query_ball_point(ep[i], 5)
            if len(js) >= 2:
                x, y = int(round(ep[i][0])), int(round(ep[i][1]))
                cv2.circle(junc, (x, y), 1, 1, -1)
    out |= junc
    return out > 0, kept


# ---------------------------------------------------------------- cloud side
def _alpha_boundary(Q, alpha=0.12):
    if len(Q) < 20:
        return np.zeros(len(Q), bool)
    try:
        tri = Delaunay(Q)
    except Exception:
        return np.zeros(len(Q), bool)
    s = tri.simplices
    a, b, c = Q[s[:, 0]], Q[s[:, 1]], Q[s[:, 2]]
    la = np.linalg.norm(b - c, axis=1); lb = np.linalg.norm(a - c, axis=1)
    lc = np.linalg.norm(a - b, axis=1)
    ar = 0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) -
                      (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1]))
    cr = (la * lb * lc) / (4 * np.maximum(ar, 1e-12))
    s = s[cr < alpha]
    ec = Counter()
    for t in s:
        for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            ec[tuple(sorted(e))] += 1
    bnd = set()
    for e, n in ec.items():
        if n == 1:
            bnd.update(e)
    m = np.zeros(len(Q), bool)
    m[list(bnd)] = True
    return m


def _line_ransac(P, min_in=25, tol=0.02, min_len=0.20, iters=600,
                 max_lines=60, seed=0):
    rng = np.random.default_rng(seed)
    rem = np.arange(len(P))
    out = []
    for _ in range(max_lines):
        if len(rem) < min_in:
            break
        Q = P[rem]
        best = None
        for _ in range(iters):
            i, j = rng.choice(len(Q), 2, replace=False)
            d = Q[j] - Q[i]
            L = np.linalg.norm(d)
            if L < min_len:
                continue
            d = d / L
            t = (Q - Q[i]) @ d
            proj = Q[i] + np.outer(t, d)
            dist = np.linalg.norm(Q - proj, axis=1)
            inl = (dist < tol) & (t >= -0.02) & (t <= L + 0.02)
            if inl.sum() < 2:
                continue
            span = t[inl].max() - t[inl].min()
            if span < min_len:
                continue
            score = inl.sum() * span
            if best is None or score > best[0]:
                best = (score, inl, inl.sum())
        if best is None or best[2] < min_in:
            break
        out.append(rem[best[1]])
        rem = rem[~best[1]]
    return out


def cloud_segment_edges(cloud, max_planes=12, thr=0.015, min_pts=200):
    rng = np.random.default_rng(0)
    Q = cloud.copy()
    planes = []
    for _ in range(max_planes):
        if len(Q) < min_pts:
            break
        best = None
        for _ in range(600):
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
    if len(planes) < 1:
        return np.zeros(len(cloud), bool), 0
    N = np.stack([p[0] for p in planes]); Dv = np.stack([p[1] for p in planes])
    Dist = np.abs(cloud @ N.T + Dv[None, :])
    lab = Dist.argmin(1); lab[Dist.min(1) > thr] = -1
    sizes = np.bincount(lab[lab >= 0], minlength=len(planes))
    cand = np.zeros(len(cloud), bool)
    # plane-pair junctions
    for a in range(len(planes)):
        for b in range(a + 1, len(planes)):
            if np.degrees(np.arccos(np.clip(abs(N[a] @ N[b]), -1, 1))) < 25:
                continue
            cand |= (Dist[:, a] < 0.02) & (Dist[:, b] < 0.02)
    # boundaries of object-sized planes only
    for pidx in range(len(planes)):
        if sizes[pidx] < min_pts or sizes[pidx] > 0.25 * len(cloud):
            continue
        m = lab == pidx
        P = cloud[m]
        cen = P.mean(0)
        _, _, V = np.linalg.svd(P - cen, full_matrices=False)
        q2 = np.stack([(P - cen) @ V[0], (P - cen) @ V[1]], 1)
        b = _alpha_boundary(q2)
        cand[np.nonzero(m)[0][b]] = True
    idx = np.nonzero(cand)[0]
    if len(idx) < 25:
        return np.zeros(len(cloud), bool), 0
    segs = _line_ransac(cloud[idx])
    keep = np.zeros(len(cloud), bool)
    for s in segs:
        keep[idx[s]] = True
    # junctions: endpoints of segments that come within 5 cm
    ends = []
    for s in segs:
        P = cloud[idx[s]]
        d = P[-1] - P[0]
        if np.linalg.norm(d) > 1e-6:
            ends += [P[np.argmin(P @ d)], P[np.argmax(P @ d)]]
    if len(ends) >= 2:
        ends = np.stack(ends)
        tree = cKDTree(ends)
        close = tree.query_ball_point(ends, 0.05)
        # junction points: midpoints of close endpoint pairs (mark nearest cloud points)
        tcloud = cKDTree(cloud)
        for i, js in enumerate(close):
            for j in js:
                if j <= i:
                    continue
                mid = 0.5 * (ends[i] + ends[j])
                for k in tcloud.query_ball_point(mid, 0.02):
                    keep[k] = True
    return keep, len(segs)


OUT = 'idea-stage/pilots/e5v5'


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
        e_img, segs = image_segment_edges(img, da3, masks, classes, H, W)
        edge, n_seg = cloud_segment_edges(cloud)
        uv, ok = project(cloud[edge], K, T, W, H)
        ep = np.stack(np.nonzero(e_img)[::-1], 1)
        d = np.full(len(uv), 1e9)
        if ok.sum() and len(ep):
            d[ok], _ = cKDTree(ep).query(uv[ok], k=1)
        align5 = float(np.mean(d[ok] <= 5)) if ok.any() else 0.0
        align10 = float(np.mean(d[ok] <= 10)) if ok.any() else 0.0
        np.savez_compressed(f'{OUT}/{pi}.npz', image=img, cloud=cloud,
                            cloud_edge=edge, edge_img=e_img, proj_uv=uv,
                            proj_ok=ok, proj_dist=d, K=K, T=T,
                            n_seg=int(n_seg), n_img_seg=len(segs))
        rows.append(dict(pair=pi, tag=f"{p['ds']}_{p['scene']}_{p['image']}",
                         n_img_edge=int(e_img.sum()), n_img_seg=len(segs),
                         n_cloud_edge=int(edge.sum()), n_cloud_seg=int(n_seg),
                         align5=align5, align10=align10))
        print(json.dumps(rows[-1]), flush=True)
    json.dump(rows, open(f'{OUT}/summary.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
