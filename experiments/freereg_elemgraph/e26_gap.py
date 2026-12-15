"""E26: corrected native-view oracle gap (26 objects).

Cloud edges = depth-jump silhouettes + CREASE LINES (plane x plane, clipped to
the two planes' extents -- not plane convex hulls) + plane visible contours
(findContours on the projected plane mask, not the convex hull).
Descriptor = 3 robust ring statistics (edge coverage, dominant orientation,
ring length), with a minimum-pixel rejection instead of a forced histogram.
"""
import json
import sys

import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
import experiments.freereg_elemgraph.e14_nodes as N  # noqa: E402
import experiments.freereg_elemgraph.e22b_dense as DB  # noqa: E402
import experiments.freereg_elemgraph.e21_objects as O  # noqa: E402
import experiments.freereg_elemgraph.e18b_crossmodal_arm1 as G  # noqa: E402
import experiments.freereg_sparse_match.e13_elements as E13  # noqa: E402
import experiments.freereg_sparse_match.diag_planes_depth as dpd  # noqa: E402
import cv2  # noqa: E402
from scipy.spatial import ConvexHull


def cloud_edges(cloud, K, H, W):
    d = DB.dense_depth_selfview(cloud, K, H, W).astype(np.float32)
    v = np.isfinite(d)
    e = np.zeros((H, W), np.uint8)
    dh = np.zeros_like(d); dv = np.zeros_like(d)
    dh[:, :-1] = np.abs(d[:, 1:] - d[:, :-1]); dv[:-1, :] = np.abs(d[1:, :] - d[:-1, :])
    j = np.maximum(dh, dv); j[~v] = 0
    e[(j > np.maximum(0.05, 0.04 * np.nan_to_num(d))) & v] = 255
    e = cv2.morphologyEx(e, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    pls = [(n, dd) for n, dd, c in dpd.ransac_planes(cloud, 0.02, 300, 600, 8)[:6]]
    pts = []
    for n, dd in pls:
        P = cloud[np.abs(cloud @ n + dd) < 0.02]
        if len(P) >= 150:
            pts.append((n, dd, P))
    # crease lines = plane x plane, clipped to both planes' extents
    for i in range(len(pts)):
        for j2 in range(i + 1, len(pts)):
            n1, d1, P1 = pts[i]; n2, d2, P2 = pts[j2]
            ang = np.degrees(np.arccos(np.clip(abs(n1 @ n2), -1, 1)))
            if not (55 <= ang <= 125):
                continue
            u = np.cross(n1, n2); nu = np.linalg.norm(u)
            if nu < 0.2:
                continue
            u /= nu
            A = np.vstack([n1, n2, u])
            if abs(np.linalg.det(A)) < 1e-9:
                continue
            x0 = np.linalg.solve(A, np.array([-d1, -d2, 0.0]))
            t1 = (P1 - x0) @ u; t2 = (P2 - x0) @ u
            lo, hi = max(t1.min(), t2.min()), min(t1.max(), t2.max())
            if hi - lo < 0.05:
                continue
            ends = np.stack([x0 + lo * u, x0 + hi * u])
            z = ends[:, 2]
            if np.any(z < 0.1):
                continue
            uv = np.stack([K[0, 0] * ends[:, 0] / z + K[0, 2], K[1, 1] * ends[:, 1] / z + K[1, 2]], 1)
            if np.all(np.isfinite(uv)):
                cv2.line(e, tuple(np.int32(uv[0])), tuple(np.int32(uv[1])), 255, 1)
    # plane visible contour (not the convex hull)
    for n, dd, P in pts:
        z = P[:, 2]; ok = z > 0.1
        if ok.sum() < 60:
            continue
        uu = K[0, 0] * P[ok, 0] / z[ok] + K[0, 2]
        vv = K[1, 1] * P[ok, 1] / z[ok] + K[1, 2]
        ins = (uu > 1) & (uu < W - 1) & (vv > 1) & (vv < H - 1)
        if ins.sum() < 40:
            continue
        m = np.zeros((H, W), np.uint8)
        m[vv[ins].astype(int), uu[ins].astype(int)] = 255
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(e, cnts, -1, 255, 1)
    return e


def desc_ring(edge, ring, min_px=20):
    ys, xs = np.nonzero((edge > 0) & ring)
    if len(xs) < min_px:
        return None
    gx = cv2.Sobel(edge.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(edge.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    th = np.arctan2(gy[ys, xs], gx[ys, xs]) * 2.0     # doubled angle for circular mean
    mean_dir = 0.5 * np.arctan2(np.sin(th).mean(), np.cos(th).mean())
    coverage = len(xs) / max(int(ring.sum()), 1)
    return np.array([coverage, np.cos(mean_dir), np.sin(mean_dir)])


def main():
    gi_all, gc_all, g3_all, used = [], [], [], []
    for pi in range(7):
        img, cloud, K, T = N.load_pair(pi)
        H, W = img.shape[:2]
        ec = cloud_edges(cloud, K, H, W)
        ei = np.zeros((H, W), np.uint8)
        for s in E13.merge_segments(E13.lsd_multichannel(img)):
            cv2.line(ei, (int(s[0]), int(s[1])), (int(s[2]), int(s[3])), 255, 1)
        cnt = 0
        for Q in O.objects_of(cloud):
            Y = Q @ T[:3, :3].T + T[:3, 3]
            z = Y[:, 2]; ok = z > 0.1
            if ok.sum() < 60:
                continue
            u = K[0, 0] * Y[ok, 0] / z[ok] + K[0, 2]
            v = K[1, 1] * Y[ok, 1] / z[ok] + K[1, 2]
            ins = (u > 1) & (u < W - 1) & (v > 1) & (v < H - 1)
            if ins.sum() < 50:
                continue
            uv = np.stack([u[ins], v[ins]], 1)
            try:
                hv = ConvexHull(uv).vertices
            except Exception:
                continue
            if len(hv) < 3:
                continue
            m = np.zeros((H, W), np.uint8)
            cv2.fillPoly(m, [uv[hv].astype(np.int32)], 1)
            ring = cv2.dilate(m, np.ones((7, 7), np.uint8)) - cv2.erode(m, np.ones((7, 7), np.uint8))
            a, b = desc_ring(ei, ring > 0), desc_ring(ec, ring > 0)
            if a is None or b is None:
                continue
            gi_all.append(a); gc_all.append(b); g3_all.append(G.poly_feat(uv[hv])); used.append((pi, cnt))
            cnt += 1
        print('pair', pi, 'used', cnt)
    n = len(gi_all)
    def acc(A, B):
        if n == 0:
            return None
        ok = 0
        for i in range(n):
            d = [np.linalg.norm(A[i] - B[j]) for j in range(n)]
            ok += int(int(np.argmin(d)) == i)
        return round(ok / n, 3)
    # native descriptors are 3-dim; the 3D-projection descriptor is 8-dim, so
    # only the native-vs-native comparison is defined here
    out = dict(n=n, acc_native=acc(gi_all, gc_all), used=len(used),
               chance=round(1.0 / max(n, 1), 3))
    print(json.dumps(out))
    json.dump(out, open('experiments/freereg_elemgraph/e26_gap.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
