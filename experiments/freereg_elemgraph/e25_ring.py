"""E25: corrected two-sided native descriptors -> oracle gap on 26 objects.

Cloud edges = depth-jump silhouettes + plane-boundary outlines (crease proxies,
E15's plane x plane idea), NOT LSD on an interpolated image.
Descriptors are taken on the element's BOUNDARY RING (dilated mask minus eroded
mask), because silhouettes live on the boundary, not inside the element.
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
    # plane-boundary outlines in the self view (crease proxies)
    for n, dd, c in dpd.ransac_planes(cloud, 0.02, 300, 600, 8)[:6]:
        P = cloud[np.abs(cloud @ n + dd) < 0.02]
        if len(P) < 150:
            continue
        z = P[:, 2]; ok = z > 0.1
        if ok.sum() < 60:
            continue
        u = K[0, 0] * P[ok, 0] / z[ok] + K[0, 2]
        vv = K[1, 1] * P[ok, 1] / z[ok] + K[1, 2]
        ins = (u > 1) & (u < W - 1) & (vv > 1) & (vv < H - 1)
        if ins.sum() < 40:
            continue
        try:
            hull = ConvexHull(np.stack([u[ins], vv[ins]], 1)).vertices
        except Exception:
            continue
        pts = np.stack([u[ins], vv[ins]], 1)[hull].astype(np.int32)
        cv2.polylines(e, [pts], True, 255, 1)
    return e


def desc_ring(edge, ring):
    ys, xs = np.nonzero((edge > 0) & ring)
    if len(xs) < 10:
        return None
    P = np.stack([xs, ys], 1).astype(float)
    c = P.mean(0)
    gx = cv2.Sobel(edge.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(edge.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    th = np.degrees(np.arctan2(gy[ys, xs], gx[ys, xs])) % 180
    dd = np.linalg.norm(P - c, axis=1); per = max(dd.max(), 1e-6)
    return np.r_[np.histogram(dd / per, bins=4, range=(0, 1))[0] / len(P),
                 np.histogram(th, bins=4, range=(0, 180))[0] / len(th)]


def main():
    gi_all, gc_all, g3_all = [], [], []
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
            gi_all.append(a); gc_all.append(b); g3_all.append(G.poly_feat(uv[hv]))
            cnt += 1
        print('pair', pi, 'objects', cnt)
    n = len(gi_all)
    def acc(A, B):
        if n == 0:
            return None
        ok = 0
        for i in range(n):
            d = [np.linalg.norm(A[i] - B[j]) for j in range(n)]
            ok += int(int(np.argmin(d)) == i)
        return round(ok / n, 3)
    out = dict(n=n, acc_native_image_vs_cloud=acc(gi_all, gc_all),
               acc_image_vs_3dproj=acc(gi_all, g3_all),
               acc_cloud_vs_3dproj=acc(gc_all, g3_all))
    print(json.dumps(out))
    json.dump(out, open('experiments/freereg_elemgraph/e25_ring.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
