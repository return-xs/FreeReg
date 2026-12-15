"""E27: metric-normalised native descriptors -> oracle gap (the E26 fix).

Image side: ring edge pixels lifted with DA3 depth, globally scaled to metres by
median(z_render / z_da3) over the frame (a standard ratio, not a per-element fit).
Cloud side: ring edge pixels lifted with the dense self-view depth (already metric).
Descriptor: histogram of consecutive 3D edge-step lengths in metres + 3D extent.
"""
import json
import sys

import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
import experiments.freereg_elemgraph.e14_nodes as N  # noqa: E402
import experiments.freereg_elemgraph.e22b_dense as DB  # noqa: E402
import experiments.freereg_elemgraph.e26_gap as E26  # noqa: E402
import experiments.freereg_elemgraph.e21_objects as O  # noqa: E402
import experiments.freereg_sparse_match.e13_elements as E13  # noqa: E402
import cv2  # noqa: E402
from scipy.spatial import ConvexHull


def desc3d(edge, ring, depth, K):
    ys, xs = np.nonzero((edge > 0) & ring)
    if len(xs) < 20:
        return None
    z = depth[ys, xs]
    ok = np.isfinite(z) & (z > 0.1)
    if ok.sum() < 20:
        return None
    xs, ys, z = xs[ok], ys[ok], z[ok]
    X = np.stack([(xs - K[0, 2]) / K[0, 0] * z, (ys - K[1, 2]) / K[1, 1] * z, z], 1)
    order = np.argsort(np.arctan2(ys - ys.mean(), xs - xs.mean()))
    P = X[order]
    step = np.linalg.norm(np.diff(P, axis=0), axis=1)
    step = step[step > 1e-4]
    if len(step) < 10:
        return None
    ext = float(np.linalg.norm(P.max(0) - P.min(0)))
    return np.r_[np.histogram(step, bins=4, range=(0, 0.5))[0] / len(step), ext]


def main():
    gi, gc = [], []
    for pi in range(7):
        img, cloud, K, T = N.load_pair(pi)
        H, W = img.shape[:2]
        ec = E26.cloud_edges(cloud, K, H, W)
        dself = DB.dense_depth_selfview(cloud, K, H, W).astype(np.float32)
        ei = np.zeros((H, W), np.uint8)
        for s in E13.merge_segments(E13.lsd_multichannel(img)):
            cv2.line(ei, (int(s[0]), int(s[1])), (int(s[2]), int(s[3])), 255, 1)
        da3 = np.load(f'idea-stage/pilots/da3_depth/{pi}.npy').astype(float)
        from experiments.freereg_sparse_match.diag_depth_desc import fill_depth
        da3 = fill_depth(np.where(np.isfinite(da3), da3, np.nan))
        import experiments.freereg_elemgraph.e14_mit76 as D
        # metric reference for the RGB view: the cloud rendered at the GT pose
        # (the self-view depth is a different camera and cannot be ratioed)
        zr = D.dense_depth(cloud, K, T, H, W)
        m = np.isfinite(zr) & np.isfinite(da3) & (da3 > 1e-3)
        s0 = float(np.median(zr[m] / da3[m])) if m.sum() > 500 else 1.0
        da3m = da3 * s0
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
            mm = np.zeros((H, W), np.uint8)
            cv2.fillPoly(mm, [uv[hv].astype(np.int32)], 1)
            ring = cv2.dilate(mm, np.ones((7, 7), np.uint8)) - cv2.erode(mm, np.ones((7, 7), np.uint8))
            a = desc3d(ei, ring > 0, da3m, K)
            b = desc3d(ec, ring > 0, dself, K)
            if a is None or b is None:
                continue
            gi.append(a); gc.append(b); cnt += 1
        print('pair', pi, 'used', cnt)
    n = len(gi)
    ok = 0
    for i in range(n):
        d = [np.linalg.norm(gi[i] - gc[j]) for j in range(n)]
        ok += int(int(np.argmin(d)) == i)
    out = dict(n=n, acc_native_metric=round(ok / max(n, 1), 3), chance=round(1 / max(n, 1), 3))
    print(json.dumps(out))
    json.dump(out, open('experiments/freereg_elemgraph/e27_metric.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
