"""E29: image side = E13 STRUCTURAL edges (multichannel LSD segments + nodes);
cloud side = silhouettes + creases only, restricted to the object region.

The previous figure used the image object outline (contour) and a cluttered
cloud map (plane contours + creases everywhere).  Here:
  * image : E13 merged LSD segments (rims, creases, junctions) -- structural,
            not a silhouette trace;
  * cloud : depth-jump silhouettes + plane x plane crease lines ONLY, drawn
            only near the detected objects (no plane contours).
"""
import json
import sys

import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
import experiments.freereg_elemgraph.e14_nodes as N  # noqa: E402
import experiments.freereg_elemgraph.e22b_dense as DB  # noqa: E402
import experiments.freereg_elemgraph.e21_objects as O  # noqa: E402
import experiments.freereg_sparse_match.e13_elements as E13  # noqa: E402
import experiments.freereg_sparse_match.diag_planes_depth as dpd  # noqa: E402
import cv2  # noqa: E402
from scipy.spatial import ConvexHull


def cloud_structural(cloud, K, H, W, obj_mask):
    d = DB.dense_depth_selfview(cloud, K, H, W).astype(np.float32)
    v = np.isfinite(d)
    e = np.zeros((H, W), np.uint8)
    dh = np.zeros_like(d); dv = np.zeros_like(d)
    dh[:, :-1] = np.abs(d[:, 1:] - d[:, :-1]); dv[:-1, :] = np.abs(d[1:, :] - d[:-1, :])
    j = np.maximum(dh, dv); j[~v] = 0
    e[((j > np.maximum(0.05, 0.04 * np.nan_to_num(d))) & v)] = 255
    pls = []
    for n, dd, c in dpd.ransac_planes(cloud, 0.02, 300, 600, 8)[:6]:
        P = cloud[np.abs(cloud @ n + dd) < 0.02]
        if len(P) >= 150:
            pls.append((n, dd, P))
    for i in range(len(pls)):
        for k in range(i + 1, len(pls)):
            n1, d1, P1 = pls[i]; n2, d2, P2 = pls[k]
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
    # restrict to the neighbourhood of the objects
    near = cv2.dilate(obj_mask, np.ones((31, 31), np.uint8)) > 0
    e[~near] = 0
    return e


def main():
    img, cloud, K, T = N.load_pair(0)
    H, W = img.shape[:2]
    P2 = N.ann_image()
    objs = O.objects_of(cloud)
    obj_mask = np.zeros((H, W), np.uint8)
    for Q in objs:
        Y = Q @ T[:3, :3].T + T[:3, 3]; z = Y[:, 2]; ok = z > 0.1
        u = K[0, 0] * Y[ok, 0] / z[ok] + K[0, 2]; v = K[1, 1] * Y[ok, 1] / z[ok] + K[1, 2]
        ins = (u > 1) & (u < W - 1) & (v > 1) & (v < H - 1)
        if ins.sum() > 50:
            cv2.fillPoly(obj_mask, [np.stack([u[ins], v[ins]], 1)[ConvexHull(np.stack([u[ins], v[ins]], 1)).vertices].astype(np.int32)], 255)
    ec = cloud_structural(cloud, K, H, W, obj_mask)
    segs = E13.merge_segments(E13.lsd_multichannel(img))
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 4, figsize=(19, 4.2))
    ax[0].imshow(img)
    for s in segs:
        ax[0].plot([s[0], s[2]], [s[1], s[3]], '-', color='#f59e0b', lw=1.4)
    for code, e in N.ELEMENTS.items():
        if e['type'] != 'quad': continue
        Q = P2[e['img']]
        if len(Q) == 3: Q = np.vstack([Q, Q[1] + Q[2] - Q[0]])
        ax[0].plot(np.r_[Q[:,0], Q[0,0]], np.r_[Q[:,1], Q[0,1]], '-', color='#22d3ee', lw=1.6)
    ax[0].set_title('image: E13 structural edges (%d segments) + elements' % len(segs)); ax[0].axis('off')
    ax[1].imshow(ec, cmap='gray'); ax[1].set_title('cloud: silhouettes + creases, object region only (%d px)' % int((ec > 0).sum())); ax[1].axis('off')
    ax[2].imshow(img); ax[2].imshow(ec, cmap='cool', alpha=.7); ax[2].set_title('cloud structural edges on RGB (display)'); ax[2].axis('off')
    ax[3].imshow(img)
    for s in segs: ax[3].plot([s[0], s[2]], [s[1], s[3]], '-', color='#f59e0b', lw=1.2)
    ax[3].imshow(ec, cmap='cool', alpha=.7)
    ax[3].set_title('both structural layers'); ax[3].axis('off')
    plt.tight_layout(); plt.savefig('idea-stage/figures/e29_structural.png', dpi=130, bbox_inches='tight')
    out = dict(image_segments=len(segs), cloud_edge_px=int((ec > 0).sum()))
    print(json.dumps(out)); json.dump(out, open('experiments/freereg_elemgraph/e29_structural.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
