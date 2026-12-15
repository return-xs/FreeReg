"""E23: cloud-side object silhouettes from depth discontinuity (pose-free).

Depth jumps (not normal gradients) mark object boundaries.  The silhouette is
computed in the cloud's OWN camera view; it is only projected to the RGB view
for display (GT pose), never used there.
"""
import json
import sys

import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
import experiments.freereg_elemgraph.e14_nodes as N  # noqa: E402
import experiments.freereg_elemgraph.e22b_dense as DB  # noqa: E402
import cv2  # noqa: E402


def main():
    img, cloud, K, T = N.load_pair(0)
    H, W = img.shape[:2]
    d = DB.dense_depth_selfview(cloud, K, H, W).astype(np.float32)
    valid = np.isfinite(d)
    dz_h = np.zeros_like(d); dz_v = np.zeros_like(d)
    dz_h[:, :-1] = np.abs(d[:, 1:] - d[:, :-1])
    dz_v[:-1, :] = np.abs(d[1:, :] - d[:-1, :])
    jump = np.maximum(dz_h, dz_v)
    jump[~valid] = 0
    # relative + absolute threshold: 5 cm or 4% of the local depth
    thr = np.maximum(0.05, 0.04 * np.nan_to_num(d))
    edge = (jump > thr) & valid
    edge = cv2.morphologyEx(edge.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    edge = cv2.ximgproc.thinning(edge * 255) if hasattr(cv2, 'ximgproc') else edge * 255
    # back-project to 3D, then to the RGB view (display only)
    ys, xs = np.nonzero(edge)
    z = d[ys, xs]
    Xc = np.stack([(xs - K[0, 2]) / K[0, 0] * z, (ys - K[1, 2]) / K[1, 1] * z, z], 1)
    Xw = np.linalg.inv(T)[:3, :3] @ Xc.T + np.linalg.inv(T)[:3, 3:4]
    Y = T[:3, :3] @ Xw + T[:3, 3:4]
    zz = np.maximum(Y[2], 1e-6)
    uu = K[0, 0] * Y[0] / zz + K[0, 2]
    vv = K[1, 1] * Y[1] / zz + K[1, 2]
    ok = (zz[0] > 0.1) & (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
    vis = img.copy()
    for u, v in zip(uu[ok], vv[ok]):
        cv2.circle(vis, (int(u), int(v)), 0, (255, 0, 0), -1)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 4, figsize=(19, 4.0))
    ax[0].imshow(img); ax[0].set_title('RGB'); ax[0].axis('off')
    ax[1].imshow(np.where(valid, d, np.nan), cmap='magma'); ax[1].set_title('dense self-view depth'); ax[1].axis('off')
    ax[2].imshow(edge, cmap='gray'); ax[2].set_title('depth-jump silhouettes (%d px)' % int((edge > 0).sum())); ax[2].axis('off')
    ax[3].imshow(vis); ax[3].set_title('silhouettes projected to RGB (display only)'); ax[3].axis('off')
    plt.tight_layout(); plt.savefig('idea-stage/figures/e23_silhouette.png', dpi=130, bbox_inches='tight')
    out = dict(edge_px=int((edge > 0).sum()), coverage=round(float(valid.mean()), 3))
    print(json.dumps(out))
    json.dump(out, open('experiments/freereg_elemgraph/e23_silhouette.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
