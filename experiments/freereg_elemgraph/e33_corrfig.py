"""E33: correspondence figure per AGENTS.md -- image (RGB plane) | cloud (own
depth-camera plane), corresponding bytes connected by coloured lines.

Cloud keypoints are projected in the CLOUD'S OWN camera plane (not the RGB view).
"""
import json
import sys

import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
import experiments.freereg_elemgraph.e14_nodes as N  # noqa: E402
import experiments.freereg_elemgraph.e14_mit76 as D  # noqa: E402
import experiments.freereg_elemgraph.e14_match as M  # noqa: E402
import experiments.freereg_elemgraph.e22b_dense as DB  # noqa: E402
import experiments.freereg_elemgraph.e31_lines as L  # noqa: E402
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

CODES = ['LB', 'RB', 'LW', 'RW']
COL = {'LB': '#ef4444', 'RB': '#f59e0b', 'LW': '#22c55e', 'RW': '#3b82f6'}


def main():
    img, cloud, K, T = N.load_pair(0)
    H, W = img.shape[:2]
    P2 = N.ann_image()
    A = N.ann_cloud()
    depth = D.dense_depth(cloud, K, T, H, W)
    dself = DB.dense_depth_selfview(cloud, K, H, W)

    kp_img, kp_cld, cols = {}, {}, []
    for code in CODES:
        corners, n_obs = L.fit_lines(P2, N.ELEMENTS[code]['img'], img)[1:]
        kp_img[code] = corners[:n_obs]
        C = A[N.ELEMENTS[code]['cld']]
        # cloud keypoints in the cloud's OWN camera plane
        Y = C  # already in the depth-camera frame
        uv_self = np.stack([K[0, 0] * Y[:, 0] / Y[:, 2] + K[0, 2],
                            K[1, 1] * Y[:, 1] / Y[:, 2] + K[1, 2]], 1)
        # lift image corners (metric) and take cyclic order correspondence
        z = np.array([np.nanmin(depth[max(0, int(round(v)) - 1):int(round(v)) + 2,
                                      max(0, int(round(u)) - 1):int(round(u)) + 2])
                      for u, v in kp_img[code]])
        Yi = np.stack([(kp_img[code][:, 0] - K[0, 2]) / K[0, 0] * z,
                       (kp_img[code][:, 1] - K[1, 2]) / K[1, 1] * z, z], 1)
        idx, _ = M.cyclic_corner_pairs(C, Yi, np.eye(3), np.zeros(3), 1.0)
        kp_cld[code] = uv_self
        for k in range(len(idx)):
            cols.append((kp_img[code][k], uv_self[idx[k]], COL[code]))

    fig, ax = plt.subplots(1, 2, figsize=(17, 6))
    ax[0].imshow(img); ax[0].set_title('image (RGB camera plane) — structural keypoints'); ax[0].axis('off')
    ax[1].imshow(np.where(np.isfinite(dself), dself, np.nan), cmap='magma')
    ax[1].set_title('cloud (depth-camera plane) — structural keypoints'); ax[1].axis('off')
    # links across the two panels, coloured per element
    for k in CODES:
        for p, q, c in [x for x in cols if x[2] == COL[k]]:
            ax[0].plot(p[0], p[1], 'o', ms=9, mfc=c, mec='white', mew=1.2)
            ax[1].plot(q[0], q[1], 'o', ms=9, mfc=c, mec='white', mew=1.2)
    # links via ConnectionPatch (correct cross-axes transform); the manual
    # figure-coordinate math blew the figure up to 32k px wide
    from matplotlib.patches import ConnectionPatch
    for p, q, c in cols:
        fig.add_artist(ConnectionPatch(xyA=p, coordsA=ax[0].transData,
                                       xyB=q, coordsB=ax[1].transData,
                                       color=c, lw=1.1, alpha=.7))
    plt.savefig('idea-stage/figures/e33_corr.png', dpi=130, bbox_inches='tight')
    print('saved', len(cols), 'links')


if __name__ == '__main__':
    main()
