"""Visualise E25: cloud edges (silhouettes + plane outlines), image LSD, ring."""
import sys
import numpy as np
sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
import experiments.freereg_elemgraph.e14_nodes as N
import experiments.freereg_elemgraph.e25_ring as R
import experiments.freereg_elemgraph.e21_objects as O
import experiments.freereg_sparse_match.e13_elements as E13
import cv2
from scipy.spatial import ConvexHull
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

img, cloud, K, T = N.load_pair(0)
H, W = img.shape[:2]
ec = R.cloud_edges(cloud, K, H, W)
ei = np.zeros((H, W), np.uint8)
for s in E13.merge_segments(E13.lsd_multichannel(img)):
    cv2.line(ei, (int(s[0]), int(s[1])), (int(s[2]), int(s[3])), 255, 1)
objs = O.objects_of(cloud)
ring_img = np.zeros((H, W), np.uint8)
if objs:
    Q = objs[0]
    Y = Q @ T[:3, :3].T + T[:3, 3]; z = Y[:, 2]; ok = z > 0.1
    u = K[0, 0] * Y[ok, 0] / z[ok] + K[0, 2]; v = K[1, 1] * Y[ok, 1] / z[ok] + K[1, 2]
    ins = (u > 1) & (u < W - 1) & (v > 1) & (v < H - 1)
    uv = np.stack([u[ins], v[ins]], 1)
    m = np.zeros((H, W), np.uint8); cv2.fillPoly(m, [uv[ConvexHull(uv).vertices].astype(np.int32)], 1)
    ring_img = cv2.dilate(m, np.ones((7, 7), np.uint8)) - cv2.erode(m, np.ones((7, 7), np.uint8))
fig, ax = plt.subplots(2, 2, figsize=(13, 8.4))
ax[0, 0].imshow(img); ax[0, 0].imshow(ei, cmap='autumn', alpha=.5); ax[0, 0].set_title('image LSD (%d px)' % int((ei > 0).sum())); ax[0, 0].axis('off')
ax[0, 1].imshow(ec, cmap='gray'); ax[0, 1].set_title('cloud edges = silhouettes + plane outlines (%d px)' % int((ec > 0).sum())); ax[0, 1].axis('off')
ax[1, 0].imshow(img); ax[1, 0].imshow(ec, cmap='cool', alpha=.5); ax[1, 0].set_title('cloud edges on RGB (display only)'); ax[1, 0].axis('off')
ax[1, 1].imshow(ring_img, cmap='gray'); ax[1, 1].set_title('boundary ring used for the descriptor'); ax[1, 1].axis('off')
plt.tight_layout(); plt.savefig('idea-stage/figures/e25_ring.png', dpi=130, bbox_inches='tight')
print('saved')
