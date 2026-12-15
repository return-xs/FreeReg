"""Visualise the aligned native-view representation for one object (pair 0)."""
import sys
import numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'idea-stage/pilots')
import experiments.freereg_elemgraph.e14_nodes as N
import experiments.freereg_elemgraph.e22b_dense as DB
import experiments.freereg_elemgraph.e26_gap as E26
import experiments.freereg_elemgraph.e21_objects as O
import experiments.freereg_sparse_match.e13_elements as E13
import cv2
from scipy.spatial import ConvexHull
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

img, cloud, K, T = N.load_pair(0); H, W = img.shape[:2]
ec = E26.cloud_edges(cloud, K, H, W)
dself = DB.dense_depth_selfview(cloud, K, H, W)
ei = np.zeros((H, W), np.uint8)
for s in E13.merge_segments(E13.lsd_multichannel(img)):
    cv2.line(ei, (int(s[0]), int(s[1])), (int(s[2]), int(s[3])), 255, 1)
objs = O.objects_of(cloud)
Q = objs[0]
Y = Q @ T[:3,:3].T + T[:3,3]; z = Y[:,2]; ok = z > 0.1
u = K[0,0]*Y[ok,0]/z[ok] + K[0,2]; v = K[1,1]*Y[ok,1]/z[ok] + K[1,2]
ins = (u>1)&(u<W-1)&(v>1)&(v<H-1)
uv = np.stack([u[ins], v[ins]], 1)
m = np.zeros((H,W), np.uint8); cv2.fillPoly(m, [uv[ConvexHull(uv).vertices].astype(np.int32)], 1)
ring = cv2.dilate(m, np.ones((7,7),np.uint8)) - cv2.erode(m, np.ones((7,7),np.uint8))
fig, ax = plt.subplots(1, 4, figsize=(19, 4.2))
ax[0].imshow(img); ax[0].imshow(ei, cmap='autumn', alpha=.6); ax[0].set_title('image LSD edges'); ax[0].axis('off')
ax[1].imshow(ec, cmap='gray'); ax[1].set_title('cloud edges (silhouette + crease + contour)'); ax[1].axis('off')
ax[2].imshow(ring, cmap='gray'); ax[2].set_title('element boundary ring'); ax[2].axis('off')
ax[3].imshow(img); ax[3].imshow(np.where(ring>0, ec, 0), cmap='cool', alpha=.8)
ax[3].imshow(np.where(ring>0, ei, 0), cmap='autumn', alpha=.6)
ax[3].set_title('both sides inside the ring (aligned)'); ax[3].axis('off')
plt.tight_layout(); plt.savefig('idea-stage/figures/e28_aligned.png', dpi=130, bbox_inches='tight')
print('saved')
