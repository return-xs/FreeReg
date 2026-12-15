"""E22b: densify the cloud's self-view before rendering normals.

13k points cover at most 4% of a 640x480 raster, so the raw normal render is
96% inpaint.  Here the depth is interpolated (linear over the projected convex
hull), and the normals are computed from the INTERPOLATED depth -- dense and
without the per-point PCA noise that polluted the earlier normal maps.
"""
import json
import sys

import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
import experiments.freereg_elemgraph.e14_nodes as N  # noqa: E402
import experiments.freereg_elemgraph.e22_selfview as SV  # noqa: E402
import cv2  # noqa: E402
from scipy.interpolate import griddata


def dense_depth_selfview(cloud, K, H, W):
    x, y, z = cloud[:, 0], cloud[:, 1], cloud[:, 2]
    ok = z > 0.1
    u = K[0, 0] * x / z + K[0, 2]
    v = K[1, 1] * y / z + K[1, 2]
    ok &= (u >= 0) & (u < W) & (v >= 0) & (v < H)
    gu, gv = np.meshgrid(np.arange(W), np.arange(H))
    d = griddata(np.stack([u[ok], v[ok]], 1), z[ok], (gu, gv), method='linear')
    return d


def main():
    img, cloud, K, T = N.load_pair(0)
    H, W = img.shape[:2]
    d = dense_depth_selfview(cloud, K, H, W)
    cov = float(np.mean(np.isfinite(d)))
    NI = SV.__dict__  # noqa: F841
    nd = np.nan_to_num(d, nan=np.nanmedian(d)).astype(np.float32)
    gx = cv2.Sobel(nd, cv2.CV_32F, 1, 0, ksize=5)
    gy = cv2.Sobel(nd, cv2.CV_32F, 0, 1, ksize=5)
    n = np.stack([-gx, -gy, np.ones_like(nd)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
    nimg = ((n + 1) * 127.5).clip(0, 255).astype(np.uint8)
    nimg[~np.isfinite(d)] = 0
    g = cv2.cvtColor(nimg, cv2.COLOR_RGB2GRAY)
    e = cv2.Canny(cv2.GaussianBlur(g, (3, 3), 0), 40, 120)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 4, figsize=(19, 3.9))
    ax[0].imshow(img); ax[0].set_title('RGB'); ax[0].axis('off')
    ax[1].imshow(np.where(np.isfinite(d), d, np.nan), cmap='magma'); ax[1].set_title('dense self-view depth (%.0f%% cov)' % (100 * cov)); ax[1].axis('off')
    ax[2].imshow(nimg); ax[2].set_title('normals from dense depth'); ax[2].axis('off')
    ax[3].imshow(e, cmap='gray'); ax[3].set_title('edges (%d px)' % int(e.sum())); ax[3].axis('off')
    plt.tight_layout(); plt.savefig('idea-stage/figures/e22b_dense.png', dpi=130, bbox_inches='tight')
    out = dict(coverage=round(cov, 3), edge_px=int(e.sum()))
    print(json.dumps(out))
    json.dump(out, open('experiments/freereg_elemgraph/e22b_dense.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
