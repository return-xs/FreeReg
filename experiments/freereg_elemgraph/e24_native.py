"""E24: (1) cloud-side edges = E13 LSD on the cloud's own pseudo-image + depth-jump
silhouettes; (2) two-sided native-view contour descriptors -> oracle gap.

Cloud pseudo-image channels: normalised dense depth, normal-x, normal-y.  LSD is
run per channel (E13's multichannel idea) and merged; the silhouettes are added.
Descriptors use the DETECTED edges inside each element (not the projected
polygon), so both sides are genuine observations of their own view.
"""
import json
import sys

import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
import experiments.freereg_elemgraph.e14_nodes as N  # noqa: E402
import experiments.freereg_elemgraph.e22b_dense as DB  # noqa: E402
import experiments.freereg_elemgraph.e23_silhouette as SI  # noqa: E402
import experiments.freereg_elemgraph.e21_objects as O  # noqa: E402
import experiments.freereg_sparse_match.e13_elements as E13  # noqa: E402
import cv2  # noqa: E402
from scipy.spatial import ConvexHull


def cloud_pseudo_image(cloud, K, H, W):
    d = DB.dense_depth_selfview(cloud, K, H, W).astype(np.float32)
    v = np.isfinite(d)
    nd = np.nan_to_num(d, nan=np.nanmedian(d))
    dn = (255 * (nd - nd.min()) / max(nd.max() - nd.min(), 1e-6)).astype(np.uint8)
    gx = cv2.Sobel(nd, cv2.CV_32F, 1, 0, ksize=5)
    gy = cv2.Sobel(nd, cv2.CV_32F, 0, 1, ksize=5)
    n = np.stack([-gx, -gy, np.ones_like(nd)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
    nx = ((n[:, :, 0] + 1) * 127.5).astype(np.uint8)
    ny = ((n[:, :, 1] + 1) * 127.5).astype(np.uint8)
    img = np.stack([dn, nx, ny], -1)
    img[~v] = 0
    return img, d


def edges_cloud(cloud, K, H, W):
    img, d = cloud_pseudo_image(cloud, K, H, W)
    segs = E13.lsd_multichannel(img)
    merged = E13.merge_segments(segs)
    e_lsd = np.zeros((H, W), np.uint8)
    for s in merged:
        cv2.line(e_lsd, (int(s[0]), int(s[1])), (int(s[2]), int(s[3])), 255, 1)
    valid = np.isfinite(d)
    dz_h = np.zeros_like(d); dz_v = np.zeros_like(d)
    dz_h[:, :-1] = np.abs(d[:, 1:] - d[:, :-1])
    dz_v[:-1, :] = np.abs(d[1:, :] - d[:-1, :])
    jump = np.maximum(dz_h, dz_v); jump[~valid] = 0
    thr = np.maximum(0.05, 0.04 * np.nan_to_num(d))
    e_sil = ((jump > thr) & valid).astype(np.uint8) * 255
    e_sil = cv2.morphologyEx(e_sil, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return img, merged, e_lsd, e_sil, (e_lsd | e_sil)


def desc(edge_map, mask):
    ys, xs = np.nonzero(edge_map[mask] > 0)
    if len(xs) < 12:
        return None
    P = np.stack([xs, ys], 1).astype(float)
    c = P.mean(0)
    # local edge orientation via structure tensor on the patch
    g = edge_map.astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    th = (np.degrees(np.arctan2(gy[ys, xs], gx[ys, xs])) % 180)
    d = np.linalg.norm(P - c, axis=1)
    per = max(d.max(), 1e-6)
    return np.r_[np.histogram(d / per, bins=4, range=(0, 1))[0] / len(P),
                 np.histogram(th, bins=4, range=(0, 180))[0] / len(th)]


def main():
    img, cloud, K, T = N.load_pair(0)
    H, W = img.shape[:2]
    pseudo, segs, e_lsd, e_sil, e_all = edges_cloud(cloud, K, H, W)
    # image-side LSD
    segs_i = E13.merge_segments(E13.lsd_multichannel(img))
    e_img = np.zeros((H, W), np.uint8)
    for s in segs_i:
        cv2.line(e_img, (int(s[0]), int(s[1])), (int(s[2]), int(s[3])), 255, 1)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(16, 8))
    ax[0, 0].imshow(img); ax[0, 0].set_title('RGB + image LSD'); ax[0, 0].imshow(e_img, cmap='autumn', alpha=.5); ax[0, 0].axis('off')
    ax[0, 1].imshow(pseudo); ax[0, 1].set_title('cloud pseudo-image (depth, nx, ny)'); ax[0, 1].axis('off')
    ax[0, 2].imshow(e_lsd, cmap='gray'); ax[0, 2].set_title('cloud LSD (%d px)' % int((e_lsd > 0).sum())); ax[0, 2].axis('off')
    ax[1, 0].imshow(e_sil, cmap='gray'); ax[1, 0].set_title('cloud silhouettes (%d px)' % int((e_sil > 0).sum())); ax[1, 0].axis('off')
    ax[1, 1].imshow(e_all, cmap='gray'); ax[1, 1].set_title('combined (%d px)' % int((e_all > 0).sum())); ax[1, 1].axis('off')
    ax[1, 2].imshow(img); ax[1, 2].imshow(e_all, cmap='cool', alpha=.5)
    ax[1, 2].set_title('combined on RGB (display only)'); ax[1, 2].axis('off')
    plt.tight_layout(); plt.savefig('idea-stage/figures/e24_cloud_edges.png', dpi=130, bbox_inches='tight')
    out = dict(cloud_lsd_px=int((e_lsd > 0).sum()), cloud_sil_px=int((e_sil > 0).sum()),
               cloud_all_px=int((e_all > 0).sum()), image_lsd_px=int((e_img > 0).sum()),
               n_cloud_segs=len(segs), n_image_segs=len(segs_i))
    print(json.dumps(out))
    json.dump(out, open('experiments/freereg_elemgraph/e24_cloud_edges.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
