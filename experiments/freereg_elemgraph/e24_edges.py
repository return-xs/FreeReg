"""E24: cloud-side edges = silhouette (depth jump) + crease (normal jump),
then two-side native-view contour descriptors -> cross-modal identity + oracle gap.
"""
import json
import sys

import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
import experiments.freereg_elemgraph.e14_nodes as N  # noqa: E402
import experiments.freereg_elemgraph.e22b_dense as DB  # noqa: E402
import experiments.freereg_elemgraph.e18b_crossmodal_arm1 as G  # noqa: E402
import experiments.freereg_sparse_match.e13_elements as E13  # noqa: E402
import cv2  # noqa: E402


def edges_of(d, nimg, ang_thr=25.0):
    valid = np.isfinite(d)
    dz = np.zeros_like(d, dtype=np.float32)
    dz[:, :-1] = np.maximum(dz[:, :-1], np.abs(d[:, 1:] - d[:, :-1]))
    dz[:-1, :] = np.maximum(dz[:-1, :], np.abs(d[1:, :] - d[:-1, :]))
    thr = np.maximum(0.05, 0.04 * np.nan_to_num(d))
    sil = (dz > thr) & valid
    n = nimg.astype(np.float32) / 127.5 - 1
    ang = np.zeros_like(d, dtype=np.float32)
    c = lambda a, b: np.degrees(np.arccos(np.clip((a * b).sum(-1), -1, 1)))
    ang[:, :-1] = np.maximum(ang[:, :-1], c(n[:, 1:], n[:, :-1]))
    ang[:-1, :] = np.maximum(ang[:-1, :], c(n[1:, :], n[:-1, :]))
    crease = (ang > ang_thr) & valid
    k = np.ones((3, 3), np.uint8)
    sil = cv2.morphologyEx(sil.astype(np.uint8), cv2.MORPH_CLOSE, k)
    crease = cv2.morphologyEx(crease.astype(np.uint8), cv2.MORPH_CLOSE, k)
    return sil, crease


def poly_desc(mask_edges):
    ys, xs = np.nonzero(mask_edges)
    if len(xs) < 20:
        return None
    P = np.stack([xs, ys], 1).astype(float)
    c = P.mean(0)
    o = np.argsort(np.arctan2(P[:, 1] - c[1], P[:, 0] - c[0]))
    P = P[o]
    E = np.stack([P, np.roll(P, -1, 0)], 1)
    ln = np.linalg.norm(E[:, 1] - E[:, 0], axis=1)
    per = max(ln.sum(), 1e-9)
    v = E[:, 1] - E[:, 0]
    a = np.degrees(np.arctan2(v[:, 1], v[:, 0])) % 180
    ne = max(len(a), 1)
    return np.r_[np.histogram(ln / per, bins=4, range=(0, .6))[0] / ne,
                 np.histogram(a, bins=4, range=(0, 180))[0] / ne]


def main():
    img, cloud, K, T = N.load_pair(0)
    H, W = img.shape[:2]
    d = DB.dense_depth_selfview(cloud, K, H, W).astype(np.float32)
    nd = np.nan_to_num(d, nan=np.nanmedian(d)).astype(np.float32)
    gx = cv2.Sobel(nd, cv2.CV_32F, 1, 0, ksize=5); gy = cv2.Sobel(nd, cv2.CV_32F, 0, 1, ksize=5)
    n = np.stack([-gx, -gy, np.ones_like(nd)], -1); n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
    nimg = ((n + 1) * 127.5).clip(0, 255).astype(np.uint8)
    sil, crease = edges_of(d, nimg)
    both = ((sil | crease) > 0).astype(np.uint8)
    segs = E13.merge_segments(E13.lsd_multichannel(img))
    img_edges = np.zeros((H, W), np.uint8)
    for s in segs:
        cv2.line(img_edges, (int(s[0]), int(s[1])), (int(s[2]), int(s[3])), 1, 1)
    # element masks (2D)
    P2 = N.ann_image()
    codes = ['LB', 'RB', 'LW', 'RW']
    g_img, g_cld = [], []
    for c in codes:
        Q = P2[N.ELEMENTS[c]['img']]
        if len(Q) == 3:
            Q = np.vstack([Q, Q[1] + Q[2] - Q[0]])
        m = np.zeros((H, W), np.uint8); cv2.fillPoly(m, [Q.astype(np.int32)], 1)
        g_img.append(poly_desc(img_edges & (m > 0)))
        g_cld.append(poly_desc(both & (m > 0)))   # same mask = GT projection (evaluation only)
    D = np.zeros((4, 4))
    for i in range(4):
        for j in range(4):
            if g_img[i] is None or g_cld[j] is None:
                D[i, j] = 9; continue
            D[i, j] = float(np.linalg.norm(g_img[i] - g_cld[j]))
    acc = float(np.mean(np.argmax(-D, 1) == np.arange(4)))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 4, figsize=(19, 4.0))
    ax[0].imshow(nimg); ax[0].set_title('dense cloud normals'); ax[0].axis('off')
    ax[1].imshow(crease * 255, cmap='gray'); ax[1].set_title('crease (normal jump)'); ax[1].axis('off')
    ax[2].imshow(both * 255, cmap='gray'); ax[2].set_title('silhouette | crease'); ax[2].axis('off')
    ax[3].imshow(img); ax[3].imshow(img_edges * 255, cmap='autumn', alpha=.6)
    ax[3].set_title('image-side LSD edges'); ax[3].axis('off')
    plt.tight_layout(); plt.savefig('idea-stage/figures/e24_edges.png', dpi=130, bbox_inches='tight')
    out = dict(sil_px=int(sil.sum()), crease_px=int(crease.sum()), union_px=int(both.sum()),
               identity_acc=acc, dist=np.round(D, 2).tolist(),
               note='mask for the cloud side uses the GT projection (evaluation only)')
    print(json.dumps(out, indent=1))
    json.dump(out, open('experiments/freereg_elemgraph/e24_edges.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
