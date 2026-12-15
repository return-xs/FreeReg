"""E30: clean structural visualization, restricted to the ELEMENT quads.

E29 drew all 98 LSD segments (texture fragments included) and restricted the
cloud to DBSCAN object masks (which missed one bin).  Here both sides are
restricted to the 5 annotated element quads:
  image : LSD segments whose midpoint lies within 20 px of an element quad
  cloud : silhouettes + creases within the union of the element quads (dilated)
"""
import json
import sys

import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
import experiments.freereg_elemgraph.e14_nodes as N  # noqa: E402
import experiments.freereg_elemgraph.e22b_dense as DB  # noqa: E402
import experiments.freereg_sparse_match.e13_elements as E13  # noqa: E402
import experiments.freereg_sparse_match.diag_planes_depth as dpd  # noqa: E402
import cv2  # noqa: E402


def element_mask(H, W, P2, pad=40):
    m = np.zeros((H, W), np.uint8)
    for code, e in N.ELEMENTS.items():
        if e['type'] != 'quad':
            continue
        Q = P2[e['img']]
        if len(Q) == 3:
            Q = np.vstack([Q, Q[1] + Q[2] - Q[0]])
        # OUTLINE only (not the filled interior): interior texture was what made
        # the image side look like a pile of fragments
        cv2.polylines(m, [Q.astype(np.int32)], True, 255, 2 * pad + 1)
    return m


def cloud_struct(cloud, K, H, W, near):
    d = DB.dense_depth_selfview(cloud, K, H, W).astype(np.float32)
    v = np.isfinite(d)
    e = np.zeros((H, W), np.uint8)
    dh = np.zeros_like(d); dv = np.zeros_like(d)
    dh[:, :-1] = np.abs(d[:, 1:] - d[:, :-1]); dv[:-1, :] = np.abs(d[1:, :] - d[:-1, :])
    j = np.maximum(dh, dv); j[~v] = 0
    e[((j > np.maximum(0.05, 0.04 * np.nan_to_num(d))) & v)] = 255
    e = cv2.morphologyEx(e, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    pls = []
    for n, dd, c in dpd.ransac_planes(cloud, 0.02, 300, 600, 8)[:6]:
        P = cloud[np.abs(cloud @ n + dd) < 0.02]
        if len(P) >= 150:
            pls.append((n, dd, P))
    for i in range(len(pls)):
        for k in range(i + 1, len(pls)):
            n1, d1, P1 = pls[i]; n2, d2, P2_ = pls[k]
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
            t1 = (P1 - x0) @ u; t2 = (P2_ - x0) @ u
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
    e[near == 0] = 0
    return e


def main():
    img, cloud, K, T = N.load_pair(0)
    H, W = img.shape[:2]
    P2 = N.ann_image()
    near = element_mask(H, W, P2)
    ec = cloud_struct(cloud, K, H, W, near)
    segs = E13.merge_segments(E13.lsd_multichannel(img))
    ys, xs = np.nonzero(near > 0)
    keep = []
    for s in segs:
        L = float(np.hypot(s[2] - s[0], s[3] - s[1]))
        if L < 25:
            continue
        mx, my = (s[0] + s[2]) / 2, (s[1] + s[3]) / 2
        if 0 <= int(my) < H and 0 <= int(mx) < W and near[int(my), int(mx)] > 0:
            keep.append(s)
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.2))
    ax[0].imshow(img)
    for s in keep:
        ax[0].plot([s[0], s[2]], [s[1], s[3]], '-', color='#f59e0b', lw=1.6)
    for code, e in N.ELEMENTS.items():
        if e['type'] != 'quad': continue
        Q = P2[e['img']]
        if len(Q) == 3: Q = np.vstack([Q, Q[1] + Q[2] - Q[0]])
        ax[0].plot(np.r_[Q[:,0], Q[0,0]], np.r_[Q[:,1], Q[0,1]], '-', color='#22d3ee', lw=2)
        ax[0].text(Q[:,0].mean(), Q[:,1].mean(), code, color='white', fontsize=10, ha='center',
                   bbox=dict(fc='black', alpha=.55, ec='none'))
    ax[0].set_title('image: LSD segments near elements (%d/%d) + element quads' % (len(keep), len(segs)))
    ax[0].axis('off')
    ax[1].imshow(ec, cmap='gray'); ax[1].set_title('cloud: silhouettes + creases within elements (%d px)' % int((ec > 0).sum())); ax[1].axis('off')
    ax[2].imshow(img)
    for s in keep: ax[2].plot([s[0], s[2]], [s[1], s[3]], '-', color='#f59e0b', lw=1.4)
    ax[2].imshow(ec, cmap='cool', alpha=.85)
    ax[2].set_title('both, inside the elements'); ax[2].axis('off')
    plt.tight_layout(); plt.savefig('idea-stage/figures/e30_clean.png', dpi=130, bbox_inches='tight')
    out = dict(image_segments_kept=len(keep), image_segments_total=len(segs), cloud_px=int((ec > 0).sum()))
    print(json.dumps(out)); json.dump(out, open('experiments/freereg_elemgraph/e30_clean.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
