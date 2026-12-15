"""E22: render the cloud from ITS OWN depth-camera plane (no GT pose).

The cloud already lives in the depth camera frame; projecting it with the RGB
intrinsics (same rig) gives the cloud's native 2D view.  The normal map rendered
there is pose-free and is the natural place to run the SAME edge pipeline we run
on the RGB image -- which is what would remove the oracle projection from the
cloud-side element extraction.
"""
import json
import sys

import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
import experiments.freereg_elemgraph.e14_nodes as N  # noqa: E402
import experiments.freereg_elemgraph.e17e_normal as NF  # noqa: E402
import cv2  # noqa: E402
from scipy.spatial import cKDTree


def render_selfview(cloud, K, H, W, k=16):
    x, y, z = cloud[:, 0], cloud[:, 1], cloud[:, 2]
    ok = z > 0.1
    u = np.round(K[0, 0] * x / z + K[0, 2]).astype(int)
    v = np.round(K[1, 1] * y / z + K[1, 2]).astype(int)
    ok &= (u >= 0) & (u < W) & (v >= 0) & (v < H)
    P = cloud[ok]
    u, v = u[ok], v[ok]
    # z-buffer
    depth = np.full((H, W), np.inf, np.float32)
    np.minimum.at(depth.reshape(-1), v * W + u, P[:, 2].astype(np.float32))
    depth[~np.isfinite(depth)] = np.nan
    # normals from local PCA, then z-buffered into the normal image
    tree = cKDTree(P)
    _, idx = tree.query(P, k=min(k, len(P)))
    nrm = np.zeros((H, W, 3), np.float32)
    best = np.full((H, W), np.inf, np.float32)
    for i in range(len(P)):
        nb = P[idx[i]]
        c = nb.mean(0)
        _, _, vt = np.linalg.svd(nb - c, full_matrices=False)
        n = vt[-1]
        if n @ (-P[i]) < 0:
            n = -n
        ui, vi = u[i], v[i]
        if P[i, 2] <= best[vi, ui]:
            best[vi, ui] = P[i, 2]
            nrm[vi, ui] = n
    m = (nrm.sum(2) == 0).astype(np.uint8)
    nimg = ((nrm + 1) * 127.5).clip(0, 255).astype(np.uint8)
    if m.any():
        nimg = cv2.inpaint(nimg, m, 3, cv2.INPAINT_NS)
    return depth, nimg


def main():
    img, cloud, K, T = N.load_pair(0)
    H, W = img.shape[:2]
    depth, nimg = render_selfview(cloud, K, H, W)
    da3 = np.load('idea-stage/pilots/da3_depth/0.npy').astype(float)
    NI = NF.normals_from_depth(da3)
    # edge maps on the two normal maps (same Canny settings)
    def edges(x):
        g = cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)
        return cv2.Canny(cv2.GaussianBlur(g, (3, 3), 0), 40, 120)
    e_self, e_img = edges(nimg), edges(NI)
    cv2.imwrite('experiments/freereg_elemgraph/_tmp/selfview_nrm.png', cv2.cvtColor(nimg, cv2.COLOR_RGB2BGR))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(13, 8))
    ax[0, 0].imshow(img); ax[0, 0].set_title('RGB'); ax[0, 0].axis('off')
    ax[0, 1].imshow(nimg); ax[0, 1].set_title('cloud self-view normal map (pose-free)'); ax[0, 1].axis('off')
    ax[1, 0].imshow(NI); ax[1, 0].set_title('image normals (DA3)'); ax[1, 0].axis('off')
    ax[1, 1].imshow(e_self, cmap='gray'); ax[1, 1].set_title('edges on cloud self-view normals'); ax[1, 1].axis('off')
    plt.tight_layout(); plt.savefig('idea-stage/figures/e22_selfview.png', dpi=130, bbox_inches='tight')
    out = dict(edge_px_self=int(e_self.sum()), edge_px_image=int(e_img.sum()),
               coverage_self=round(float(np.mean(np.isfinite(depth))), 3))
    print(json.dumps(out))
    json.dump(out, open('experiments/freereg_elemgraph/e22_selfview.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
