"""E6: is the structural edge score a usable pose verifier?

For each pair, render the cloud at the GT pose and at perturbed poses (yaw and
translation), then compute two training-free scores:
  - edge alignment: fraction of projected cloud edges within 5 px of an image edge;
  - depth-relation agreement: sign agreement of the two-sided depth contrast.
Report score vs perturbation and the AUC of "GT vs perturbed".
"""
import json
import sys

import cv2
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, 'idea-stage/pilots')
import cn_crossmodal_pilot as P  # noqa: E402
from e5_artifacts import edge_map, side_contrast  # noqa: E402


def scores(cloud, K, T, img, da3f, H, W, e_img, ep_tree):
    dr = P.render_depth(cloud, K, T, H, W, splat=2)
    mask = (~np.isfinite(dr)).astype(np.uint8) * 255
    d8 = np.where(np.isfinite(dr), dr, 0).astype(np.float32)
    din = cv2.inpaint(d8, mask, 3, cv2.INPAINT_NS)
    e_cl = edge_map(np.clip(din / din.max() * 255, 0, 255))
    ys, xs = np.nonzero(e_cl)
    if len(xs) < 20:
        return None
    z = din[ys, xs]
    Xc = np.stack([(xs - K[0, 2]) / K[0, 0] * z,
                   (ys - K[1, 2]) / K[1, 1] * z, z], 1)
    Xw = (Xc - T[:3, 3]) @ T[:3, :3]
    Yc = Xw @ T[:3, :3].T + T[:3, 3]
    ok = Yc[:, 2] > 0
    u = K[0, 0] * Yc[:, 0] / Yc[:, 2] + K[0, 2]
    v = K[1, 1] * Yc[:, 1] / Yc[:, 2] + K[1, 2]
    ok &= (u >= 0) & (u < W) & (v >= 0) & (v < H)
    if ok.sum() < 20:
        return None
    d, _ = ep_tree.query(np.stack([u[ok], v[ok]], 1), k=1)
    align5 = float(np.mean(d <= 5))
    a_c, b_c = side_contrast(din, ys, xs)
    a_i, b_i = side_contrast(da3f, np.clip(np.round(v).astype(int), 0, H - 1),
                             np.clip(np.round(u).astype(int), 0, W - 1))
    lc = np.log(np.maximum(a_c, 1e-6) / np.maximum(b_c, 1e-6))
    li = np.log(np.maximum(a_i, 1e-6) / np.maximum(b_i, 1e-6))
    good = ok & ok  # all projected
    rel = float(np.mean(np.sign(lc[good]) == np.sign(li[good]))) if good.any() else 0.0
    return align5, rel, int(ok.sum())


def main():
    pairs = json.load(open('idea-stage/pilots/hard7_pairs.json'))
    rows = []
    for pi, p in enumerate(pairs):
        img, K, cloud, T = P.load_pair(p)
        H, W = img.shape[:2]
        da3 = np.load(f'idea-stage/pilots/da3_depth/{pi}.npy')
        da3f = np.where(np.isfinite(da3), da3, np.nanmax(da3))
        e_img = edge_map(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)) | \
            edge_map(np.clip(da3f / da3f.max() * 255, 0, 255))
        ep = np.stack(np.nonzero(e_img)[::-1], 1)
        if len(ep) < 50:
            continue
        tree = cKDTree(ep)
        base = scores(cloud, K, T, img, da3f, H, W, e_img, tree)
        if base is None:
            continue
        out = [dict(kind='gt', yaw=0.0, shift=0.0, align=base[0], rel=base[1])]
        up = P.gravity(cloud, T)
        for yaw in (2, 5, 10, 20):
            R = P.rot_up(up, yaw) @ T[:3, :3]
            Tc = np.eye(4); Tc[:3, :3] = R; Tc[:3, 3] = T[:3, 3]
            s = scores(cloud, K, Tc, img, da3f, H, W, e_img, tree)
            if s:
                out.append(dict(kind='yaw', yaw=float(yaw), shift=0.0,
                                align=s[0], rel=s[1]))
        for sh in (0.1, 0.25, 0.5):
            for ax in range(3):
                Tc = T.copy(); Tc[ax, 3] += sh
                s = scores(cloud, K, Tc, img, da3f, H, W, e_img, tree)
                if s:
                    out.append(dict(kind=f't{ax}', yaw=0.0, shift=float(sh),
                                    align=s[0], rel=s[1]))
        rows.append(dict(pair=pi, scores=out))
        print(json.dumps(dict(pair=pi, gt=out[0],
                              worst_yaw=out[4] if len(out) > 4 else None,
                              worst_shift=out[-1] if len(out) > 4 else None)),
              flush=True)
    json.dump(rows, open('idea-stage/pilots/e6_verify.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
