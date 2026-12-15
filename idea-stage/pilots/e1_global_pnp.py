"""E1: GT-render global PnP upper bound (Codex's decisive experiment).

For each hard pair, render the cloud at the GT pose as a grayscale image, take
frozen ControlNet features for the photo and the render, and match globally at
the 1x feature grid (32x44) with mutual top-1. Each render cell carries the 3D
point that projects there, so a match gives a 3D-2D correspondence directly.
Then PnP/RANSAC, and one local refinement at 2x around the *estimated* pose.

No GT is used to choose the window or the correspondences; GT only scores.

Pass bars (Codex):
  - inlier rate at 8 px >= 20% and >= 20 inliers;
  - >= 80% of pairs reach median reprojection <= 15 px after PnP;
  - >= 70% reach < 5 px after one refinement.
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, 'idea-stage/pilots')
import cn_crossmodal_pilot as P  # noqa: E402


def cell_points(cloud, K, T, H, W, HF, WF):
    """Front-most cloud point per feature cell, both images."""
    Y = cloud @ T[:3, :3].T + T[:3, 3]
    z = Y[:, 2]
    ok = z > 0.1
    u = K[0, 0] * Y[:, 0] / np.maximum(z, 1e-6) + K[0, 2]
    v = K[1, 1] * Y[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
    cu = np.clip((u / W * WF).astype(int), 0, WF - 1)
    cv = np.clip((v / H * HF).astype(int), 0, HF - 1)
    ok &= (u >= 0) & (u < W) & (v >= 0) & (v < H)
    cell = cv * WF + cu
    best = np.full(HF * WF, np.inf)
    idx = np.full(HF * WF, -1, int)
    for i in np.nonzero(ok)[0]:
        c = cell[i]
        if z[i] < best[c]:
            best[c] = z[i]
            idx[c] = i
    return idx


def main():
    pairs = json.load(open('idea-stage/pilots/hard7_pairs.json'))
    import yaml
    cfg = yaml.safe_load(open('config/3dmatch.yaml'))['feat']['cn']
    ext = P.control_extractor(load_model=True, seed=cfg['seed'], t=cfg['step'],
                              basic=cfg['ckpts']['basic'],
                              yaml=cfg['ckpts']['yaml'],
                              sd_ckpt=cfg['ckpts']['sd_ckpt'],
                              cn_ckpt=cfg['ckpts']['cn_ckpt'],
                              prompt=cfg['prompt'])
    rows = []
    outdir = 'idea-stage/pilots/e1_global_pnp'
    os.makedirs(outdir, exist_ok=True)
    for pi, p in enumerate(pairs):
        img, K, cloud, T = P.load_pair(p)
        H, W = img.shape[:2]
        img_path = f'{P.ROOT}/{p["ds"]}/data/{p["scene"]}/{p["image"]}'
        depth = P.render_depth(cloud, K, T, H, W)
        gray = P.depth_to_gray(depth)
        gp = f'{outdir}/render_{pi}.png'
        Image.fromarray(gray).save(gp)
        fr, fg = P.feats_from(ext, img_path, None, mode='gray', gray_path=gp)
        fs, ft = ext.capturer.merge_feat(fr, fg, cfg['check_layers'],
                                         pca_dim=cfg['pca_dim'])
        HF, WF = fs.shape[1], fs.shape[2]
        fsn = F.normalize(fs, dim=0).reshape(fs.shape[0], -1)
        ftn = F.normalize(ft, dim=0).reshape(ft.shape[0], -1)
        S = fsn.t() @ ftn                    # (H*W) x (H*W)
        src_idx = cell_points(cloud, K, T, H, W, HF, WF)
        dst_idx = src_idx.copy()             # same cloud, same cells (GT render)
        # mutual top-1
        best_dst = S.argmax(1)
        best_src = S.argmax(0)
        corr = []
        for s in range(len(best_dst)):
            d = int(best_dst[s])
            if best_src[d] == s and src_idx[s] >= 0 and dst_idx[d] >= 0:
                sv, su = divmod(s, WF)
                dv, du = divmod(d, WF)
                corr.append((cloud[dst_idx[d]], (su + 0.5) * W / WF,
                             (sv + 0.5) * H / HF,
                             (du + 0.5) * W / WF, (dv + 0.5) * H / HF))
        if len(corr) < 10:
            rows.append(dict(pair=pi, n_corr=len(corr), error='too few'))
            print(rows[-1], flush=True)
            continue
        X = np.stack([c[0] for c in corr]).astype(np.float64)
        uv = np.array([[c[1], c[2]] for c in corr], np.float64)
        uv_render = np.array([[c[3], c[4]] for c in corr], np.float64)
        # GT pixel of each 3D point
        Yg = X @ T[:3, :3].T + T[:3, 3]
        ugt = K[0, 0] * Yg[:, 0] / Yg[:, 2] + K[0, 2]
        vgt = K[1, 1] * Yg[:, 1] / Yg[:, 2] + K[1, 2]
        d0 = np.hypot(uv[:, 0] - ugt, uv[:, 1] - vgt)
        import cv2
        okp, rvec, tvec, inl = cv2.solvePnPRansac(
            X, uv, K, None, flags=cv2.SOLVEPNP_EPNP, reprojectionError=10.0,
            iterationsCount=2000, confidence=0.999)
        if not okp or rvec is None:
            rows.append(dict(pair=pi, n_corr=len(corr), pnp=False))
            print(rows[-1], flush=True)
            continue
        R, _ = cv2.Rodrigues(rvec)
        re = np.rad2deg(np.arccos(np.clip((np.trace(R.T @ T[:3, :3]) - 1) / 2, -1, 1)))
        te = float(np.linalg.norm(tvec.ravel() - T[:3, 3]))
        proj, _ = cv2.projectPoints(X, rvec, tvec, K, None)
        perr = np.linalg.norm(proj.reshape(-1, 2) - uv, axis=1)
        inl = inl.ravel() if inl is not None else np.array([], int)
        rows.append(dict(pair=pi, n_corr=len(corr),
                         inlier=int(len(inl)),
                         inlier_rate=float(len(inl)) / len(corr),
                         med_reproj=float(np.median(perr)),
                         rre=float(re), rte=te,
                         corr_err_med=float(np.median(d0)),
                         corr_err_lt8=int((d0 < 8).sum()),
                         corr_err_lt8_rate=float((d0 < 8).mean())))
        print(json.dumps(rows[-1]), flush=True)
        np.save(f'{outdir}/corr_{pi}.npy', np.array([c[:5] for c in corr])[:0])
    json.dump(rows, open(f'{outdir}/e1.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
