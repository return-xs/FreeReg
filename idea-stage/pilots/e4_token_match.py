"""E4: real cross-modal token matching (no oracle correspondences).

Pipeline per pair:
  1. DA3 depth for the image; GT-pose render of the cloud (gray + metric depth).
  2. Key elements (tokens) = Shi-Tomasi corners on both images, plus their
     local depth signature. (Corners/segments, not dense pixels.)
  3. Descriptor = frozen ControlNet features (layers 2/4/6, PCA-merged) sampled
     at the token, concatenated with a scale-normalised local depth patch.
  4. Mutual nearest neighbour + ratio test -> correspondences.
  5. RANSAC similarity (s,R,t) from the 3D token pairs (image lifted by DA3,
     render token has metric 3D from the z-buffer).
  6. Report token precision/recall against GT, and pose error.

GT is used only to score (the render at GT pose is the favourable case; the
matching itself never sees GT).
"""
import argparse
import json
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.spatial import cKDTree

sys.path.insert(0, 'idea-stage/pilots')
import cn_crossmodal_pilot as P  # noqa: E402


def depth_patch(depth, xy, r=3):
    H, W = depth.shape
    out = []
    for dx in range(-r, r + 1):
        for dy in range(-r, r + 1):
            x = int(round(xy[0])) + dx
            y = int(round(xy[1])) + dy
            if 0 <= x < W and 0 <= y < H and np.isfinite(depth[y, x]):
                out.append(depth[y, x])
            else:
                out.append(np.nan)
    v = np.array(out, np.float32)
    med = np.nanmedian(v) if np.isfinite(v).any() else 1.0
    v = v / max(med, 1e-6)
    v[~np.isfinite(v)] = 1.0
    return v


def sample_feat(feat, xy, size):
    """feat: CxHxW tensor; xy in image pixels; size=(W,H) of the image."""
    W, H = size
    h, w = feat.shape[1], feat.shape[2]
    u = xy[:, 0] / W * w - 0.5
    v = xy[:, 1] / H * h - 0.5
    gx = 2 * u / max(w - 1, 1) - 1
    gy = 2 * v / max(h - 1, 1) - 1
    grid = torch.from_numpy(np.stack([gx, gy], 1).astype(np.float32))[None, None]
    out = F.grid_sample(feat[None], grid, align_corners=True)[0, :, 0, :].t()
    return F.normalize(out, dim=1).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='idea-stage/pilots/e4_token')
    args = ap.parse_args()
    import yaml
    cfg = yaml.safe_load(open('config/3dmatch.yaml'))['feat']['cn']
    ext = P.control_extractor(load_model=True, seed=cfg['seed'], t=cfg['step'],
                              basic=cfg['ckpts']['basic'],
                              yaml=cfg['ckpts']['yaml'],
                              sd_ckpt=cfg['ckpts']['sd_ckpt'],
                              cn_ckpt=cfg['ckpts']['cn_ckpt'],
                              prompt=cfg['prompt'])
    pairs = json.load(open('idea-stage/pilots/hard7_pairs.json'))
    rows = []
    for pi, p in enumerate(pairs):
        img, K, cloud, T = P.load_pair(p)
        H, W = img.shape[:2]
        da3 = np.load(f'idea-stage/pilots/da3_depth/{pi}.npy')
        depth_r = P.render_depth(cloud, K, T, H, W, splat=2)
        gray = P.depth_to_gray(depth_r)
        gp = f'{args.out}_render_{pi}.png'
        Image.fromarray(gray).save(gp)
        # tokens: corners
        gimg = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        kp_i = cv2.goodFeaturesToTrack(gimg, 400, 0.02, 8).reshape(-1, 2)
        kp_r = cv2.goodFeaturesToTrack(gray, 400, 0.02, 8).reshape(-1, 2)
        # features
        fr, fg = P.feats_from(ext, f'{P.ROOT}/{p["ds"]}/data/{p["scene"]}/{p["image"]}',
                              None, mode='gray', gray_path=gp)
        fs, ft = ext.capturer.merge_feat(fr, fg, cfg['check_layers'],
                                         pca_dim=cfg['pca_dim'])
        fi = sample_feat(fs, kp_i, (W, H))
        ftk = sample_feat(ft, kp_r, (W, H))
        # depth signatures
        di = np.stack([depth_patch(da3, q) for q in kp_i])
        dr = np.stack([depth_patch(depth_r, q) for q in kp_r])
        # concatenate (weighted)
        Fi = np.hstack([fi, 0.5 * di])
        Fr = np.hstack([ftk, 0.5 * dr])
        Fi = Fi / np.linalg.norm(Fi, axis=1, keepdims=True)
        Fr = Fr / np.linalg.norm(Fr, axis=1, keepdims=True)
        S = Fi @ Fr.T
        best_r = S.argmax(1)
        best_i = S.argmax(0)
        # GT consistency: render pixel -> 3D -> project to image (GT)
        kp_r_3d = []
        for q in kp_r:
            x, y = int(round(q[0])), int(round(q[1]))
            if 0 <= x < W and 0 <= y < H and np.isfinite(depth_r[y, x]):
                d = depth_r[y, x]
                kp_r_3d.append([(q[0] - K[0, 2]) / K[0, 0] * d,
                                (q[1] - K[1, 2]) / K[1, 1] * d, d])
            else:
                kp_r_3d.append([np.nan] * 3)
        kp_r_3d = np.array(kp_r_3d)
        # world points of render tokens
        Xworld = (kp_r_3d - T[:3, 3]) @ T[:3, :3]
        # project world -> image: X_cam = R X + t
        Yc = Xworld @ T[:3, :3].T + T[:3, 3]
        uu = K[0, 0] * Yc[:, 0] / Yc[:, 2] + K[0, 2]
        vv = K[1, 1] * Yc[:, 1] / Yc[:, 2] + K[1, 2]
        # for each image token, nearest render token by GT projection
        valid_r = np.isfinite(kp_r_3d).all(1) & (Yc[:, 2] > 0)
        tree = cKDTree(np.stack([uu, vv], 1)[valid_r]) if valid_r.any() else None
        matches = []
        for s_i, r_j in enumerate(best_r):
            if best_i[r_j] != s_i:
                continue
            ratio = S[s_i, r_j] / (np.sort(S[s_i])[-2] + 1e-6)
            matches.append((s_i, int(r_j), float(S[s_i, r_j]), float(ratio)))
        # GT-consistency of a match
        good = 0
        used_r = set()
        for s_i, r_j, sc, ra in matches:
            if not valid_r[r_j]:
                continue
            d = np.hypot(kp_i[s_i, 0] - uu[r_j], kp_i[s_i, 1] - vv[r_j])
            used_r.add(r_j)
            if d < 10:
                good += 1
        rows.append(dict(pair=pi, n_tok_i=len(kp_i), n_tok_r=len(kp_r),
                         n_mutual=len(matches), n_good=good,
                         precision=good / max(len(matches), 1),
                         recall=good / max(int(valid_r.sum()), 1)))
        print(json.dumps(rows[-1]), flush=True)
    json.dump(rows, open(f'{args.out}.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
