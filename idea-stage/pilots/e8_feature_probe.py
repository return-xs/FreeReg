"""E8 probe: are frozen-matcher INTERMEDIATE features usable as structural
descriptors for image <-> cloud structural anchors?

Inputs: the RGB photo and the cloud rendered at the GT pose as a normalized
grayscale depth image (the same cross-modal input MatchAnything was trained on).
We do NOT use MatchAnything's output correspondences; we only take its
intermediate feature maps (feats_x1 / feats_x2 / feats_c) and ask:

  for each image structural edge pixel that has an oracle cloud counterpart
  (cloud edge point whose GT projection is within 3 px), does the nearest
  neighbour in feature space land within 10 px of the truth?

Run with the return-unicorrn env and the usual MatchAnything PYTHONPATH.
"""
import json
import sys

import numpy as np
import torch
from scipy.spatial import cKDTree

sys.path.insert(0, 'idea-stage/pilots')
from experiments.freereg_matchanything.extract import MatchAnything, render_depth  # noqa: E402
from cn_crossmodal_pilot import render_depth as render_cloud_depth  # noqa: E402


def sample_feats(feat, uv, H, W):
    """feat: (C,Hf,Wf) tensor; uv: (N,2) pixel coords in the ORIGINAL image."""
    gx = (uv[:, 0] + 0.5) / W * 2 - 1
    gy = (uv[:, 1] + 0.5) / H * 2 - 1
    grid = torch.from_numpy(np.stack([gx, gy], 1)).float()[None, None].to(feat.device)
    out = torch.nn.functional.grid_sample(feat[None], grid, align_corners=False,
                                          mode='bilinear')
    return out[0, :, 0, :].T          # (N,C)


def l2(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)


def probe(pi, stage='feats_x1', n_src=1200):
    d = np.load(f'idea-stage/pilots/e5v4/{pi}.npz', allow_pickle=True)
    img = d['image']; cloud = d['cloud']; K = d['K']; T = d['T']
    H, W = img.shape[:2]
    e_img = d['edge_img']; edge = d['cloud_edge']
    # target = rendered cloud depth (grayscale), same as the matcher's training input
    dr = render_cloud_depth(cloud, K, T, H, W, splat=2)
    valid = np.isfinite(dr)
    lo, hi = np.percentile(dr[valid], [2, 98])
    tgt = np.clip((np.where(valid, dr, hi) - lo) / (hi - lo + 1e-6), 0, 1) * 255
    tgt = np.stack([tgt] * 3, -1).astype(np.uint8)
    src = img
    # grayscale 1-channel, H/W must be divisible by 32
    g0 = torch.from_numpy(np.array(src.mean(2)))[None, None].float().cuda() / 255.
    g1 = torch.from_numpy(np.array(tgt.mean(2)))[None, None].float().cuda() / 255.
    model = MatchAnything(dict(model_name='matchanything_eloftr',
                               img_resize=832, match_threshold=0.001))
    net = model.net; net.eval()
    with torch.no_grad():
        ret = net.backbone(torch.cat([g0, g1], 0))
        if stage == 'coarse_refined':
            c0, c1 = ret['feats_c'].split(1)
            c0, c1 = net.loftr_coarse(c0, c1, None, None)
            f0, f1 = c0, c1
        else:
            f0, f1 = ret[stage].split(1)
    # target anchor points: cloud edge points projected at GT
    Xe = cloud[edge]
    Y = Xe @ T[:3, :3].T + T[:3, 3]
    z = Y[:, 2]
    u = K[0, 0] * Y[:, 0] / z + K[0, 2]
    v = K[1, 1] * Y[:, 1] / z + K[1, 2]
    ok = (z > 0.1) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    tuv = np.stack([u[ok], v[ok]], 1)
    # oracle pairs: source edge pixels with a target point within 3 px
    ys, xs = np.nonzero(e_img)
    suv = np.stack([xs, ys], 1).astype(float)
    tree = cKDTree(tuv)
    dd, ii = tree.query(suv, k=1)
    good = dd <= 3
    suv, ii = suv[good], ii[good]
    if len(suv) > n_src:
        sel = np.random.default_rng(0).choice(len(suv), n_src, replace=False)
        suv, ii = suv[sel], ii[sel]
    with torch.no_grad():
        F0 = sample_feats(f0[0], suv, H, W).cpu().numpy()
        F1 = sample_feats(f1[0], tuv, H, W).cpu().numpy()
    F0, F1 = l2(F0), l2(F1)
    sim = F0 @ F1.T
    nn = sim.argmax(1)
    # correctness: matched target point within 10 px of the source pixel
    dist = np.linalg.norm(tuv[nn] - suv, axis=1)
    acc10 = float(np.mean(dist <= 10))
    # intensity baseline: raw grayscale patch mean / pixel value
    i0 = src.mean(2)[suv[:, 1].astype(int), suv[:, 0].astype(int)]
    i1 = tgt.mean(2)[tuv[:, 1].astype(int), tuv[:, 0].astype(int)]
    nn_i = np.abs(i0[:, None] - i1[None, :]).argmin(1)
    acc_i = float(np.mean(np.linalg.norm(tuv[nn_i] - suv, axis=1) <= 10))
    return dict(pair=pi, stage=stage, n_src=int(len(suv)), n_tgt=int(len(tuv)),
                acc10=acc10, intensity_acc10=acc_i,
                chance10=float(len(tuv) and np.mean(
                    np.linalg.norm(tuv[None, ::max(1, len(tuv) // 200)] - suv[:, None], axis=2) <= 10)))


if __name__ == '__main__':
    pi = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    rows = []
    for st in ('feats_x1', 'feats_x2', 'feats_c', 'coarse_refined'):
        r = probe(pi, st)
        rows.append(r); print(json.dumps(r), flush=True)
    json.dump(rows, open(f'idea-stage/pilots/e8_probe_pair{pi}.json', 'w'), indent=2)
