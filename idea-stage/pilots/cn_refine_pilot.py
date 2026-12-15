"""Refinement test: correlation volume + soft-argmax on upsampled features.

The coarse pilot showed that ControlNet features give a usable yaw score but
localize poorly at the 32x44 feature grid (median 29-73 px). A VGGT-style
transformer would refine correspondences inside a local window. This script
tests the cheapest version of that refinement, training-free:

  - upsample the merged features to 2x (64x88);
  - for each sampled photo point, take a local correlation window (+-6 cells)
    around the GT location;
  - soft-argmax over the window -> sub-cell correspondence;
  - report pixel error before (global argmax at 1x) and after (local at 2x).
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, 'idea-stage/pilots')
import cn_crossmodal_pilot as P  # noqa: E402


def merge_up(feats, layers, pca_dim, size):
    fs, ft = None, None
    return fs, ft


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pair', type=int, default=0)
    ap.add_argument('--out', default='idea-stage/pilots/cn_crossmodal')
    ap.add_argument('--coyaw', type=float, default=0.0)
    args = ap.parse_args()
    p = json.load(open('idea-stage/pilots/hard7_pairs.json'))[args.pair]
    img, K, cloud, T = P.load_pair(p)
    H, W = img.shape[:2]
    up = P.gravity(cloud, T)
    import yaml
    cfg = yaml.safe_load(open('config/3dmatch.yaml'))['feat']['cn']
    ext = P.control_extractor(load_model=True, seed=cfg['seed'], t=cfg['step'],
                              basic=cfg['ckpts']['basic'],
                              yaml=cfg['ckpts']['yaml'],
                              sd_ckpt=cfg['ckpts']['sd_ckpt'],
                              cn_ckpt=cfg['ckpts']['cn_ckpt'],
                              prompt=cfg['prompt'])
    img_path = f'{P.ROOT}/{p["ds"]}/data/{p["scene"]}/{p["image"]}'
    Rc = P.rot_up(up, args.coyaw) @ T[:3, :3]
    Tc = np.eye(4); Tc[:3, :3] = Rc; Tc[:3, 3] = T[:3, 3]
    depth = P.render_depth(cloud, K, Tc, H, W)
    gray = P.depth_to_gray(depth)
    gpath = f'{args.out}/render_{args.pair}_{int(args.coyaw)}.png'
    os.makedirs(args.out, exist_ok=True)
    from PIL import Image
    Image.fromarray(gray).save(gpath)
    fr, fg = P.feats_from(ext, img_path, None, mode='gray', gray_path=gpath)
    fs, ft = ext.capturer.merge_feat(fr, fg, cfg['check_layers'],
                                     pca_dim=cfg['pca_dim'])
    # upsample 2x, normalise
    fs2 = F.normalize(F.interpolate(fs[None], scale_factor=2, mode='bilinear',
                                    align_corners=False)[0], dim=0)
    ft2 = F.normalize(F.interpolate(ft[None], scale_factor=2, mode='bilinear',
                                    align_corners=False)[0], dim=0)
    HF, WF = fs2.shape[1], fs2.shape[2]
    fs2 = fs2.reshape(fs2.shape[0], -1).t()
    ft2 = ft2.reshape(ft2.shape[0], -1).t()
    # GT correspondence (for scoring) and COARSE prediction (window centre)
    Y = cloud @ T[:3, :3].T + T[:3, 3]
    z = Y[:, 2]
    uu = K[0, 0] * Y[:, 0] / z + K[0, 2]
    vv = K[1, 1] * Y[:, 1] / z + K[1, 2]
    Yc = cloud @ Rc.T + Tc[:3, 3]
    zc = Yc[:, 2]
    uc = K[0, 0] * Yc[:, 0] / zc + K[0, 2]
    vc = K[1, 1] * Yc[:, 1] / zc + K[1, 2]
    ok = (z > 0.1) & (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
    ids = np.nonzero(ok)[0]
    rng = np.random.default_rng(0)
    if len(ids) > 200:
        ids = rng.choice(ids, 200, replace=False)
    gu = np.clip(np.round(uu[ids] / W * (WF - 1)).astype(int), 0, WF - 1)
    gv = np.clip(np.round(vv[ids] / H * (HF - 1)).astype(int), 0, HF - 1)
    src = gv * WF + gu
    # window centre = coarse-pose projection (not GT)
    cu = np.clip(np.round(uc[ids] / W * (WF - 1)).astype(int), 0, WF - 1)
    cv = np.clip(np.round(vc[ids] / H * (HF - 1)).astype(int), 0, HF - 1)
    coarse_err = np.hypot((cu - gu) * (W / WF), (cv - gv) * (H / HF))
    print(json.dumps({'coarse_yaw': args.coyaw,
                      'coarse_med_px': float(np.median(coarse_err)),
                      'coarse_lt15': int((coarse_err < 15).sum()),
                      'coarse_lt30': int((coarse_err < 30).sum())}), flush=True)
    rows = []
    for win in (2, 4, 6, 8):
        errs, confs = [], []
        for q in range(len(src)):
            sim = fs2[src[q]] @ ft2.t()
            sim = sim.reshape(HF, WF)
            v0, u0 = cv[q], cu[q]
            lo_v, hi_v = max(0, v0 - win), min(HF, v0 + win + 1)
            lo_u, hi_u = max(0, u0 - win), min(WF, u0 + win + 1)
            w = sim[lo_v:hi_v, lo_u:hi_u]
            if hasattr(w, 'detach'):
                w = w.detach().cpu().numpy()
            w = w - w.max()
            p_w = torch.softmax(torch.from_numpy(w.ravel() * 20.0), 0).numpy()
            p_w = p_w.reshape(w.shape)
            ys = np.arange(lo_v, hi_v)
            xs = np.arange(lo_u, hi_u)
            ev = (p_w.sum(1) * ys).sum()
            eu = (p_w.sum(0) * xs).sum()
            err = np.hypot((eu - gu[q]) * (W / WF), (ev - gv[q]) * (H / HF))
            errs.append(err)
            confs.append(float(w.max()))
        errs = np.array(errs)
        rows.append(dict(win=win, coyaw=args.coyaw, med_px=float(np.median(errs)),
                         p90_px=float(np.percentile(errs, 90)),
                         lt5=int((errs < 5).sum()), lt10=int((errs < 10).sum()),
                         n=len(errs),
                         mean_conf=float(np.mean(confs))))
        print(json.dumps(rows[-1]), flush=True)
    json.dump(rows, open(f'{args.out}/refine_{args.pair}.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
