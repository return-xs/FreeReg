"""P6: normal-map structural correspondence pilot (DINOv2, no training, no GT).

Source normal image : Zoe depth -> normals (RGB).
Target normal image : target native depth -> normals (RGB).
Match              : DINOv2 ViT-B/14 patch tokens, mutual nearest neighbour.
Pose               : target pixel -> metric 3D (K_t, D_t); source pixel -> PnP.
Eval               : GT only for RRE/RTE; A arm for reference.
Vis                : source RGB | source normals | target depth | target normals |
                     token matches | target rendered at the estimated pose.

The crucial caveat: E17e matched normal maps at the GT pose (same view).  This
pilot tests the CROSS-VIEW case, which is the actual deployment condition.
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, '.')
from experiments.freereg_creasepnp import common as C  # noqa: E402
from experiments.freereg_creasepnp.p4_generative_view import arm_A, render_target_at_source  # noqa: E402

ROOT = Path('.').resolve()
OUT = ROOT / 'output/freereg_creasepnp'
CACHE = ROOT / 'output/matchanything/strict_holdout_cache_roma.pkl'
S, P = 518, 14
G = S // P


def fill_depth(d):
    d = d.astype(np.float32)
    m = ~np.isfinite(d) | (d <= 0)
    if m.any():
        # simple nearest fill via distance transform indices
        idx = cv2.distanceTransformWithLabels(m.astype(np.uint8), cv2.DIST_L2, 3,
                                              labelType=cv2.DIST_LABEL_PIXEL)[1]
        # fallback: inpaint
        d = cv2.inpaint(np.where(m, 0, d).astype(np.float32), m.astype(np.uint8), 3, cv2.INPAINT_NS)
    return d


def normals_from_depth(d, K, smooth=0):
    n, _ = C.perspective_normals(d, K, smooth=smooth)
    return ((n + 1) * 127.5).clip(0, 255).astype(np.uint8)


def dinov2_feats(model, imgs):
    x = torch.from_numpy(np.stack([cv2.resize(im, (S, S)) for im in imgs])).float()
    x = x.permute(0, 3, 1, 2) / 255.
    mu = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
    sd = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
    with torch.no_grad():
        f = model.forward_features(((x - mu) / sd).cuda())['x_norm_patchtokens']
    return f.cpu().numpy()          # (2, G*G, C)


def mutual_nn(FA, FB, topk=800):
    FA = FA / (np.linalg.norm(FA, axis=1, keepdims=True) + 1e-9)
    FB = FB / (np.linalg.norm(FB, axis=1, keepdims=True) + 1e-9)
    sim = FA @ FB.T
    ia = sim.argmax(1); ib = sim.argmax(0)
    mutual = np.nonzero(ib[ia] == np.arange(len(ia)))[0]
    if len(mutual) == 0:
        return np.zeros((0, 2), int)
    score = sim[mutual, ia[mutual]]
    order = np.argsort(-score)[:topk]
    return np.stack([mutual[order], ia[mutual][order]], 1)


def token_to_pixel(tok, H, W):
    y = (tok // G + 0.5) * H / G
    x = (tok % G + 0.5) * W / G
    return np.stack([x, y], 1)


def pnp(uv, X, K, thresh=20.0):
    if len(uv) < 6:
        return None, 0
    ok, rv, tv, inl = cv2.solvePnPRansac(X, uv, K, None, iterationsCount=5000,
                                         reprojectionError=thresh, confidence=0.999,
                                         flags=cv2.SOLVEPNP_EPNP)
    if not ok or inl is None or len(inl) < 6:
        return None, 0
    rv, tv = cv2.solvePnPRefineLM(X[inl.reshape(-1)], uv[inl.reshape(-1)], K, None, rv, tv)
    T = np.eye(4); R, _ = cv2.Rodrigues(rv); T[:3, :3] = R; T[:3, 3] = tv.reshape(3)
    return np.linalg.inv(T), len(inl)          # T_ts -> T_st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--indices', default='0,23')
    ap.add_argument('--src-depth', choices=['zoe', 'da3'], default='zoe')
    ap.add_argument('--smooth', type=int, default=0)
    ap.add_argument('--out', default='p6_normal')
    args = ap.parse_args()
    data = pickle.load(open(CACHE, 'rb'))['scannet']
    inds = [int(x) for x in args.indices.split(',') if x.strip()]
    repo = '/home/data/gt/cache/torch/hub/facebookresearch_dinov2_main'
    model = torch.hub.load(repo, 'dinov2_vitb14',
                           source='local', verbose=False).eval().cuda()
    rows = []
    for idx in inds:
        e = data[idx]
        scene, src, tgt = e['pair']
        A = C.load_assets(scene, src, tgt)
        rgb, Dt = A['rgb'], A['Dt']
        H, W = rgb.shape[:2]
        Ht, Wt = Dt.shape
        if args.src_depth == 'da3':
            dsrc = np.load(ROOT / 'output/freereg_da3/strict-full-scannet' / scene /
                           'zoe' / f'{src}.depth.gen.npy').astype(np.float32)
            dsrc[~np.isfinite(dsrc) | (dsrc <= 0)] = 0
        else:
            dsrc = A['zoe']
        Ns = normals_from_depth(dsrc, C.K_S, smooth=args.smooth)
        Nt = normals_from_depth(Dt, C.K_T, smooth=args.smooth)
        FA, FB = dinov2_feats(model, [Ns, Nt])
        mm = mutual_nn(FA, FB, topk=1200)
        uv_s = token_to_pixel(mm[:, 0], H, W)
        uv_t = token_to_pixel(mm[:, 1], Ht, Wt)
        # target 3D from metric depth
        u = np.clip(np.round(uv_t[:, 0]).astype(int), 0, Wt - 1)
        v = np.clip(np.round(uv_t[:, 1]).astype(int), 0, Ht - 1)
        z = Dt[v, u]
        good = z > 0.05
        X = np.stack([(uv_t[good, 0] - C.K_T[0, 2]) / C.K_T[0, 0] * z[good],
                      (uv_t[good, 1] - C.K_T[1, 2]) / C.K_T[1, 1] * z[good], z[good]], 1)
        T, n_inl = pnp(uv_s[good], X, C.K_S, thresh=20.0)
        T_A = arm_A(e)
        rre, rte = C.pose_err(e['gt'], T) if T is not None else (None, None)
        rre_A, rte_A = C.pose_err(e['gt'], T_A) if T_A is not None else (None, None)
        row = dict(idx=idx, pair=[scene, src, tgt], n_matches=int(good.sum()), n_inliers=int(n_inl),
                   normal_pnp=dict(rre=float(rre), rte=float(rte)) if T is not None else None,
                   A=dict(rre=float(rre_A), rte=float(rte_A)) if T_A is not None else None)
        rows.append(row)
        print(json.dumps(row), flush=True)
        # visualization
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        vis_s = cv2.resize(rgb, (Wt, Ht)); vis_ns = cv2.resize(Ns, (Wt, Ht))
        fig, ax = plt.subplots(1, 5, figsize=(23, 4.4))
        ax[0].imshow(rgb); ax[0].set_title('source RGB')
        ax[1].imshow(vis_ns); ax[1].set_title('source normals (Zoe)')
        ax[2].imshow(Nt); ax[2].set_title('target normals (point cloud)')
        ax[3].imshow(vis_s);
        for k in range(min(len(uv_s), 120)):
            ax[3].plot([uv_s[k, 0] * Wt / W, uv_t[k, 0]], [uv_s[k, 1] * Ht / H, uv_t[k, 1]],
                       '-', lw=0.5, alpha=0.5)
        ax[3].set_title(f'normal token matches ({len(uv_s)})')
        if T is not None:
            D = render_target_at_source(scene, tgt, T, H, W, C.K_S, C.K_T)
            Dc = cv2.resize(D, (Wt, Ht), interpolation=cv2.INTER_NEAREST)
            ov = vis_s.copy(); ov[Dc > 0] = (0.7 * ov[Dc > 0]).astype(np.uint8)
            ax[4].imshow(ov); ax[4].set_title(f'normal PnP | RRE {rre:.2f}, RTE {rte:.3f}')
        else:
            ax[4].text(0.5, 0.5, 'PnP failed', ha='center')
        for a in ax: a.axis('off')
        plt.tight_layout(); plt.savefig(OUT / f'{args.out}_pair{idx}.png', dpi=120, bbox_inches='tight')
    json.dump(rows, open(OUT / f'{args.out}.json', 'w'), indent=1)
    print('saved', OUT / f'{args.out}.json')


if __name__ == '__main__':
    main()
