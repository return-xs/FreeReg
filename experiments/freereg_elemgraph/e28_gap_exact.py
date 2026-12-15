"""E28: exact native-view oracle gap, per-element vectors saved.

g = metric-normalised native contour descriptor (E27)
s = normal-token similarity (E21 pipeline)
Same 26 objects, same identity.  Saves per-element correctness so the oracle
(per-element best channel) and the gap are exact, and plots them.
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as Fn

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
import experiments.freereg_elemgraph.e14_nodes as N  # noqa: E402
import experiments.freereg_elemgraph.e22b_dense as DB  # noqa: E402
import experiments.freereg_elemgraph.e26_gap as E26  # noqa: E402
import experiments.freereg_elemgraph.e27_metric as E27  # noqa: E402
import experiments.freereg_elemgraph.e21_objects as O  # noqa: E402
import experiments.freereg_elemgraph.e17e_normal as NF  # noqa: E402
import experiments.freereg_elemgraph.e14_mit76 as D  # noqa: E402
import experiments.freereg_sparse_match.e13_elements as E13  # noqa: E402
import cv2  # noqa: E402
from scipy.spatial import ConvexHull

S, P = 518, 14
Gg = S // P


def main():
    local = os.path.expanduser('~/.cache/torch/hub/facebookresearch_dinov2_main')
    m = torch.hub.load(local, 'dinov2_vitb14', source='local', verbose=False)
    m.eval().cuda()
    mu = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
    sd = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]

    def feats(im):
        x = torch.from_numpy(cv2.resize(im, (S, S))).float().permute(2, 0, 1)[None] / 255.
        with torch.no_grad():
            f = m.forward_features(((x - mu) / sd).cuda())['x_norm_patchtokens'][0]
        f = f.cpu().numpy().reshape(Gg, Gg, -1)
        t = torch.from_numpy(f).permute(2, 0, 1)[None]
        t = Fn.interpolate(t, size=(2 * Gg, 2 * Gg), mode='bilinear', align_corners=False)
        return t[0].permute(1, 2, 0).reshape(-1, f.shape[-1]).numpy()

    gi, gc, si, sc = [], [], [], []
    for pi in range(7):
        img, cloud, K, T = N.load_pair(pi)
        H, W = img.shape[:2]
        ec = E26.cloud_edges(cloud, K, H, W)
        dself = DB.dense_depth_selfview(cloud, K, H, W).astype(np.float32)
        ei = np.zeros((H, W), np.uint8)
        for s_ in E13.merge_segments(E13.lsd_multichannel(img)):
            cv2.line(ei, (int(s_[0]), int(s_[1])), (int(s_[2]), int(s_[3])), 255, 1)
        da3 = np.load(f'idea-stage/pilots/da3_depth/{pi}.npy').astype(float)
        from experiments.freereg_sparse_match.diag_depth_desc import fill_depth
        da3 = fill_depth(np.where(np.isfinite(da3), da3, np.nan))
        zr = D.dense_depth(cloud, K, T, H, W)
        msk = np.isfinite(zr) & np.isfinite(da3) & (da3 > 1e-3)
        s0 = float(np.median(zr[msk] / da3[msk])) if msk.sum() > 500 else 1.0
        da3m = da3 * s0
        NI = NF.normals_from_depth(da3)
        NC = NF.normals_from_cloud(cloud[:: max(1, len(cloud) // 20000)], K, T, H, W)
        FA, FB = feats(NI), feats(NC)
        cnt = 0
        for Q in O.objects_of(cloud):
            Y = Q @ T[:3, :3].T + T[:3, 3]
            z = Y[:, 2]; ok = z > 0.1
            if ok.sum() < 60:
                continue
            u = K[0, 0] * Y[ok, 0] / z[ok] + K[0, 2]
            v = K[1, 1] * Y[ok, 1] / z[ok] + K[1, 2]
            ins = (u > 1) & (u < W - 1) & (v > 1) & (v < H - 1)
            if ins.sum() < 50:
                continue
            uv = np.stack([u[ins], v[ins]], 1)
            try:
                hv = ConvexHull(uv).vertices
            except Exception:
                continue
            if len(hv) < 3:
                continue
            mm = np.zeros((H, W), np.uint8)
            cv2.fillPoly(mm, [uv[hv].astype(np.int32)], 1)
            ring = cv2.dilate(mm, np.ones((7, 7), np.uint8)) - cv2.erode(mm, np.ones((7, 7), np.uint8))
            a = E27.desc3d(ei, ring > 0, da3m, K)
            b = E27.desc3d(ec, ring > 0, dself, K)
            mk = cv2.resize(mm, (2 * Gg, 2 * Gg), interpolation=cv2.INTER_NEAREST) > 0
            idx = np.nonzero(mk.reshape(-1))[0]
            if a is None or b is None or len(idx) < 5:
                continue
            ta = FA[idx]; tb = FB[idx]
            ta = ta / (np.linalg.norm(ta, axis=1, keepdims=True) + 1e-9)
            tb = tb / (np.linalg.norm(tb, axis=1, keepdims=True) + 1e-9)
            gi.append(a); gc.append(b)
            si.append(ta.mean(0) / (np.linalg.norm(ta.mean(0)) + 1e-9))
            sc.append(tb.mean(0) / (np.linalg.norm(tb.mean(0)) + 1e-9))
            cnt += 1
        print('pair', pi, 'used', cnt)
    n = len(gi)
    Dg = np.array([[np.linalg.norm(gi[i] - gc[j]) for j in range(n)] for i in range(n)])
    Ds = np.array([[1.0 - float(si[i] @ sc[j]) for j in range(n)] for i in range(n)])
    ok_g = np.argmin(Dg, 1) == np.arange(n)
    ok_s = np.argmin(Ds, 1) == np.arange(n)
    out = dict(n=n, acc_g=round(float(ok_g.mean()), 3), acc_s=round(float(ok_s.mean()), 3),
               best_single=round(float(max(ok_g.mean(), ok_s.mean())), 3),
               oracle=round(float(np.mean(ok_g | ok_s)), 3),
               gap=round(float(np.mean(ok_g | ok_s) - max(ok_g.mean(), ok_s.mean())), 3),
               both_correct=int(np.sum(ok_g & ok_s)), g_only=int(np.sum(ok_g & ~ok_s)),
               s_only=int(np.sum(~ok_g & ok_s)), neither=int(np.sum(~ok_g & ~ok_s)))
    print(json.dumps(out))
    json.dump(out, open('experiments/freereg_elemgraph/e28_gap.json', 'w'), indent=2)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    ax[0].bar(['g native', 's normal', 'best single', 'oracle'],
              [out['acc_g'], out['acc_s'], out['best_single'], out['oracle']],
              color=['#0f766e', '#7c3aed', '#94a3b8', '#1d4ed8'])
    ax[0].axhline(1 / n, ls='--', c='r', label='chance'); ax[0].legend()
    ax[0].set_title('native-view channels (n=%d), GAP = %.3f' % (n, out['gap']))
    ax[1].bar(['both', 'g only', 's only', 'neither'],
              [out['both_correct'], out['g_only'], out['s_only'], out['neither']],
              color=['#22c55e', '#0f766e', '#7c3aed', '#ef4444'])
    ax[1].set_title('per-element overlap')
    plt.tight_layout(); plt.savefig('idea-stage/figures/e28_gap.png', dpi=130, bbox_inches='tight')
    print('saved')


if __name__ == '__main__':
    main()
