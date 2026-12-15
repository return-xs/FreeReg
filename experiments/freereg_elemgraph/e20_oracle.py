"""E20: does the g/s complementarity exist?  Fixed candidate set, known identity.

For every plane: g = shape descriptor (perimeter-normalised edge histogram),
s = normal-token score (DA3 normals vs cloud-render normals, DINOv2 tokens).
Per query, top-1 under each channel; best-single vs oracle(per-element channel)
gap; and a shuffled-label control: permute the s candidates (score distribution
kept) and check whether a margin-based gate still "trusts" the broken channel.
"""
import json
import sys

import numpy as np
import torch
import torch.nn.functional as Fn

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
import experiments.freereg_elemgraph.e14_nodes as N  # noqa: E402
import experiments.freereg_elemgraph.e17e_normal as NF  # noqa: E402
import experiments.freereg_elemgraph.e18b_crossmodal_arm1 as G  # noqa: E402
import experiments.freereg_sparse_match.diag_planes_depth as dpd  # noqa: E402
import cv2  # noqa: E402
from scipy.spatial import ConvexHull

S, P = 518, 14
Gg = S // P


def main():
    import os
    local = os.path.expanduser('~/.cache/torch/hub/facebookresearch_dinov2_main')
    if os.path.isdir(local):
        m = torch.hub.load(local, 'dinov2_vitb14', source='local', verbose=False)
    else:
        m = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14', verbose=False)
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

    g_all, s_all, ids = [], [], []
    for pi in range(7):
        img, cloud, K, T = N.load_pair(pi)
        H, W = img.shape[:2]
        try:
            da3 = np.load(f'idea-stage/pilots/da3_depth/{pi}.npy').astype(float)
        except Exception:
            continue
        NI = NF.normals_from_depth(da3)
        NC = NF.normals_from_cloud(cloud[:: max(1, len(cloud) // 20000)], K, T, H, W)
        FA, FB = feats(NI), feats(NC)
        cnt = 0
        for n, d, c in dpd.ransac_planes(cloud, 0.02, 200, 600, 10):
            Pp = cloud[np.abs(cloud @ n + d) < 0.02]
            if len(Pp) < 80:
                continue
            Y = Pp @ T[:3, :3].T + T[:3, 3]
            z = Y[:, 2]; ok = z > 0.1
            if ok.sum() < 60:
                continue
            u = K[0, 0] * Y[ok, 0] / z[ok] + K[0, 2]
            v = K[1, 1] * Y[ok, 1] / z[ok] + K[1, 2]
            ins = (u > 1) & (u < W - 1) & (v > 1) & (v < H - 1)
            if ins.sum() < 40:
                continue
            uv = np.stack([u[ins], v[ins]], 1)
            try:
                hv = ConvexHull(uv).vertices
            except Exception:
                continue
            if len(hv) < 3:
                continue
            mask = np.zeros((H, W), np.uint8)
            cv2.fillPoly(mask, [uv[hv].astype(np.int32)], 1)
            mk = cv2.resize(mask, (2 * Gg, 2 * Gg), interpolation=cv2.INTER_NEAREST) > 0
            idx = np.nonzero(mk.reshape(-1))[0]
            if len(idx) < 5:
                continue
            a = FA[idx]; b = FB[idx]
            a = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)
            b = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-9)
            g_all.append(G.poly_feat(uv[hv]))
            s_all.append((a.mean(0) / (np.linalg.norm(a.mean(0)) + 1e-9),
                          b.mean(0) / (np.linalg.norm(b.mean(0)) + 1e-9)))
            ids.append(f'p{pi}_{cnt}')
            cnt += 1
            if cnt >= 8:
                break
        print('pair', pi, 'elements', cnt)
    n = len(ids)
    Sg = np.zeros((n, n)); Ss = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            Sg[i, j] = -np.linalg.norm(g_all[i] - g_all[j])
            Ss[i, j] = float(s_all[i][0] @ s_all[j][1])
    def acc(M):
        return float(np.mean(np.argmax(M, 1) == np.arange(n)))
    # oracle: per query pick the channel whose top-1 is correct (if either is)
    ag, as_ = np.argmax(Sg, 1), np.argmax(Ss, 1)
    truth = np.arange(n)
    ok_g, ok_s = ag == truth, as_ == truth
    best_single = max(acc(Sg), acc(Ss))
    oracle = float(np.mean(ok_g | ok_s))
    # margin gate: trust the channel with the larger standardised top1-top2 margin
    def margin(M):
        srt = -np.sort(-M, 1)
        return (srt[:, 0] - srt[:, 1]) / (np.std(M, 1) + 1e-9)
    mg, ms = margin(Sg), margin(Ss)
    pick_s = ms > mg
    gate_ok = np.where(pick_s, ok_s, ok_g)
    # shuffled control: permute s candidate labels (score distribution kept)
    rng = np.random.default_rng(0)
    perm = rng.permutation(n)
    Ss_sh = Ss[:, perm]
    ok_s_sh = np.argmax(Ss_sh, 1) == perm[truth]
    ms_sh = margin(Ss_sh)
    gate_sh = np.where(ms_sh > mg, ok_s_sh, ok_g)
    out = dict(n=n, acc_g=round(acc(Sg), 3), acc_s=round(acc(Ss), 3),
               best_single=round(best_single, 3), oracle=round(oracle, 3),
               gap=round(oracle - best_single, 3),
               gate_accuracy=round(float(np.mean(gate_ok)), 3),
               gate_on_shuffled_s=round(float(np.mean(gate_sh)), 3),
               gate_trusts_s_frac=round(float(np.mean(pick_s)), 3),
               gate_trusts_shuffled_frac=round(float(np.mean(ms_sh > mg)), 3))
    print(json.dumps(out, indent=1))
    json.dump(out, open('experiments/freereg_elemgraph/e20_oracle.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
