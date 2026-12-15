"""E21: object-level oracle gap (same protocol as E20, objects instead of planes).

Objects are found pose-free: drop the two largest planes (ground/wall), cluster
the remaining points (DBSCAN), keep compact components (150..8000 points,
bbox diagonal 0.15..2 m).  Each object gets
  g = projected contour shape descriptor
  s = normal-token score (DA3 normals vs cloud-render normals, DINOv2)
and the E20 statistics are computed on the object identity.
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
from sklearn.cluster import DBSCAN

S, P = 518, 14
Gg = S // P


def objects_of(cloud):
    pls = dpd.ransac_planes(cloud, 0.02, 300, 600, 8)
    keep = np.ones(len(cloud), bool)
    for n, d, c in pls[:2]:
        keep &= ~(np.abs(cloud @ n + d) < 0.03)
    Pts = cloud[keep]
    if len(Pts) > 30000:
        Pts = Pts[:: max(1, len(Pts) // 30000)]
    lab = DBSCAN(eps=0.08, min_samples=30).fit_predict(Pts)
    out = []
    for k in set(lab) - {-1}:
        Q = Pts[lab == k]
        if not (150 <= len(Q) <= 8000):
            continue
        diag = float(np.linalg.norm(Q.max(0) - Q.min(0)))
        if not (0.15 <= diag <= 2.0):
            continue
        out.append(Q)
    out.sort(key=lambda q: -len(q))
    return out[:8]


def main():
    import os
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

    g_all, s_all = [], []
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
        objs = objects_of(cloud)
        cnt = 0
        for Q in objs:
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
            cnt += 1
        print('pair', pi, 'objects', cnt)
    n = len(g_all)
    Sg = np.zeros((n, n)); Ss = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            Sg[i, j] = -np.linalg.norm(g_all[i] - g_all[j])
            Ss[i, j] = float(s_all[i][0] @ s_all[j][1])
    ag, as_ = np.argmax(Sg, 1), np.argmax(Ss, 1)
    ok_g, ok_s = ag == np.arange(n), as_ == np.arange(n)
    out = dict(n=n, acc_g=round(float(ok_g.mean()), 3), acc_s=round(float(ok_s.mean()), 3),
               best_single=round(float(max(ok_g.mean(), ok_s.mean())), 3),
               oracle=round(float(np.mean(ok_g | ok_s)), 3),
               gap=round(float(np.mean(ok_g | ok_s) - max(ok_g.mean(), ok_s.mean())), 3))
    print(json.dumps(out, indent=1))
    json.dump(out, open('experiments/freereg_elemgraph/e21_objects.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
