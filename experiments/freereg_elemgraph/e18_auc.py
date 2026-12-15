"""E18: normal-token cross-modal verification on the E16f 48-plane set (AUC).

Per pair: image normals from DA3, cloud normals from the GT-pose render; both
through frozen DINOv2 (2x upsampled tokens).  For every detected plane:
mask = the projected plane polygon (same in both views, since the cloud render
uses the GT pose).  score(i,j) = mean over plane-i image tokens of the max
cosine to plane-j cloud tokens.  Positive = the same plane, negative = another
plane of the same pair.  AUC is directly comparable with arm1 (0.91).
"""
import json
import sys

import numpy as np
import torch
import torch.nn.functional as Fn

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
import experiments.freereg_elemgraph.e14_nodes as N  # noqa: E402
import experiments.freereg_elemgraph.e14_mit76 as D  # noqa: E402
import experiments.freereg_elemgraph.e17e_normal as NF  # noqa: E402
import experiments.freereg_elemgraph.e16d_verify as V  # noqa: E402
import experiments.freereg_sparse_match.diag_planes_depth as dpd  # noqa: E402
import cv2  # noqa: E402
from experiments.freereg_sparse_match.diag_depth_desc import fill_depth  # noqa: E402

S, P = 518, 14
G = S // P


def main():
    m = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14', verbose=False)
    m.eval().cuda()
    mu = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
    sd = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]

    def feats(im):
        x = torch.from_numpy(cv2.resize(im, (S, S))).float().permute(2, 0, 1)[None] / 255.
        with torch.no_grad():
            f = m.forward_features(((x - mu) / sd).cuda())['x_norm_patchtokens'][0]
        f = f.cpu().numpy().reshape(G, G, -1)
        t = torch.from_numpy(f).permute(2, 0, 1)[None]
        t = Fn.interpolate(t, size=(2 * G, 2 * G), mode='bilinear', align_corners=False)
        return t[0].permute(1, 2, 0).reshape(-1, f.shape[-1]).numpy()

    pos, neg, per_pair = [], [], {}
    A_by, NI_by, NC_by = {}, {}, {}
    for pi in range(7):
        img, cloud, K, T = N.load_pair(pi)
        H, W = img.shape[:2]
        da3p = f'idea-stage/pilots/da3_depth/{pi}.npy'
        try:
            da3 = np.load(da3p).astype(float)
        except Exception:
            continue
        NI = NF.normals_from_depth(da3)
        sub = cloud[:: max(1, len(cloud) // 20000)]
        NC = NF.normals_from_cloud(sub, K, T, H, W)
        FA, FB = feats(NI), feats(NC)
        G2 = 2 * G
        # planes
        planes, _planes_pts = [], []
        for n, d, cnt in dpd.ransac_planes(cloud, 0.02, 200, 600, 10):
            Pp = cloud[np.abs(cloud @ n + d) < 0.02]
            if len(Pp) < 80:
                continue
            Y = Pp @ T[:3, :3].T + T[:3, 3]
            z = Y[:, 2]
            ok = z > 0.1
            if ok.sum() < 60:
                continue
            u = K[0, 0] * Y[ok, 0] / z[ok] + K[0, 2]
            v = K[1, 1] * Y[ok, 1] / z[ok] + K[1, 2]
            inside = (u > 1) & (u < W - 1) & (v > 1) & (v < H - 1)
            if inside.sum() < 40:
                continue
            planes.append(np.stack([u[inside], v[inside]], 1))
            _planes_pts.append(Pp)
            if len(planes) >= 8:
                break
        if len(planes) < 2:
            continue
        Tk, ARM = [], []
        for uv, Pp in zip(planes, [p for p in _planes_pts]):
            mask = np.zeros((H, W), np.uint8)
            hull = cv2.convexHull(uv.astype(np.int32))
            cv2.fillPoly(mask, [hull], 1)
            mask = cv2.resize(mask, (G2, G2), interpolation=cv2.INTER_NEAREST) > 0
            idx = np.nonzero(mask.reshape(-1))[0]
            if len(idx) < 5:
                Tk.append(None); ARM.append(None); continue
            a = FA[idx]; b = FB[idx]
            a = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)
            b = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-9)
            Tk.append((a, b))
            # arm1 feature from the same plane's 3D boundary contour
            try:
                r = V.plane_contour(Pp)
                ARM.append(V.feat(r[0], 1) if r is not None else None)
            except Exception:
                ARM.append(None)
        valid = [k for k, t in enumerate(Tk) if t is not None]
        for i in valid:
            ai = Tk[i][0]
            for j in valid:
                bj = Tk[j][1]
                s_ij = float((ai @ bj.T).max(1).mean())
                (pos if i == j else neg).append(1.0 - s_ij)
        per_pair[pi] = dict(n_planes=len(valid))
        print('pair', pi, per_pair[pi])
        # per-pair representations for the arm comparison
        A_by[pi] = [ARM[k] for k in valid]
        NI_by[pi] = [Tk[k][0].mean(0) for k in valid]
        NC_by[pi] = [Tk[k][1].mean(0) for k in valid]

    def pair_dists(kind):
        P_, N_ = [], []
        for pi in A_by:
            n = len(A_by[pi])
            for i in range(n):
                for j in range(n):
                    if kind == 'arm':
                        if A_by[pi][i] is None or A_by[pi][j] is None:
                            continue
                        d = float(np.linalg.norm(A_by[pi][i] - A_by[pi][j]))
                    else:
                        a = NI_by[pi][i]; b = NC_by[pi][j]
                        d = 1.0 - float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
                    (P_ if i == j else N_).append(d)
        return np.array(P_), np.array(N_)

    pa, na = pair_dists('arm')
    pn, nn = pair_dists('norm')
    out = dict(n_pos=len(pos), n_neg=len(neg),
               auc_normal=round(float(V.auc(np.array(pos), np.array(neg))), 4),
               auc_arm1=round(float(V.auc(pa, na)), 4) if pa.size else None,
               auc_normal_mean=round(float(V.auc(pn, nn)), 4) if pn.size else None,
               per_pair=per_pair, arm1_reference=0.9096)
    print(json.dumps(out))
    json.dump(out, open('experiments/freereg_elemgraph/e18_auc.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
