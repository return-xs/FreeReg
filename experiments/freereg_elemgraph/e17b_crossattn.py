"""E17b: patch-token cross-attention for cross-modal element alignment (no training).

Instead of pooling each element into one vector (E17: identity 1/4), keep the
patches inside each element and run a single-head scaled dot-product attention
between the two modalities, with a geometric bias.  Score(i,j) = mean over the
image patches of element i of the max attention onto element j's cloud patches.

Two variants are reported: raw features, and per-image mean-centred features
(the centring removes the "this is the same room" common component that made
the pooled vectors useless).
"""
import json
import os
import sys
import types

import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
import experiments.freereg_elemgraph.e14_nodes as N  # noqa: E402
import experiments.freereg_elemgraph.e14_mit76 as D  # noqa: E402
import cv2  # noqa: E402

OUT = 'experiments/freereg_elemgraph/_tmp'
os.makedirs(OUT, exist_ok=True)
CODES = ['LB', 'RB', 'LW', 'RW']


def get_features():
    fp_r, fp_c = f'{OUT}/feat_rgb.npy', f'{OUT}/feat_cld.npy'
    if os.path.exists(fp_r) and os.path.exists(fp_c):
        return np.load(fp_r), np.load(fp_c)
    img, cloud, K, T = N.load_pair(0)
    H, W = img.shape[:2]
    z = D.dense_depth(cloud, K, T, H, W)
    zn = np.nan_to_num(z, nan=np.nanmedian(z))
    g = (255 * (1.0 - (zn - zn.min()) / max(zn.max() - zn.min(), 1e-6))).astype(np.uint8)
    cv2.imwrite(f'{OUT}/cloud_view.png', cv2.cvtColor(g, cv2.COLOR_GRAY2BGR))
    cv2.imwrite(f'{OUT}/rgb_view.png', cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    try:
        import pytorch_lightning.utilities.distributed  # noqa: F401
    except Exception:
        m = types.ModuleType('pytorch_lightning.utilities.distributed')
        m.rank_zero_only = lambda fn: fn
        sys.modules['pytorch_lightning.utilities.distributed'] = m
    from tools.controlnet.cn_feat import control_extractor
    ext = control_extractor(load_model=True, t=150,
                            cn_ckpt='control_v11f1p_sd15_depth_ft.pth')

    def grab(path):
        import torch
        _, f = ext.rgb_feature(path)
        f = f[-1] if isinstance(f, (list, tuple)) else f
        if isinstance(f, torch.Tensor):
            f = f.detach().float().cpu().numpy()
        f = np.asarray(f)
        if f.ndim == 4:
            f = f[0]
        if f.shape[0] < f.shape[-1]:
            f = np.moveaxis(f, 0, -1)
        return f.astype(np.float32)
    A, B = grab(f'{OUT}/rgb_view.png'), grab(f'{OUT}/cloud_view.png')
    np.save(fp_r, A); np.save(fp_c, B)
    return A, B


def element_masks(P2, fh, fw):
    img, _, _, _ = N.load_pair(0)
    H, W = img.shape[:2]
    M = {}
    for c in CODES:
        Q = P2[N.ELEMENTS[c]['img']]
        if len(Q) == 3:
            Q = np.vstack([Q, Q[1] + Q[2] - Q[0]])
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [Q.astype(np.int32)], 1)
        m = cv2.resize(m, (fw, fh), interpolation=cv2.INTER_NEAREST) > 0
        ys, xs = np.nonzero(m)
        if len(ys) == 0:
            u, v = Q.mean(0)
            ys, xs = np.array([int(v * fh / H)]), np.array([int(u * fw / W)])
        M[c] = (ys, xs)
    return M


def tokens(F, M, c, centre=None):
    ys, xs = M[c]
    T = F[ys, xs]
    if centre is not None:
        T = T - centre
    return T / (np.linalg.norm(T, axis=1, keepdims=True) + 1e-9)


def attn_score(Q, K, bias=0.0):
    d = Q.shape[1]
    A = (Q @ K.T) / np.sqrt(d) + bias
    A = np.exp(A - A.max(1, keepdims=True))
    A /= A.sum(1, keepdims=True)
    return float(A.max(1).mean())


def main():
    A, B = get_features()
    fh, fw = A.shape[:2]
    P2 = N.ann_image()
    M = element_masks(P2, fh, fw)
    cld = N.cloud_nodes()
    # geometric bias: normal + scale consistency (element attributes)
    res = {}
    for name, centre in (('raw', None), ('centred', None)):
        ca = A.reshape(-1, A.shape[-1]).mean(0) if name == 'centred' else None
        cb = B.reshape(-1, B.shape[-1]).mean(0) if name == 'centred' else None
        S = np.zeros((len(CODES), len(CODES)))
        for i, ci in enumerate(CODES):
            Qi = tokens(A, M, ci, ca)
            for j, cj in enumerate(CODES):
                K = tokens(B, M, cj, cb)
                ni, nj = cld[ci]['n'], cld[cj]['n']
                gn = 0.0 if (ni is None or nj is None) else float(abs(ni @ nj) - 1.0)
                gs = float(abs(np.log(max(cld[ci]['aspect'], 1e-6) / max(cld[cj]['aspect'], 1e-6))))
                S[i, j] = attn_score(Qi, K, bias=2.0 * gn - 0.5 * gs)
        acc = sum(int(CODES[int(np.argmax(S[i]))] == CODES[i]) for i in range(len(CODES)))
        res[name] = dict(sim=np.round(S, 3).tolist(), identity=f'{acc}/{len(CODES)}')
        print(name, res[name]['identity'])
        print(np.round(S, 2))
    res['feat_shape'] = list(map(int, A.shape))
    json.dump(res, open('experiments/freereg_elemgraph/e17b_crossattn.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
