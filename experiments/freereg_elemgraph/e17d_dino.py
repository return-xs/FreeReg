"""E17d: DINOv2 (cached ViT-B/14) element tokens + cross-attention.

The diffusion features from the ControlNet conditioning branch had no spatial
discrimination (E17b/c: 1/4, uniform attention).  DINOv2 is a frozen transformer
whose patch tokens are known to be spatially discriminative, so it is the
cheapest real test of "robust feature + transformer alignment" before going back
to a DIFT-style UNet decoder extraction.

Both sides: image RGB, and the cloud rendered at the GT pose (grayscale->RGB).
Tokens: DINOv2 patch tokens inside each element mask.  Alignment: single-head
cross-attention, score = mean max-attention.  Report the 5x5 matrix and identity.
"""
import json
import sys

import numpy as np
import torch

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
import experiments.freereg_elemgraph.e14_nodes as N  # noqa: E402
import experiments.freereg_elemgraph.e14_mit76 as D  # noqa: E402
import cv2  # noqa: E402

CODES = ['LB', 'RB', 'LW', 'RW']
S = 518
P = 14
G = S // P


def main():
    try:
        m = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14', verbose=False)
    except Exception as e:  # noqa: BLE001
        print('DINO_LOAD_FAILED:', repr(e)); return
    m.eval().cuda()

    img, cloud, K, T = N.load_pair(0)
    H, W = img.shape[:2]
    z = D.dense_depth(cloud, K, T, H, W)
    zn = np.nan_to_num(z, nan=np.nanmedian(z))
    g = (255 * (1.0 - (zn - zn.min()) / max(zn.max() - zn.min(), 1e-6))).astype(np.uint8)
    g3 = cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)

    def feats(im):
        x = torch.from_numpy(cv2.resize(im, (S, S))).float().permute(2, 0, 1)[None] / 255.
        mu = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
        sd = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
        x = ((x - mu) / sd).cuda()
        with torch.no_grad():
            f = m.forward_features(x)['x_norm_patchtokens'][0]      # G*G x 768
        return f.cpu().numpy()

    FA, FB = feats(img), feats(g3)
    P2 = N.ann_image()
    tok = {}
    for c in CODES:
        Q = P2[N.ELEMENTS[c]['img']]
        if len(Q) == 3:
            Q = np.vstack([Q, Q[1] + Q[2] - Q[0]])
        mask = np.zeros((H, W), np.uint8)
        cv2.fillPoly(mask, [Q.astype(np.int32)], 1)
        mask = cv2.resize(mask, (G, G), interpolation=cv2.INTER_NEAREST) > 0
        idx = np.nonzero(mask.reshape(-1))[0]
        if len(idx) == 0:
            u, v = Q.mean(0)
            idx = np.array([int(v / H * G) * G + int(u / W * G)])
        tok[c] = idx
        print(c, 'patches', len(idx))

    def unit(X):
        return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)

    out = {}
    # full-image soft correspondence: nearest cloud token for every image token,
    # then the per-element confusion (max-attention collapsed because an element
    # has only 4-10 patches at 14 px -- the nearest-token aggregate uses all of
    # them and does not depend on a per-element max)
    for name in ('raw', 'centred'):
        ca = FA.mean(0) if name == 'centred' else None
        cb = FB.mean(0) if name == 'centred' else None
        QA = unit(FA - ca if ca is not None else FA)
        KB = unit(FB - cb if cb is not None else FB)
        nn = np.argmax(QA @ KB.T, axis=1)
        owner = -np.ones(len(FB), int)
        for k, c in enumerate(CODES):
            owner[tok[c]] = k
        C = np.zeros((len(CODES), len(CODES)))
        for k, c in enumerate(CODES):
            m = owner[nn[tok[c]]]
            for kk in range(len(CODES)):
                C[k, kk] = float(np.mean(m == kk))
        acc = sum(int(np.argmax(C[i]) == i) for i in range(len(CODES)))
        out['nn_' + name] = dict(conf=np.round(C, 3).tolist(), identity=f'{acc}/{len(CODES)}')
        print('nn_' + name, out['nn_' + name]['identity']); print(np.round(C, 2))
    for name in ('raw', 'centred'):
        ca = FA.mean(0) if name == 'centred' else None
        cb = FB.mean(0) if name == 'centred' else None
        M = np.zeros((len(CODES), len(CODES)))
        for i, ci in enumerate(CODES):
            Qi = unit(FA[tok[ci]] - ca if ca is not None else FA[tok[ci]])
            for j, cj in enumerate(CODES):
                Kj = unit(FB[tok[cj]] - cb if cb is not None else FB[tok[cj]])
                A = Qi @ Kj.T / np.sqrt(Qi.shape[1])
                A = np.exp(A - A.max(1, keepdims=True)); A /= A.sum(1, keepdims=True)
                M[i, j] = float(A.max(1).mean())
        acc = sum(int(CODES[int(np.argmax(M[i]))] == CODES[i]) for i in range(len(CODES)))
        out[name] = dict(sim=np.round(M, 3).tolist(), identity=f'{acc}/{len(CODES)}')
        print(name, out[name]['identity']); print(np.round(M, 2))
    out['feat'] = [int(G), int(FA.shape[1])]
    json.dump(out, open('experiments/freereg_elemgraph/e17d_dino.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
