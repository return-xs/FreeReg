"""E17e: put BOTH modalities in the same channel -- surface normals.

E17b/c/d failed because the cloud is colourless: an appearance encoder sees RGB
on one side and a depth render on the other.  Here both sides are rendered as a
NORMAL MAP (the one channel both modalities genuinely have):
  image side : normals from monocular depth (DA3)
  cloud side : normals from the cloud rendered at the GT pose (local PCA)
Then the SAME frozen encoder (DINOv2 ViT-B/14) sees two normal maps, and the
element confusion is computed with nearest tokens.  This is the "same encoder,
same branch" test the earlier runs skipped.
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
from experiments.freereg_sparse_match.diag_depth_desc import fill_depth  # noqa: E402

CODES = ['LB', 'RB', 'LW', 'RW']
S, P = 518, 14
G = S // P


def normals_from_depth(d):
    d = fill_depth(np.where(np.isfinite(d), d, np.nan))
    gx = cv2.Sobel(d, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(d, cv2.CV_32F, 0, 1, ksize=3)
    n = np.stack([-gx, -gy, np.ones_like(d)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
    return ((n + 1) * 127.5).clip(0, 255).astype(np.uint8)


def normals_from_cloud(cloud, K, T, H, W):
    Y = cloud @ T[:3, :3].T + T[:3, 3]
    z = Y[:, 2]
    ok = z > 0.1
    u = np.round(K[0, 0] * Y[:, 0] / np.maximum(z, 1e-6) + K[0, 2]).astype(int)
    v = np.round(K[1, 1] * Y[:, 1] / np.maximum(z, 1e-6) + K[1, 2]).astype(int)
    ok &= (u >= 0) & (u < W) & (v >= 0) & (v < H)
    from scipy.spatial import cKDTree
    Pw = Y[ok]
    tree = cKDTree(Pw)
    _, idx = tree.query(Pw, k=12)
    img = np.zeros((H, W, 3), np.uint8)
    ui, vi = u[ok], v[ok]
    for k in range(len(Pw)):
        nb = Pw[idx[k]]
        c = nb.mean(0)
        _, _, vt = np.linalg.svd(nb - c, full_matrices=False)
        n = vt[-1]
        # orient towards the camera
        if n @ (-Pw[k]) < 0:
            n = -n
        img[vi[k], ui[k]] = ((n + 1) * 127.5).clip(0, 255)
    # fill holes for the encoder
    m = (img.sum(2) == 0).astype(np.uint8)
    if m.any():
        img = cv2.inpaint(img, m, 3, cv2.INPAINT_NS)
    return img


def main():
    img, cloud, K, T = N.load_pair(0)
    H, W = img.shape[:2]
    da3 = np.load('idea-stage/pilots/da3_depth/0.npy').astype(float)
    NI = normals_from_depth(da3)
    NC = normals_from_cloud(cloud, K, T, H, W)
    cv2.imwrite('experiments/freereg_elemgraph/_tmp/nrm_img.png', cv2.cvtColor(NI, cv2.COLOR_RGB2BGR))
    cv2.imwrite('experiments/freereg_elemgraph/_tmp/nrm_cld.png', cv2.cvtColor(NC, cv2.COLOR_RGB2BGR))
    try:
        m = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14', verbose=False)
    except Exception as e:  # noqa: BLE001
        print('DINO_LOAD_FAILED:', repr(e)); return
    m.eval().cuda()

    def feats(im):
        x = torch.from_numpy(cv2.resize(im, (S, S))).float().permute(2, 0, 1)[None] / 255.
        mu = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
        sd = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
        with torch.no_grad():
            f = m.forward_features(((x - mu) / sd).cuda())['x_norm_patchtokens'][0]
        return f.cpu().numpy()

    FA, FB = feats(NI), feats(NC)
    # upsample the token grid 2x: RW has only 4 patches at 37x37, too few to
    # aggregate; bilinear token upsampling gives it 16 (same feature space)
    G2 = 2 * G
    import torch.nn.functional as Fn
    def up(Fa):
        t = torch.from_numpy(Fa).reshape(1, G, G, -1).permute(0, 3, 1, 2)
        t = Fn.interpolate(t, size=(G2, G2), mode='bilinear', align_corners=False)
        return t[0].permute(1, 2, 0).reshape(-1, Fa.shape[1]).numpy()
    FA, FB = up(FA), up(FB)
    P2 = N.ann_image()
    tok = {}
    for c in CODES:
        Q = P2[N.ELEMENTS[c]['img']]
        if len(Q) == 3:
            Q = np.vstack([Q, Q[1] + Q[2] - Q[0]])
        mask = np.zeros((H, W), np.uint8)
        cv2.fillPoly(mask, [Q.astype(np.int32)], 1)
        mask = cv2.resize(mask, (G2, G2), interpolation=cv2.INTER_NEAREST) > 0
        tok[c] = np.nonzero(mask.reshape(-1))[0]

    def unit(X):
        return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)

    out = {'patches': {c: int(len(tok[c])) for c in CODES}}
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
            mm = owner[nn[tok[c]]]
            for kk in range(len(CODES)):
                C[k, kk] = float(np.mean(mm == kk))
        acc = sum(int(np.argmax(C[i]) == i) for i in range(len(CODES)))
        out[name] = dict(conf=np.round(C, 3).tolist(), identity=f'{acc}/{len(CODES)}')
        print(name, out[name]['identity']); print(np.round(C, 2))
    json.dump(out, open('experiments/freereg_elemgraph/e17e_normal.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
