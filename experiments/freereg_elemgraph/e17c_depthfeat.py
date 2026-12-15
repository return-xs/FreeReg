"""E17c: both sides through the ControlNet DEPTH branch (same feature space).

The cloud has no colour, so an RGB-space bridge cannot work (E17/E17b).  Both
modalities DO have depth: the image side has monocular depth (DA3), the cloud
side has the rendered depth.  Running both through the depth branch puts the
element tokens in one space.  Same patch-token cross-attention as E17b.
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
import experiments.freereg_elemgraph.e17b_crossattn as X  # noqa: E402
import cv2  # noqa: E402
from experiments.freereg_sparse_match.diag_depth_desc import fill_depth  # noqa: E402

OUT = 'experiments/freereg_elemgraph/_tmp'
CODES = ['LB', 'RB', 'LW', 'RW']


def depth_feats():
    fr, fc = f'{OUT}/dfeat_img.npy', f'{OUT}/dfeat_cld.npy'
    if os.path.exists(fr) and os.path.exists(fc):
        return np.load(fr), np.load(fc)
    img, cloud, K, T = N.load_pair(0)
    H, W = img.shape[:2]
    zc = D.dense_depth(cloud, K, T, H, W)
    da3 = fill_depth(np.where(np.isfinite(np.load('idea-stage/pilots/da3_depth/0.npy')),
                              np.load('idea-stage/pilots/da3_depth/0.npy'), np.nan))
    try:
        import pytorch_lightning.utilities.distributed  # noqa: F401
    except Exception:
        m = types.ModuleType('pytorch_lightning.utilities.distributed')
        m.rank_zero_only = lambda fn: fn
        sys.modules['pytorch_lightning.utilities.distributed'] = m
    from tools.controlnet.cn_feat import control_extractor
    ext = control_extractor(load_model=True, t=150,
                            cn_ckpt='control_v11f1p_sd15_depth_ft.pth')

    def grab(dep):
        import torch
        d = np.nan_to_num(dep, nan=np.nanmedian(dep))
        d = (d - d.min()) / max(d.max() - d.min(), 1e-6)
        _, f = ext.dpt_feature(dpt=d)
        f = f[-1] if isinstance(f, (list, tuple)) else f
        if isinstance(f, torch.Tensor):
            f = f.detach().float().cpu().numpy()
        f = np.asarray(f)
        if f.ndim == 4:
            f = f[0]
        if f.shape[0] < f.shape[-1]:
            f = np.moveaxis(f, 0, -1)
        return f.astype(np.float32)
    A, B = grab(da3), grab(zc)
    np.save(fr, A); np.save(fc, B)
    return A, B


def main():
    A, B = depth_feats()
    fh, fw = A.shape[:2]
    P2 = N.ann_image()
    M = X.element_masks(P2, fh, fw)
    cld = N.cloud_nodes()
    out = {'feat_shape': list(map(int, A.shape))}
    for name in ('raw', 'centred'):
        ca = A.reshape(-1, A.shape[-1]).mean(0) if name == 'centred' else None
        cb = B.reshape(-1, B.shape[-1]).mean(0) if name == 'centred' else None
        S = np.zeros((len(CODES), len(CODES)))
        for i, ci in enumerate(CODES):
            Qi = X.tokens(A, M, ci, ca)
            for j, cj in enumerate(CODES):
                S[i, j] = X.attn_score(Qi, X.tokens(B, M, cj, cb))
        acc = sum(int(CODES[int(np.argmax(S[i]))] == CODES[i]) for i in range(len(CODES)))
        out[name] = dict(sim=np.round(S, 3).tolist(), identity=f'{acc}/{len(CODES)}')
        print(name, out[name]['identity']); print(np.round(S, 2))
    json.dump(out, open('experiments/freereg_elemgraph/e17c_depthfeat.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
