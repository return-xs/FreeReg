"""E17: frozen diffusion (ControlNet) features for cross-modal ELEMENT alignment.

Image side  : the RGB photo.
Cloud side  : the cloud rendered at the GT pose (grayscale) -- the point-cloud
              appearance, same pose so the element masks coincide.
Elements    : the 5 annotated quads -> masks at feature resolution.
Tokens      : masked mean of the frozen features; similarity = cosine.
Report      : 5x5 matrix, identity accuracy, and the hand-crafted arm1 AUC for
              reference.  If the extractor cannot run here, the failure is
              reported verbatim rather than worked around.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
import experiments.freereg_elemgraph.e14_nodes as N  # noqa: E402
import experiments.freereg_elemgraph.e14_mit76 as D  # noqa: E402
from cn_crossmodal_pilot import render_depth  # noqa: E402

OUT = 'experiments/freereg_elemgraph/_tmp'
os.makedirs(OUT, exist_ok=True)


def masks_at(shape, P2):
    import cv2
    H, W = shape
    M = {}
    for code, e in N.ELEMENTS.items():
        if e['type'] != 'quad':
            continue
        m = np.zeros((H, W), np.uint8)
        Q = P2[e['img']]
        if len(Q) == 3:
            Q = np.vstack([Q, Q[1] + Q[2] - Q[0]])
        cv2.fillPoly(m, [Q.astype(np.int32)], 1)
        M[code] = m
    return M


def main():
    img, cloud, K, T = N.load_pair(0)
    H, W = img.shape[:2]
    P2 = N.ann_image()
    z = D.dense_depth(cloud, K, T, H, W)
    # cloud appearance: grayscale from the rendered depth (normalised)
    zn = np.nan_to_num(z, nan=np.nanmedian(z))
    g = (255 * (1.0 - (zn - zn.min()) / max(zn.max() - zn.min(), 1e-6))).astype(np.uint8)
    import cv2
    cv2.imwrite(f'{OUT}/cloud_view.png', cv2.cvtColor(g, cv2.COLOR_GRAY2BGR))
    cv2.imwrite(f'{OUT}/rgb_view.png', cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

    # shim: the vendored LDM imports a module removed from newer lightning
    import types
    try:
        import pytorch_lightning.utilities.distributed  # noqa: F401
    except Exception:
        m = types.ModuleType('pytorch_lightning.utilities.distributed')
        m.rank_zero_only = lambda fn: fn
        sys.modules['pytorch_lightning.utilities.distributed'] = m
        try:
            import pytorch_lightning.utilities as _u
            _u.distributed = m
        except Exception:
            pass
    from tools.controlnet.cn_feat import control_extractor
    ext = control_extractor(load_model=True, t=150,
                            cn_ckpt='control_v11f1p_sd15_depth_ft.pth')
    _, f_rgb = ext.rgb_feature(f'{OUT}/rgb_view.png')
    _, f_cld = ext.rgb_feature(f'{OUT}/cloud_view.png')
    # feature_list: take the last (deepest) map
    def last(f):
        import torch
        if isinstance(f, (list, tuple)):
            f = f[-1]
        if isinstance(f, torch.Tensor):
            f = f.detach().float().cpu().numpy()
        return np.asarray(f)
    A, B = last(f_rgb), last(f_cld)
    if A.ndim == 4:
        A, B = A[0], B[0]
    if A.shape[0] < A.shape[-1]:
        A, B = np.moveaxis(A, 0, -1), np.moveaxis(B, 0, -1)
    fh, fw = A.shape[:2]
    M = masks_at((H, W), P2)
    codes = [c for c in ('LB', 'RB', 'LW', 'RW') if c in M]
    tok = {}
    for c in codes:
        m = cv2.resize(M[c], (fw, fh), interpolation=cv2.INTER_AREA) > 0.2
        if m.sum() < 1:
            m = cv2.resize(M[c], (fw, fh), interpolation=cv2.INTER_AREA) > 0
        a = A[m].mean(0); b = B[m].mean(0)
        tok[c] = (a / (np.linalg.norm(a) + 1e-9), b / (np.linalg.norm(b) + 1e-9))
    S = np.array([[float(tok[a][0] @ tok[b][1]) for b in codes] for a in codes])
    ok = sum(int(codes[int(np.argmax(S[i]))] == codes[i]) for i in range(len(codes)))
    res = dict(feat_shape=[int(fh), int(fw), int(A.shape[-1])], codes=codes,
               sim=np.round(S, 3).tolist(), identity=f'{ok}/{len(codes)}')
    print(json.dumps(res, indent=1))
    json.dump(res, open('experiments/freereg_elemgraph/e17_diffusion_elem.json', 'w'), indent=2)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:  # noqa: BLE001
        print('EXTRACTOR_FAILED:', repr(e))
        json.dump({'error': repr(e)}, open('experiments/freereg_elemgraph/e17_diffusion_elem.json', 'w'), indent=2)
