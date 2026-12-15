"""DINOv2 feature-boundary maps (the reviewer's zero-download check before DIFT).

Local weights: /home/data/return/paper_exam/UniCorrn/pretrained_models/dinov2_vitl14_pretrain.pth
(timm loads it at 518 = 37x37 patches; 0 missing keys).

Same construction as the CLIP probe: patch tokens -> 1 - cosine between
adjacent tokens -> max(dx, dy) -> upsample to 480x640.
"""
import os
import sys

import numpy as np
import timm
import torch
from PIL import Image

sys.path.insert(0, '.')
from experiments.freereg_multiedge.common import pair_meta  # noqa: E402

OUT = 'experiments/freereg_multiedge/featgrad_dino'
CKPT = '/home/data/return/paper_exam/UniCorrn/pretrained_models/dinov2_vitl14_pretrain.pth'


def main():
    os.makedirs(OUT, exist_ok=True)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    m = timm.create_model('vit_large_patch14_dinov2.lvd142m', pretrained=False,
                          img_size=518, dynamic_img_size=True)
    sd = torch.load(CKPT, map_location='cpu', weights_only=True)
    r = m.load_state_dict(sd, strict=False)
    print('missing', len(r.missing_keys), 'unexpected', len(r.unexpected_keys))
    m = m.to(dev).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    for pi in range(7):
        p, base, T = pair_meta(pi)
        img = Image.open(base / p['image']).convert('RGB').resize((518, 518), Image.BICUBIC)
        x = torch.from_numpy(np.asarray(img).astype(np.float32) / 255.).permute(2, 0, 1)[None].to(dev)
        x = (x - mean) / std
        with torch.no_grad():
            h = m.forward_features(x)[:, 1:, :]          # drop CLS
        g = int(round(h.shape[1] ** 0.5))
        F = h[0].reshape(g, g, -1)
        F = F / F.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        dx = 1 - (F[:-1, :, :] * F[1:, :, :]).sum(-1)
        dy = 1 - (F[:, :-1, :] * F[:, 1:, :]).sum(-1)
        dxm = torch.zeros(g, g, device=dev); dxm[:-1] = dx; dxm[-1] = dx[-1]
        dym = torch.zeros(g, g, device=dev); dym[:, :-1] = dy; dym[:, -1] = dy[:, -1]
        S = torch.maximum(dxm, dym)[None, None]
        S = torch.nn.functional.interpolate(S, size=(480, 640), mode='bilinear',
                                            align_corners=False)[0, 0]
        arr = S.cpu().numpy().astype(np.float32)
        np.save(f'{OUT}/{pi}.npy', arr)
        print('pair', pi, 'grid', g, 'range %.3f-%.3f' % (arr.min(), arr.max()), flush=True)


if __name__ == '__main__':
    main()
