"""Feature-space boundary maps from a frozen CLIP ViT-L/14 (proxy for diffusion features).

The user suggested diffusion features (DIFT) for structural edges.  There is no
DIFT repo and no local SD checkpoint here, so this is the cheap probe: does a
frozen *learned* feature space carry structural boundaries that the depth /
normal channels do not?  If it does not, downloading an SD model for DIFT is
unlikely to change the conclusion.

For each pair:
  image -> 448x448 -> CLIP vision tower -> 32x32 patch tokens (1024-d)
  feature difference between horizontally / vertically adjacent patches
  (1 - cosine), upsampled to 480x640 -> two maps, their max = score.

Run with an env that has torch + transformers (lhy-sam), not the analysis env.
"""
import json
import sys

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel

sys.path.insert(0, '.')
from experiments.freereg_multiedge.common import pair_meta  # noqa: E402

OUT = 'experiments/freereg_multiedge/featgrad'
MODEL = 'openai/clip-vit-large-patch14'


def main():
    import os
    os.makedirs(OUT, exist_ok=True)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = CLIPModel.from_pretrained(MODEL, local_files_only=True).to(dev).eval()
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=dev).view(1, 3, 1, 1)
    for pi in range(7):
        p, base, T = pair_meta(pi)
        img = Image.open(base / p['image']).convert('RGB').resize((448, 448), Image.BICUBIC)
        x = torch.from_numpy(np.asarray(img).astype(np.float32) / 255.).permute(2, 0, 1)[None].to(dev)
        x = (x - mean) / std
        with torch.no_grad():
            h = model.vision_model(pixel_values=x, interpolate_pos_encoding=True).last_hidden_state[:, 1:, :]  # (1,1024,C)
        g = int(round(h.shape[1] ** 0.5))
        F = h[0].reshape(g, g, -1)
        F = F / F.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        dx = 1 - (F[:-1, :, :] * F[1:, :, :]).sum(-1)   # (g-1, g)
        dy = 1 - (F[:, :-1, :] * F[:, 1:, :]).sum(-1)   # (g, g-1)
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
