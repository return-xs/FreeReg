"""P10: reference-conditioned view normalization with IP-Adapter + depth ControlNet.

One-Shot Refiner's refiner weights are not released, so we build the closest
training-free approximation from downloadable weights:

  rendered target depth at candidate pose  -> depth ControlNet
  source RGB                               -> IP-Adapter (reference condition)
  frozen SD1.5                             -> generated RGB at the source pose

If the reference condition works, the generated image should be the source
scene (same furniture/appearance), not "another room".  We score edge F and
flow against the source RGB at A and at rotations, with IP scale 0 (P4-like)
and 0.8, and save a visual grid.

No GT / annotation in the method; GT only for the reported pose error.
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, '.')
from experiments.freereg_creasepnp import common as C  # noqa: E402
from experiments.freereg_creasepnp.p4_generative_view import (  # noqa: E402
    arm_A, perturb, render_target_at_source)

ROOT = Path('.').resolve()
OUT = ROOT / 'output/freereg_creasepnp'
CACHE = ROOT / 'output/matchanything/strict_holdout_cache_roma.pkl'
SD15 = ROOT / 'tools/sd15'
CN_PTH = ROOT / 'tools/controlnet/models/control_v11f1p_sd15_depth_ft.pth'
CN_CFG = ROOT / 'tools/controlnet/models/control_v11f1p_sd15_depth_config.json'
IP_DIR = ROOT / 'tools/ip_adapter'
PROMPT = 'a photo of an indoor room with a sofa, furniture, realistic, natural lighting'
NEG = 'blurry, low quality, distorted, cartoon, painting'


def depth_norm(D, mode='invz'):
    v = D > 0.05
    if v.sum() < 100:
        return 0.0, 1.0
    vals = 1.0 / np.maximum(D[v], 1e-3) if mode == 'invz' else D[v]
    return tuple(np.percentile(vals, [2, 85]))


def depth_control(D, size=(704, 512), norm=None, mode='invz'):
    """Depth control.  invz: true 1/Z, nearest-fill holes, 2/85 percentile.
    linear: local P4 style (depth 2/85, inverted); holes forced black, not white.
    """
    D = D.astype(np.float32)
    v = D > 0.05
    if norm is None:
        norm = depth_norm(D)
    vmin, vmax = norm
    if mode == 'invz':
        inv = np.zeros_like(D)
        inv[v] = 1.0 / np.maximum(D[v], 1e-3)
        if (~v).any() and v.any():
            inv = cv2.inpaint(inv, (~v).astype(np.uint8), 3, cv2.INPAINT_NS)
        x = (inv - vmin) / max(vmax - vmin, 1e-6)
        x[~v] = 0.0                      # holes black, not "nearest"
    else:
        x = (D - vmin) / max(vmax - vmin, 1e-6)
        x = 1.0 - x
        x[~v] = 0.0
    x = np.clip(x, 0, 1)
    x8 = (x * 255).astype(np.uint8)
    x8 = cv2.resize(x8, size, interpolation=cv2.INTER_LINEAR)
    return Image.fromarray(np.stack([x8] * 3, -1))


def edge_f1(a, b):
    ga = cv2.Canny(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), 50, 120)
    gb = cv2.Canny(cv2.cvtColor(b, cv2.COLOR_RGB2GRAY), 50, 120)
    da = cv2.dilate(ga, np.ones((3, 3), np.uint8)) > 0
    db = cv2.dilate(gb, np.ones((3, 3), np.uint8)) > 0
    pa = (ga > 0) & db
    pb = (gb > 0) & da
    prec = pa.sum() / max((ga > 0).sum(), 1)
    rec = pb.sum() / max((gb > 0).sum(), 1)
    return float(2 * prec * rec / max(prec + rec, 1e-6))


def flow_med(a, b):
    ga = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    gb = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY)
    fl = cv2.calcOpticalFlowFarneback(ga, gb, None, 0.5, 3, 21, 3, 5, 1.2, 0)
    return float(np.median(np.linalg.norm(fl, axis=-1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--index', type=int, default=23)
    ap.add_argument('--out', default='p10_ipadapter')
    ap.add_argument('--steps', type=int, default=20)
    ap.add_argument('--seeds', default='42')
    ap.add_argument('--ctrl-mode', choices=['invz', 'linear'], default='invz')
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(',') if s.strip()]
    data = pickle.load(open(CACHE, 'rb'))['scannet']
    e = data[args.index]; scene, src, tgt = e['pair']
    A = C.load_assets(scene, src, tgt)
    rgb = A['rgb']; H, W = rgb.shape[:2]
    T_A = arm_A(e)
    poses = [('A', T_A)]
    for dr in (-6, -3, 3, 6):
        poses.append((f'rotY{dr:+d}', perturb(T_A, dr=dr, axis='y')))
    for dt in (-0.15, 0.15):
        poses.append((f'tX{dt:+.2f}', perturb(T_A, dt=dt)))

    from diffusers import StableDiffusionControlNetPipeline, ControlNetModel, DDIMScheduler
    cn = ControlNetModel.from_single_file(str(CN_PTH), config=str(CN_CFG),
                                          torch_dtype=torch.float16)
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        str(SD15), controlnet=cn, torch_dtype=torch.float16, variant='fp16',
        safety_checker=None, requires_safety_checker=False)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.to('cuda')
    pipe.load_ip_adapter(str(IP_DIR), subfolder='models',
                         weight_name='ip-adapter_sd15.bin',
                         image_encoder_folder='image_encoder')
    ref = Image.fromarray(rgb).resize((704, 512), Image.BICUBIC)
    D_A = render_target_at_source(scene, tgt, T_A, H, W, C.K_S, C.K_T)
    norm = depth_norm(D_A, args.ctrl_mode)   # frozen per pair
    rows, grid = [], []
    for name, T in poses:
        D = render_target_at_source(scene, tgt, T, H, W, C.K_S, C.K_T)
        ctrl = depth_control(D, (704, 512), norm, args.ctrl_mode)
        gens = {}
        for scale in (0.0, 0.8):
            pipe.set_ip_adapter_scale(scale)
            ims, fs, fls = [], [], []
            for seed in seeds:
                g = torch.Generator(device='cuda').manual_seed(seed)
                im = pipe(prompt=PROMPT, negative_prompt=NEG, image=ctrl,
                          ip_adapter_image=ref, num_inference_steps=args.steps,
                          guidance_scale=5.0, controlnet_conditioning_scale=1.0,
                          generator=g, height=512, width=704).images[0]
                a = np.array(im); ims.append(a)
                fs.append(edge_f1(np.array(ref), a)); fls.append(flow_med(np.array(ref), a))
            gens[scale] = ims[0]
            gens[(scale, 'stats')] = (float(np.mean(fs)), float(np.std(fs)),
                                      float(np.mean(fls)), float(np.std(fls)))
        src_r = np.array(ref)
        rre, rte = C.pose_err(e['gt'], T)
        row = dict(pose=name, rre=float(rre), rte=float(rte), seeds=seeds)
        for scale in (0.0, 0.8):
            tag = 'ip0' if scale == 0 else 'ip08'
            f_m, f_s, l_m, l_s = gens[(scale, 'stats')]
            row[tag] = dict(edge_f=f_m, edge_f_std=f_s, flow=l_m, flow_std=l_s)
        rows.append(row)
        grid.append((name, src_r, np.array(ctrl), gens[0.0], gens[0.8], row))
        print(json.dumps(row), flush=True)

    # Reference-swap control: same depth control (A), wrong reference image.
    e2 = data[(args.index + 1) % len(data)]
    A2 = C.load_assets(*e2['pair'])
    ref2 = Image.fromarray(A2['rgb']).resize((704, 512), Image.BICUBIC)
    D_A = render_target_at_source(scene, tgt, T_A, H, W, C.K_S, C.K_T)
    ctrl_A = depth_control(D_A, (704, 512), norm, args.ctrl_mode)
    pipe.set_ip_adapter_scale(0.8)
    g = torch.Generator(device='cuda').manual_seed(42)
    im2 = pipe(prompt=PROMPT, negative_prompt=NEG, image=ctrl_A,
               ip_adapter_image=ref2, num_inference_steps=args.steps,
               guidance_scale=5.0, controlnet_conditioning_scale=1.0,
               generator=g, height=512, width=704).images[0]
    swap = np.array(im2)
    row_swap = dict(pose='A_ref_swap', rre=float(rows[0]['rre']), rte=float(rows[0]['rte']),
                    swap=dict(edge_f_vs_source=edge_f1(np.array(ref), swap),
                              edge_f_vs_wrong_ref=edge_f1(np.array(ref2), swap),
                              flow_vs_source=flow_med(np.array(ref), swap)))
    rows.append(row_swap)
    print(json.dumps(row_swap), flush=True)
    np.save(OUT / f'{args.out}_refswap.npy', swap)

    json.dump(rows, open(OUT / f'{args.out}.json', 'w'), indent=1)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    k = len(grid)
    fig, ax = plt.subplots(k, 5, figsize=(20, 3.4 * k))
    for i, (name, s, c, g0, g8, row) in enumerate(grid):
        ax[i, 0].imshow(s); ax[i, 0].set_title(f'source | {name} | RRE {row["rre"]:.2f}')
        ax[i, 1].imshow(c); ax[i, 1].set_title('depth control (inverse)')
        ax[i, 2].imshow(g0); ax[i, 2].set_title(f'no IP | F {row["ip0"]["edge_f"]:.3f}')
        ax[i, 3].imshow(g8); ax[i, 3].set_title(f'IP 0.8 | F {row["ip08"]["edge_f"]:.3f}')
        ax[i, 4].imshow(s); ax[i, 4].imshow(g8, alpha=0.45)
        ax[i, 4].set_title('source + IP 0.8')
        for a in ax[i]: a.axis('off')
    plt.tight_layout(); plt.savefig(OUT / f'{args.out}.png', dpi=110, bbox_inches='tight')
    print('saved', OUT / f'{args.out}.png')


if __name__ == '__main__':
    main()
