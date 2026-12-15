"""P5: VGGT view normalization pilot (training-free, frozen VGGT).

Input : source RGB + target native depth rendered as a 3-channel image.
VGGT : predicts extrinsics for both views (OpenCV convention, camera from world).
Pose : T_source_to_target = E_target @ inv(E_source); translation scale is
       recovered by aligning VGGT's target depth to the metric target depth.
Eval : GT only for RRE/RTE; A arm for reference.
Vis  : source RGB | target pseudo-RGB | VGGT target depth | target rendered at
       the source pose with source edges overlaid.

Run with the return-unicorrn env (has torch 2.x + VGGT deps).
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
sys.path.insert(0, '/home/data/return/paper_exam/vggt')
from experiments.freereg_creasepnp import common as C  # noqa: E402
from experiments.freereg_creasepnp.p4_generative_view import (  # noqa: E402
    arm_A, render_target_at_source)
from vggt.models.vggt import VGGT  # noqa: E402
from vggt.utils.load_fn import load_and_preprocess_images  # noqa: E402
from vggt.utils.pose_enc import pose_encoding_to_extri_intri  # noqa: E402

ROOT = Path('.').resolve()
OUT = ROOT / 'output/freereg_creasepnp'
CACHE = ROOT / 'output/matchanything/strict_holdout_cache_roma.pkl'


def depth_to_rgb(D, lo=2, hi=98, invert=True):
    v = D[D > 0]
    if v.size == 0:
        return np.zeros((*D.shape, 3), np.uint8)
    a, b = np.percentile(v, [lo, hi])
    d = np.clip((D - a) / max(b - a, 1e-6), 0, 1)
    if invert:
        d = 1.0 - d
    d8 = (d * 255).astype(np.uint8)
    d8[D <= 0] = 0
    return np.stack([d8] * 3, -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--indices', default='0,23')
    ap.add_argument('--out', default='p5_vggt')
    args = ap.parse_args()
    data = pickle.load(open(CACHE, 'rb'))['scannet']
    inds = [int(x) for x in args.indices.split(',') if x.strip()]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'vggt_inputs').mkdir(exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('loading VGGT...', flush=True)
    model = VGGT()
    model.load_state_dict(torch.load('/home/data/return/paper_exam/vggt/model.pt',
                                     map_location='cpu'))
    model = model.to(device).eval()
    print('loaded', flush=True)
    rows = []
    for idx in inds:
        e = data[idx]
        scene, src, tgt = e['pair']
        A = C.load_assets(scene, src, tgt)
        rgb = A['rgb']
        H, W = rgb.shape[:2]
        T_A = arm_A(e)
        # source RGB + target native depth pseudo-RGB
        src_path = OUT / 'vggt_inputs' / f'{idx}_src.png'
        tgt_path = OUT / 'vggt_inputs' / f'{idx}_tgt.png'
        Image.fromarray(rgb).save(src_path)
        Image.fromarray(depth_to_rgb(A['Dt'])).save(tgt_path)
        imgs = load_and_preprocess_images([str(src_path), str(tgt_path)]).to(device)
        with torch.no_grad():
            with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                pred = model(imgs)
        ext, intr = pose_encoding_to_extri_intri(pred['pose_enc'], imgs.shape[-2:])
        ext = ext[0].float().cpu().numpy()          # (2,3,4)
        E0 = np.eye(4); E0[:3] = ext[0]
        E1 = np.eye(4); E1[:3] = ext[1]
        T_01 = E1 @ np.linalg.inv(E0)               # source -> target (VGGT scale)
        # metric scale from VGGT's target depth vs the metric target depth
        dv = pred['depth'][0, 1, ..., 0].float().cpu().numpy()
        Dm = cv2.resize(A['Dt'], (dv.shape[1], dv.shape[0]), interpolation=cv2.INTER_NEAREST)
        ok = (dv > 1e-6) & (Dm > 0)
        s = float(np.median(Dm[ok] / dv[ok])) if ok.sum() > 100 else 1.0
        T_01_m = T_01.copy()
        T_01_m[:3, 3] *= s
        rre, rte = C.pose_err(e['gt'], T_01_m)
        rre_A, rte_A = C.pose_err(e['gt'], T_A) if T_A is not None else (None, None)
        # visualization: render target at the VGGT source pose, overlay source edges
        Dv = render_target_at_source(scene, tgt, T_01_m, H, W, C.K_S, C.K_T)
        e_s, _ = cv2.Canny(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), 50, 120), None
        Dc = cv2.resize(Dv, (W, H), interpolation=cv2.INTER_NEAREST)
        ov = rgb.copy()
        ov[Dc > 0] = (0.7 * ov[Dc > 0]).astype(np.uint8)
        ov[e_s > 0] = [0, 255, 0]
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 4, figsize=(19, 4.4))
        ax[0].imshow(rgb); ax[0].set_title('source RGB')
        ax[1].imshow(np.array(Image.open(tgt_path))); ax[1].set_title('target depth pseudo-RGB')
        ax[2].imshow(dv, cmap='magma'); ax[2].set_title(f'VGGT target depth (s={s:.2f})')
        ax[3].imshow(ov); ax[3].set_title(f'render at VGGT pose | RRE {rre:.2f}, RTE {rte:.3f}')
        for a in ax: a.axis('off')
        plt.tight_layout()
        plt.savefig(OUT / f'{args.out}_pair{idx}.png', dpi=120, bbox_inches='tight')
        row = dict(idx=idx, pair=[scene, src, tgt], s=s,
                   vggt=dict(rre=float(rre), rte=float(rte)),
                   A=dict(rre=float(rre_A), rte=float(rte_A)) if rre_A is not None else None,
                   depth_conf=float(pred['depth_conf'][0, 1].mean().item()))
        rows.append(row)
        print(json.dumps(row), flush=True)
    json.dump(rows, open(OUT / f'{args.out}.json', 'w'), indent=1)
    print('saved', OUT / f'{args.out}.json')


if __name__ == '__main__':
    main()
