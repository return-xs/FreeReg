"""P5b: VGGT track-based translation diagnostic (review-driven, training-free).

The P5 scale route failed (RTE 1.42/2.24 m).  Review hypothesis: VGGT's rotation
is usable but its depth/pose scale chain is corrupted.  So fix the chain:
query grid on the source -> VGGT track_head -> target pixel -> metric target
depth -> 3D -> PnP.  Compare:
  A                : point-match baseline
  VGGT rot, t=0    : translation-free lower bound
  VGGT rot + scale : old P5 route
  tracks + PnP     : the diagnostic (full pose from track correspondences)
GT is used only to score the locked outputs.

Run with return-unicorrn (VGGT deps), on a free GPU.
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
from experiments.freereg_creasepnp.p5_vggt_view import depth_to_rgb  # noqa: E402
from vggt.models.vggt import VGGT  # noqa: E402
from vggt.utils.load_fn import load_and_preprocess_images  # noqa: E402
from vggt.utils.pose_enc import pose_encoding_to_extri_intri  # noqa: E402

ROOT = Path('.').resolve()
OUT = ROOT / 'output/freereg_creasepnp'
CACHE = ROOT / 'output/matchanything/strict_holdout_cache_roma.pkl'


def pnp_from_tracks(uv_s, X_t, K, thresh=8.0):
    ok, rv, tv, inl = cv2.solvePnPRansac(X_t, uv_s, K, None, iterationsCount=8000,
                                         reprojectionError=thresh, confidence=0.9999,
                                         flags=cv2.SOLVEPNP_EPNP)
    if not ok or inl is None or len(inl) < 8:
        return None, 0, 999.0
    rv, tv = cv2.solvePnPRefineLM(X_t[inl.reshape(-1)], uv_s[inl.reshape(-1)], K, None, rv, tv)
    T = np.eye(4)
    R, _ = cv2.Rodrigues(rv)
    T[:3, :3] = R
    T[:3, 3] = tv.reshape(3)
    pred, _ = cv2.projectPoints(X_t[inl.reshape(-1)], rv, tv, K, None)
    err = float(np.median(np.linalg.norm(pred.reshape(-1, 2) - uv_s[inl.reshape(-1)], axis=1)))
    return np.linalg.inv(T), len(inl), err      # target -> source, invert to source -> target


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--indices', default='0,23')
    ap.add_argument('--grid', type=int, default=26)
    ap.add_argument('--vis-thr', type=float, default=0.5)
    ap.add_argument('--out', default='p5b_vggt_tracks')
    args = ap.parse_args()
    data = pickle.load(open(CACHE, 'rb'))['scannet']
    inds = [int(x) for x in args.indices.split(',') if x.strip()]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'vggt_inputs').mkdir(exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = VGGT()
    model.load_state_dict(torch.load('/home/data/return/paper_exam/vggt/model.pt',
                                     map_location='cpu'))
    model = model.to(device).eval()
    rows = []
    for idx in inds:
        e = data[idx]
        scene, src, tgt = e['pair']
        A = C.load_assets(scene, src, tgt)
        rgb, Dt = A['rgb'], A['Dt']
        Hs, Ws = rgb.shape[:2]
        Ht, Wt = Dt.shape
        T_A = arm_A(e)
        src_path = OUT / 'vggt_inputs' / f'{idx}_src.png'
        tgt_path = OUT / 'vggt_inputs' / f'{idx}_tgt.png'
        Image.fromarray(rgb).save(src_path)
        Image.fromarray(depth_to_rgb(Dt)).save(tgt_path)
        imgs = load_and_preprocess_images([str(src_path), str(tgt_path)]).to(device)
        imgs = imgs[None]                                    # aggregator wants (B,S,C,H,W)
        Hp, Wp = imgs.shape[-2:]
        with torch.no_grad():
            with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                agg, ps_idx = model.aggregator(imgs)
                pose_enc = model.camera_head(agg)[-1]
                depth_map, _ = model.depth_head(agg, imgs, ps_idx)
                g = torch.linspace(0.08, 0.92, args.grid, device=device)
                yy, xx = torch.meshgrid(g * Hp, g * Wp, indexing='ij')
                q = torch.stack([xx.reshape(-1), yy.reshape(-1)], -1)
                track_list, vis, conf = model.track_head(agg, imgs, ps_idx,
                                                         query_points=q[None])
        coord = track_list[-1][0].float().cpu().numpy()      # (S, N, 2)
        v = vis[0].float().cpu().numpy()                     # (S, N)
        cf = conf[0].float().cpu().numpy() if conf is not None else np.ones_like(v)
        ext, intr = pose_encoding_to_extri_intri(pose_enc, imgs.shape[-2:])
        ext = ext[0].float().cpu().numpy()
        E0 = np.eye(4); E0[:3] = ext[0]
        E1 = np.eye(4); E1[:3] = ext[1]
        T_01 = E1 @ np.linalg.inv(E0)
        dv = depth_map[0, 1, ..., 0].float().cpu().numpy()
        Dm = cv2.resize(Dt, (dv.shape[1], dv.shape[0]), interpolation=cv2.INTER_NEAREST)
        ok = (dv > 1e-6) & (Dm > 0)
        s = float(np.median(Dm[ok] / dv[ok])) if ok.sum() > 100 else 1.0
        T_vggt = T_01.copy(); T_vggt[:3, 3] *= s
        T_t0 = T_01.copy(); T_t0[:3, 3] = 0

        # tracks: processed pixel -> original pixel
        uv_s = q.cpu().numpy() * np.array([Ws / Wp, Hs / Hp])
        uv_t = coord[1] * np.array([Wt / Wp, Ht / Hp])
        u = np.clip(np.round(uv_t[:, 0]).astype(int), 0, Wt - 1)
        vv = np.clip(np.round(uv_t[:, 1]).astype(int), 0, Ht - 1)
        z = Dt[vv, u]
        good = (v[1] > args.vis_thr) & (z > 0.05) & np.isfinite(z)
        X = np.stack([(uv_t[good, 0] - C.K_T[0, 2]) / C.K_T[0, 0] * z[good],
                      (uv_t[good, 1] - C.K_T[1, 2]) / C.K_T[1, 1] * z[good], z[good]], 1)
        T_trk, n_inl, trk_rms = pnp_from_tracks(uv_s[good], X, C.K_S, thresh=8.0)
        rre_trk, rte_trk = C.pose_err(e['gt'], T_trk) if T_trk is not None else (None, None)
        rre_v, rte_v = C.pose_err(e['gt'], T_vggt)
        rre_0, rte_0 = C.pose_err(e['gt'], T_t0)
        rre_A, rte_A = C.pose_err(e['gt'], T_A) if T_A is not None else (None, None)
        row = dict(idx=idx, pair=[scene, src, tgt], scale=s,
                   n_query=int(len(q)), n_vis=int(good.sum()), n_inl=int(n_inl),
                   track_rms=trk_rms,
                   vggt=dict(rre=float(rre_v), rte=float(rte_v)),
                   vggt_rot_t0=dict(rre=float(rre_0), rte=float(rte_0)),
                   tracks=dict(rre=float(rre_trk), rte=float(rte_trk)) if T_trk is not None else None,
                   A=dict(rre=float(rre_A), rte=float(rte_A)) if rre_A is not None else None)
        rows.append(row)
        print(json.dumps(row), flush=True)
        # visualization
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 4, figsize=(21, 4.6))
        ax[0].imshow(rgb)
        ax[0].scatter(uv_s[good, 0], uv_s[good, 1], s=2, c='lime')
        ax[0].set_title(f'source + {good.sum()} tracked queries')
        ax[1].imshow(depth_to_rgb(Dt))
        ax[1].set_title('target metric depth')
        ov = rgb.copy()
        rng = np.random.default_rng(0)
        for k in rng.choice(np.nonzero(good)[0], size=min(150, int(good.sum())), replace=False):
            cv2.circle(ov, tuple(np.round(uv_s[k]).astype(int)), 3, (255, 80, 0), -1)
        ax[2].imshow(ov)
        ax[2].set_title(f'tracked query points ({int(good.sum())} valid)')
        if T_trk is not None:
            Dr = render_target_at_source(scene, tgt, T_trk, Hs, Ws, C.K_S, C.K_T)
            ov2 = rgb.copy(); ov2[Dr > 0] = (0.65 * ov2[Dr > 0]).astype(np.uint8)
            ax[3].imshow(ov2)
            ax[3].set_title(f'track PnP | RRE {rre_trk:.2f}, RTE {rte_trk:.3f}')
        else:
            ax[3].text(0.5, 0.5, 'PnP failed', ha='center')
        for a in ax: a.axis('off')
        plt.tight_layout()
        plt.savefig(OUT / f'{args.out}_pair{idx}.png', dpi=120, bbox_inches='tight')
    json.dump(rows, open(OUT / f'{args.out}.json', 'w'), indent=1)
    print('saved', OUT / f'{args.out}.json')


if __name__ == '__main__':
    main()
