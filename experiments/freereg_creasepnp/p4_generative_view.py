"""P4: generative view normalization + same-view structural-edge score.

Idea (from One-Shot Refiner): instead of matching RGB to a colorless depth map
across two poses, render the target point cloud AT THE SOURCE POSE, refine the
render into a photorealistic RGB with a frozen depth-conditioned ControlNet, and
compare structural edges in the SAME view.  This is a training-free stand-in for
the one-step diffusion refiner (its weights/training code are not released).

Pilot outputs:
  - a visual grid: source RGB | source edges | rendered depth | generated RGB |
    generated edges overlay
  - edge score vs pose error for the A pose and small perturbations
  - JSON with per-pose RRE/RTE (GT only for evaluation) and edge scores

No GT in the method: poses come from the frozen A arm + synthetic perturbations.
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, '.')
from experiments.freereg_creasepnp import common as C  # noqa: E402
from experiments.freereg_fuse2match.fuse import fuse_solve  # noqa: E402

ROOT = Path('.').resolve()
OUT = ROOT / 'output/freereg_creasepnp'
CACHE = ROOT / 'output/matchanything/strict_holdout_cache_roma.pkl'
CFG = json.loads((ROOT / 'experiments/freereg_roma_fuse/tuned_config.json').read_text())


def arm_A(e):
    p = dict(CFG['roma'])
    T_st, _ = fuse_solve(e['su'], e['tu'], e['tx'], e['u0'], e['u1'], e['Xma'],
                         e['conf'], e['K'], thresh=20.0, iters=p['iters'],
                         seed=p['seed'], weighted=True, stages=(10.0, 5.0),
                         bonus=p['bonus'], penalty=p['penalty'], budget=p['budget'],
                         r_src=p['r_src'], r_tgt=p['r_tgt'],
                         support_gamma=p['support_gamma'],
                         weighted_refine=p['weighted_refine'])
    return None if T_st is None else T_st


def render_target_at_source(scene, tgt, T_st, H, W, K_s, K_t):
    """Backproject the target dense depth, transform target->source, z-buffer."""
    Dt = np.array(Image.open(ROOT / 'data/scannet' / scene / 'query' /
                             f'{tgt}.dense.depth.png')).astype(np.float32) / 1000.0
    Dt[Dt < 0.05] = 0
    Dt[Dt > 80] = 0
    Ht, Wt = Dt.shape
    v, u = np.meshgrid(np.arange(Ht), np.arange(Wt), indexing='ij')
    z = Dt
    X = np.stack([(u - K_t[0, 2]) / K_t[0, 0] * z,
                  (v - K_t[1, 2]) / K_t[1, 1] * z, z], -1)
    ok = z > 0
    X = X[ok]
    T_ts = np.linalg.inv(T_st)
    Y = X @ T_ts[:3, :3].T + T_ts[:3, 3]
    zz = Y[:, 2]
    uu = np.round(K_s[0, 0] * Y[:, 0] / np.maximum(zz, 1e-6) + K_s[0, 2]).astype(int)
    vv = np.round(K_s[1, 1] * Y[:, 1] / np.maximum(zz, 1e-6) + K_s[1, 2]).astype(int)
    ok = (zz > 0.1) & (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
    d = np.full((H, W), np.inf, np.float32)
    np.minimum.at(d, (vv[ok], uu[ok]), zz[ok])
    d[~np.isfinite(d)] = 0
    return d


def edge_maps(rgb, depth=None, thr=(50, 120)):
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    g = cv2.GaussianBlur(g, (3, 3), 0)
    e = cv2.Canny(g, *thr)
    de = None
    if depth is not None:
        dn = np.where(depth > 0, depth, 0)
        dn = cv2.normalize(dn, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        de = cv2.Canny(cv2.GaussianBlur(dn, (3, 3), 0), 30, 90)
    return e, de


def chamfer_f(e_s, e_g, tol=3.0):
    """Symmetric Chamfer + F-score at tol pixels (source vs generated)."""
    s = e_s > 0
    g = e_g > 0
    if s.sum() == 0 or g.sum() == 0:
        return dict(chamfer=999.0, f=0.0, prec=0.0, rec=0.0)
    dt_s = cv2.distanceTransform((~s).astype(np.uint8), cv2.DIST_L2, 3)
    dt_g = cv2.distanceTransform((~g).astype(np.uint8), cv2.DIST_L2, 3)
    d_sg = dt_s[g]
    d_gs = dt_g[s]
    prec = float((d_sg <= tol).mean())
    rec = float((d_gs <= tol).mean())
    f = 2 * prec * rec / max(prec + rec, 1e-9)
    return dict(chamfer=float(d_sg.mean() + d_gs.mean()), f=f, prec=prec, rec=rec)


def perturb(T_st, dr=0.0, dt=0.0, axis='y'):
    """Small perturbation of the source->target pose (source-frame rotation)."""
    rv = np.zeros(3)
    idx = {'x': 0, 'y': 1, 'z': 2}[axis]
    rv[idx] = np.radians(dr)
    R = cv2.Rodrigues(rv)[0]
    T = T_st.copy()
    T[:3, :3] = R @ T[:3, :3]
    T[:3, 3] = T[:3, 3] + np.array([dt, 0, 0])
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--index', type=int, default=0)
    ap.add_argument('--out', default='p4_generative')
    args = ap.parse_args()
    data = pickle.load(open(CACHE, 'rb'))['scannet']
    e = data[args.index]
    scene, src, tgt = e['pair']
    A = C.load_assets(scene, src, tgt)
    K_s = C.K_S
    K_t = C.K_T
    T_A = arm_A(e)
    if T_A is None:
        raise SystemExit('A failed')
    rgb = A['rgb']
    H, W = rgb.shape[:2]
    e_s, _ = edge_maps(rgb)

    # pose list: A + perturbations (GT only for the reported error)
    poses = [('A', T_A)]
    for dr in (-6, -3, 3, 6):
        poses.append((f'rotY{dr:+d}', perturb(T_A, dr=dr, axis='y')))
    for dt in (-0.15, 0.15):
        poses.append((f'tX{dt:+.2f}', perturb(T_A, dt=dt)))
    # ControlNet model
    from tools.controlnet.cn_feat import control_extractor
    ext = control_extractor(load_model=True, seed=42, t=150,
                            prompt='a photo of a room with furniture',
                            cn_ckpt='control_v11f1p_sd15_depth_ft.pth')
    rows = []
    grid = []
    for name, T_st in poses:
        D = render_target_at_source(scene, tgt, T_st, H, W, K_s, K_t)
        depth, dpt = ext.dpt_processing.process_given_dpt(D)
        dpt_t = ext.dpt_processing.control_input(dpt)
        _, x = ext.dpt_processing.control_process(dpt_t, prompt=ext.prompt, final_output=True)
        gen = x[0].permute(1, 2, 0).detach().cpu().numpy()
        gen = ((gen + 1) / 2 * 255).clip(0, 255).astype(np.uint8)
        Wc, Hc = 648, 484
        gen_r = cv2.resize(gen, (Wc, Hc), interpolation=cv2.INTER_LINEAR)
        src_r = cv2.resize(rgb, (Wc, Hc), interpolation=cv2.INTER_AREA)
        Dc = cv2.resize(D, (Wc, Hc), interpolation=cv2.INTER_NEAREST)
        e_s_c, _ = edge_maps(src_r)
        e_g, e_d = edge_maps(gen_r, depth=Dc)
        overlap = (Dc > 0).astype(np.uint8)
        overlap = cv2.erode(overlap, np.ones((5, 5), np.uint8))
        # dense flow from generated to source, restricted to the overlap
        g1 = cv2.cvtColor(gen_r, cv2.COLOR_RGB2GRAY)
        g0 = cv2.cvtColor(src_r, cv2.COLOR_RGB2GRAY)
        flow = cv2.calcOpticalFlowFarneback(g1, g0, None, 0.5, 3, 21, 3, 5, 1.1, 0)
        mag = np.linalg.norm(flow, axis=2)
        flow_med = float(np.median(mag[overlap > 0])) if overlap.sum() else 999.0
        sc = chamfer_f(e_s_c, e_g, tol=10.0)
        rre, rte = C.pose_err(e['gt'], T_st)
        row = dict(pose=name, rre=float(rre), rte=float(rte), **sc,
                   flow_med=flow_med, depth_cov=float((Dc > 0).mean()))
        rows.append(row)
        grid.append(dict(name=name, rgb=src_r, gen=gen_r, depth=Dc,
                         e_s=e_s_c, e_g=e_g, e_d=e_d, flow=mag, overlap=overlap))
        print(json.dumps(row), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(rows, open(OUT / f'{args.out}_scores.json', 'w'), indent=1)

    # visualization grid
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    k = min(len(grid), 7)
    fig, ax = plt.subplots(k, 5, figsize=(18, 3.4 * k))
    for i, g in enumerate(grid[:k]):
        ax[i, 0].imshow(g['rgb']); ax[i, 0].set_title(f"source RGB | {g['name']}")
        ax[i, 1].imshow(g['depth'], cmap='magma'); ax[i, 1].set_title('rendered target depth')
        ax[i, 2].imshow(g['gen']); ax[i, 2].set_title('generated RGB (same pose)')
        ov = g['rgb'].copy()
        ov[g['overlap'] > 0] = (0.7 * ov[g['overlap'] > 0]).astype(np.uint8)
        ov[g['e_s'] > 0] = [0, 255, 0]
        ov[g['e_g'] > 0] = [255, 0, 0]
        ax[i, 3].imshow(ov); ax[i, 3].set_title('overlap: source(G)/gen(R) edges')
        ax[i, 4].imshow(g['flow'], cmap='inferno'); ax[i, 4].set_title('flow mag (overlap)')
        for a in ax[i]: a.axis('off')
    plt.tight_layout()
    plt.savefig(OUT / f'{args.out}_grid.png', dpi=110, bbox_inches='tight')
    print('saved', OUT / f'{args.out}_grid.png')


if __name__ == '__main__':
    main()
