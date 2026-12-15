"""P7: normal-map render-and-compare at the source pose (geometry, no generation).

Target metric depth -> points + normals -> transform target->source -> z-buffer
a NORMAL image at the source view.  Compare it to the source normal image (Zoe
or DA3) in the overlap.  This is the geometry-only version of the One-Shot
Refiner idea: no hallucinated RGB, no line identity, no RoMa tweak.

Pilot: score at the A pose and small perturbations; check monotonicity vs RRE.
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
from experiments.freereg_creasepnp.p4_generative_view import arm_A, perturb  # noqa: E402

ROOT = Path('.').resolve()
OUT = ROOT / 'output/freereg_creasepnp'
CACHE = ROOT / 'output/matchanything/strict_holdout_cache_roma.pkl'


def normals_from_depth(d, K, smooth=0):
    return C.perspective_normals(d, K, smooth=smooth)


def render_target_normals(scene, tgt, T_st, H, W, K_s, K_t, smooth=0):
    Dt = np.array(Image.open(ROOT / 'data/scannet' / scene / 'query' /
                             f'{tgt}.dense.depth.png')).astype(np.float32) / 1000.0
    Dt[Dt < 0.05] = 0
    Dt[Dt > 80] = 0
    Ht, Wt = Dt.shape
    n_t, valid = normals_from_depth(Dt, K_t, smooth=smooth)
    v, u = np.meshgrid(np.arange(Ht), np.arange(Wt), indexing='ij')
    X = np.stack([(u - K_t[0, 2]) / K_t[0, 0] * Dt,
                  (v - K_t[1, 2]) / K_t[1, 1] * Dt, Dt], -1)[valid]
    nt = n_t[valid]
    T_ts = np.linalg.inv(T_st)
    R = T_ts[:3, :3]
    Y = X @ R.T + T_ts[:3, 3]
    nt_s = nt @ R.T
    z = Y[:, 2]
    uu = np.round(K_s[0, 0] * Y[:, 0] / np.maximum(z, 1e-6) + K_s[0, 2]).astype(int)
    vv = np.round(K_s[1, 1] * Y[:, 1] / np.maximum(z, 1e-6) + K_s[1, 2]).astype(int)
    ok = (z > 0.1) & (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
    uu, vv, z, nt_s = uu[ok], vv[ok], z[ok], nt_s[ok]
    order = np.argsort(-z)            # far first, near overwrites
    uu, vv, z, nt_s = uu[order], vv[order], z[order], nt_s[order]
    N = np.zeros((H, W, 3), np.float32)
    D = np.zeros((H, W), np.float32)
    N[vv, uu] = nt_s
    D[vv, uu] = z
    return N, D


def score(N_src, valid_src, N_tgt, D_tgt, edge_mask=None):
    ok = (D_tgt > 0) & valid_src
    if ok.sum() < 200:
        return dict(n=int(ok.sum()), ang=999.0, cos=-1.0, cov=0.0, cov_src=0.0,
                    ang_edge=None, n_edge=0)
    a = N_src[ok]; b = N_tgt[ok]
    cos = np.abs(np.sum(a * b, 1))
    ang = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    out = dict(n=int(ok.sum()), ang=float(np.median(ang)), cos=float(np.mean(cos)),
               cov=float(ok.mean()), cov_src=float(ok.sum() / max(valid_src.sum(), 1)),
               ang_edge=None, n_edge=0)
    if edge_mask is not None:
        ce = ok & edge_mask
        out['n_edge'] = int(ce.sum())
        if ce.sum() >= 30:
            ae = np.degrees(np.arccos(np.clip(np.abs(np.sum(N_src[ce] * N_tgt[ce], 1)), -1, 1)))
            out['ang_edge'] = float(np.median(ae))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--index', type=int, default=23)
    ap.add_argument('--smooth', type=int, default=0)
    ap.add_argument('--src-depth', choices=['zoe', 'da3'], default='zoe')
    ap.add_argument('--no-edge', action='store_true')
    ap.add_argument('--out', default='p7_normal_render')
    args = ap.parse_args()
    data = pickle.load(open(CACHE, 'rb'))['scannet']
    e = data[args.index]
    scene, src, tgt = e['pair']
    A = C.load_assets(scene, src, tgt)
    H, W = A['rgb'].shape[:2]
    if args.src_depth == 'da3':
        dsrc = np.load(ROOT / 'output/freereg_da3/strict-full-scannet' / scene /
                       'zoe' / f'{src}.depth.gen.npy').astype(np.float32)
        dsrc[~np.isfinite(dsrc) | (dsrc <= 0)] = 0
    else:
        dsrc = A['zoe']
    n_src, v_src = normals_from_depth(dsrc, C.K_S, smooth=args.smooth)
    em, _, _, _ = C.source_edge_mask(dsrc, C.K_S) if not args.no_edge else (None, None, None, None)
    T_A = arm_A(e)
    poses = [('A', T_A)]
    for dr in (-6, -3, 3, 6):
        poses.append((f'rotY{dr:+d}', perturb(T_A, dr=dr, axis='y')))
    for dt in (-0.15, 0.15):
        poses.append((f'tX{dt:+.2f}', perturb(T_A, dt=dt)))
    rows = []
    imgs = []
    for name, T in poses:
        N_t, D_t = render_target_normals(scene, tgt, T, H, W, C.K_S, C.K_T, smooth=args.smooth)
        sc = score(n_src, v_src, N_t, D_t, em)
        rre, rte = C.pose_err(e['gt'], T)
        row = dict(pose=name, rre=float(rre), rte=float(rte), **sc)
        rows.append(row); imgs.append((name, N_t, D_t, sc))
        print(json.dumps(row), flush=True)
    json.dump(rows, open(OUT / f'{args.out}.json', 'w'), indent=1)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    k = len(imgs)
    fig, ax = plt.subplots(k, 4, figsize=(16, 3.2 * k))
    for i, (name, N_t, D_t, sc) in enumerate(imgs):
        ax[i, 0].imshow(A['rgb']); ax[i, 0].set_title(f'source RGB | {name}')
        ax[i, 1].imshow(((n_src + 1) / 2).clip(0, 1)); ax[i, 1].set_title('source normals')
        ax[i, 2].imshow(((N_t + 1) / 2).clip(0, 1)); ax[i, 2].set_title(f'rendered target normals | ang {sc["ang"]:.1f}')
        diff = np.zeros((H, W), np.float32)
        ok = (D_t > 0) & v_src
        diff[ok] = np.degrees(np.arccos(np.clip(np.abs(np.sum(n_src[ok] * N_t[ok], 1)), -1, 1)))
        ax[i, 3].imshow(diff, cmap='inferno', vmin=0, vmax=60)
    for i, (name, N_t, D_t, sc) in enumerate(imgs):
        ae = 'n/a' if sc['ang_edge'] is None else f"{sc['ang_edge']:.1f}"
        ax[i, 3].set_title(f'angle all {sc["ang"]:.1f} | edge {ae} | cov {sc["cov_src"]:.0%}')
        for a in ax[i]: a.axis('off')
    plt.tight_layout(); plt.savefig(OUT / f'{args.out}.png', dpi=110, bbox_inches='tight')
    print('saved', OUT / f'{args.out}.png')


if __name__ == '__main__':
    main()
