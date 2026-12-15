"""Render-density diagnostic for sparse cloud targets (E10).

Pair 5's rendered target is a stipple: the point cloud is sparse relative to
its projected area, so the frozen matcher sees depth holes rather than
surfaces.  This script re-renders the target with larger splats / hole filling
and measures assignment precision under GT.
"""
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, 'idea-stage/pilots')
sys.path.insert(0, 'experiments')
from experiments.freereg_matchanything.extract import MatchAnything  # noqa: E402
from experiments.freereg_sparse_match.assign import (  # noqa: E402
    mutual_nn, target_centric)
from e8_pnp_probe import sample_feats, l2  # noqa: E402
from e9_ablation import rot_axis, pnp  # noqa: E402
from cn_crossmodal_pilot import render_depth  # noqa: E402


def render_gray(cloud, K, T, H, W, splat=2, fill=0):
    dr = render_depth(cloud, K, T, H, W, splat=splat)
    valid = np.isfinite(dr)
    lo, hi = np.percentile(dr[valid], [2, 98])
    g = (np.clip((np.where(valid, dr, hi) - lo) / (hi - lo + 1e-6), 0, 1) * 255).astype(np.uint8)
    if fill:
        g = cv2.medianBlur(g, fill)
    return dr, g


def run(pi, view, splat, fill, net):
    d = np.load(f'idea-stage/pilots/e5v4/{pi}.npz', allow_pickle=True)
    img = d['image']; cloud = d['cloud']; K = d['K']; T = d['T']
    H, W = img.shape[:2]
    Tc = T
    if view == 'rotx5':
        Rc = rot_axis((1, 0, 0), 5)
        Tc = np.eye(4); Tc[:3, :3] = Rc @ T[:3, :3]; Tc[:3, 3] = Rc @ T[:3, 3]
    dr, tgt_g = render_gray(cloud, K, Tc, H, W, splat, fill)
    edge = d['cloud_edge']; e_img = d['edge_img']
    Xe = cloud[edge]
    Y = Xe @ Tc[:3, :3].T + Tc[:3, 3]
    z = Y[:, 2]; zz = np.maximum(z, 1e-6)
    u = K[0, 0] * Y[:, 0] / zz + K[0, 2]; v = K[1, 1] * Y[:, 1] / zz + K[1, 2]
    ok = (z > 0.1) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    ui = np.clip(np.round(u).astype(int), 0, W - 1)
    vi = np.clip(np.round(v).astype(int), 0, H - 1)
    ok &= np.isfinite(dr[vi, ui]) & ~(z > dr[vi, ui] + 0.03)
    tgtA = np.stack([u[ok], v[ok]], 1); XwA = Xe[ok]
    ys, xs = np.nonzero(e_img); srcA = np.stack([xs, ys], 1).astype(float)
    g0 = torch.from_numpy(img.mean(2))[None, None].float().cuda() / 255.
    g1 = torch.from_numpy(tgt_g)[None, None].float().cuda() / 255.
    with torch.no_grad():
        ret = net.backbone(torch.cat([g0, g1], 0))
        c0, c1 = ret['feats_c'].split(1)
        c0, c1 = net.loftr_coarse(c0, c1, None, None)

        def chn(p):
            return p / (p.norm(dim=0, keepdim=True) + 1e-6)
        F0 = sample_feats(chn(c0[0]), srcA, H, W).cpu().numpy()
        F1 = sample_feats(chn(c1[0]), tgtA, H, W).cpu().numpy()
    F0, F1 = l2(F0), l2(F1)
    sim = F0 @ F1.T
    hole = float(np.mean(~np.isfinite(dr)))
    res = []
    for name, (i, j, s) in (
            ('A', mutual_nn(sim, 0.92)),
            ('mutual', mutual_nn(sim, None)),
            ('tgt-top3', target_centric(sim, topk=3)[:3])):
        Xw = XwA[j]
        Yp = Xw @ T[:3, :3].T + T[:3, 3]
        zp = np.maximum(Yp[:, 2], 1e-6)
        up = K[0, 0] * Yp[:, 0] / zp + K[0, 2]
        vp = K[1, 1] * Yp[:, 1] / zp + K[1, 2]
        prec = float(np.mean(np.hypot(up - srcA[i, 0], vp - srcA[i, 1]) <= 5)) if len(i) else float('nan')
        r = pnp(Xw, srcA[i], K, T) if len(i) >= 6 else None
        res.append((name, len(i), prec, None if r is None else round(r['rre'], 2),
                    None if r is None else round(r['rte_t'], 3)))
    print(f'pair {pi} {view} splat={splat} fill={fill}: tgt {len(tgtA):5d} '
          f'hole {hole:.2f} | ' + ' | '.join(
              f'{n} n={c} prec={p:.3f} rre={rr} rte={rt}' for n, c, p, rr, rt in res))


if __name__ == '__main__':
    pi = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    view = sys.argv[2] if len(sys.argv) > 2 else 'gt'
    net = MatchAnything(dict(model_name='matchanything_eloftr', img_resize=832,
                             match_threshold=0.001)).net
    net.eval()
    for splat, fill in ((2, 0), (4, 0), (6, 0), (2, 5), (2, 9)):
        run(pi, view, splat, fill, net)
