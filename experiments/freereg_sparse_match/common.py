"""Shared anchor/feature construction for the E10 sparse-target experiments.

Identical to E9 (v4.3 structural edges, frozen MatchAnything coarse
cross-attention features, per-channel normalisation, L2) so that only the
assignment rule changes.
"""
import sys

import numpy as np
import torch

sys.path.insert(0, 'idea-stage/pilots')
sys.path.insert(0, 'experiments')
from experiments.freereg_matchanything.extract import MatchAnything  # noqa: E402,F401
from e8_pnp_probe import sample_feats, l2  # noqa: E402
from e9_ablation import target_gray, rot_axis  # noqa: E402


def views(T):
    out = [('gt', T)]
    for ax, axis in (('x', (1, 0, 0)), ('y', (0, 1, 0))):
        Rc = rot_axis(axis, 5)
        Tc = np.eye(4); Tc[:3, :3] = Rc @ T[:3, :3]; Tc[:3, 3] = Rc @ T[:3, 3]
        out.append((f'rot{ax}5', Tc))
    Tc = T.copy(); Tc[0, 3] += 0.1; out.append(('t0_0.1', Tc))
    return out


def anchors(cloud, edge, K, Tc, H, W):
    dr, tgt_g = target_gray(cloud, K, Tc, H, W)
    Xe = cloud[edge]
    Y = Xe @ Tc[:3, :3].T + Tc[:3, 3]
    z = Y[:, 2]; zz = np.maximum(z, 1e-6)
    u = K[0, 0] * Y[:, 0] / zz + K[0, 2]; v = K[1, 1] * Y[:, 1] / zz + K[1, 2]
    ok = (z > 0.1) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    ui = np.clip(np.round(u).astype(int), 0, W - 1)
    vi = np.clip(np.round(v).astype(int), 0, H - 1)
    ok &= np.isfinite(dr[vi, ui]) & ~(z > dr[vi, ui] + 0.03)
    return dr, tgt_g, np.stack([u[ok], v[ok]], 1), Xe[ok]


def descriptors(net, img, tgt_g, srcA, tgtA, H, W):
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
    return l2(F0), l2(F1)


def build_view(net, pi, Tc):
    d = np.load(f'idea-stage/pilots/e5v4/{pi}.npz', allow_pickle=True)
    img = d['image']; cloud = d['cloud']; K = d['K']; T = d['T']
    H, W = img.shape[:2]
    tgt_g, tgtA, XwA = anchors(cloud, d['cloud_edge'], K, Tc, H, W)
    ys, xs = np.nonzero(d['edge_img'])
    srcA = np.stack([xs, ys], 1).astype(float)
    F0, F1 = descriptors(net, img, tgt_g, srcA, tgtA, H, W)
    return dict(img=img, cloud=cloud, K=K, T=T, Tc=Tc, H=H, W=W, dr=tgt_g,
                src=srcA, tgt=tgtA, Xw=XwA, sim=F0 @ F1.T)
