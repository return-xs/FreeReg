"""Rank diagnostic: is the correct source inside the descriptor's top-k?

For every visible target anchor, compute the GT projection of its 3D point,
mark the image edge pixels within 5 px as correct, and report where the best
correct source sits in the similarity ranking of that target.  This separates
"assignment/competition failure" (correct source ranks high but is discarded)
from "descriptor failure" (correct source ranks near random).
"""
import sys

import numpy as np
import torch

sys.path.insert(0, 'idea-stage/pilots')
sys.path.insert(0, 'experiments')
from experiments.freereg_matchanything.extract import MatchAnything  # noqa: E402
from e8_pnp_probe import sample_feats, l2  # noqa: E402
from e9_ablation import target_gray, rot_axis  # noqa: E402


def run(pi, view, net):
    d = np.load(f'idea-stage/pilots/e5v4/{pi}.npz', allow_pickle=True)
    img = d['image']; cloud = d['cloud']; K = d['K']; T = d['T']
    H, W = img.shape[:2]
    Tc = T
    if view == 'rotx5':
        Rc = rot_axis((1, 0, 0), 5)
        Tc = np.eye(4); Tc[:3, :3] = Rc @ T[:3, :3]; Tc[:3, 3] = Rc @ T[:3, 3]
    dr, tgt_g = target_gray(cloud, K, Tc, H, W)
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
    sim = F0 @ F1.T                       # (Ns, Nt)
    # GT projection of each target's 3D point
    Yg = XwA @ T[:3, :3].T + T[:3, 3]
    zg = np.maximum(Yg[:, 2], 1e-6)
    ug = K[0, 0] * Yg[:, 0] / zg + K[0, 2]; vg = K[1, 1] * Yg[:, 1] / zg + K[1, 2]
    dist = np.hypot(srcA[None, :, 0] - ug[:, None], srcA[None, :, 1] - vg[:, None])
    correct = dist <= 5.0                # (Nt, Ns)
    has = correct.any(1)
    order = np.argsort(-sim, 0)          # (Ns, Nt)
    ranks = []
    for j in np.nonzero(has)[0]:
        src_rank = np.empty(len(srcA), int)
        src_rank[order[:, j]] = np.arange(len(srcA))
        ranks.append(src_rank[correct[j]].min())
    ranks = np.array(ranks)
    n = len(srcA)
    print(f'pair {pi} {view}: tgt {len(tgtA)} with correct source {has.sum()} '
          f'({has.mean():.2f}) | among them rank<=1 {np.mean(ranks<=0):.3f} '
          f'<=10 {np.mean(ranks<10):.3f} <=100 {np.mean(ranks<100):.3f} '
          f'| median rank pct {np.median(ranks)/n:.4f} (random=0.5)')


if __name__ == '__main__':
    net = MatchAnything(dict(model_name='matchanything_eloftr', img_resize=832,
                             match_threshold=0.001)).net
    net.eval()
    for pi in (5, 6, 0):
        run(pi, 'gt', net)
