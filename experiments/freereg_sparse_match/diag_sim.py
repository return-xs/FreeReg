"""Diagnostic for sparse-target matching (E10).

One pair, one view: build the E9 anchors and features, then compare the
assignment rules by match count, geometric precision under GT (projected 3D
point within 5 px of the source pixel) and PnP pose error.

Run from the repo root with the MatchAnything PYTHONPATH.
"""
import json
import sys

import numpy as np
import torch

sys.path.insert(0, 'idea-stage/pilots')
sys.path.insert(0, 'experiments')
from experiments.freereg_matchanything.extract import MatchAnything  # noqa: E402
from experiments.freereg_sparse_match.assign import (  # noqa: E402
    mutual_nn, target_centric)
from e8_pnp_probe import sample_feats, l2, pose_err  # noqa: E402
from e9_ablation import target_gray, pnp, rot_axis  # noqa: E402


def build(pi, view='gt', src_mode='edge'):
    d = np.load(f'idea-stage/pilots/e5v4/{pi}.npz', allow_pickle=True)
    img = d['image']; cloud = d['cloud']; K = d['K']; T = d['T']
    H, W = img.shape[:2]
    e_img = d['edge_img']; edge = d['cloud_edge']
    views = {'gt': T}
    for ax, axis in (('x', (1, 0, 0)), ('y', (0, 1, 0))):
        Rc = rot_axis(axis, 5)
        Tc = np.eye(4); Tc[:3, :3] = Rc @ T[:3, :3]; Tc[:3, 3] = Rc @ T[:3, 3]
        views[f'rot{ax}5'] = Tc
    Tc = T.copy(); Tc[0, 3] += 0.1; views['t0_0.1'] = Tc
    Tc = views[view]
    dr, tgt_g = target_gray(cloud, K, Tc, H, W)
    Xe = cloud[edge]
    Y = Xe @ Tc[:3, :3].T + Tc[:3, 3]
    z = Y[:, 2]; zz = np.maximum(z, 1e-6)
    u = K[0, 0] * Y[:, 0] / zz + K[0, 2]; v = K[1, 1] * Y[:, 1] / zz + K[1, 2]
    ok = (z > 0.1) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    ui = np.clip(np.round(u).astype(int), 0, W - 1)
    vi = np.clip(np.round(v).astype(int), 0, H - 1)
    ok &= np.isfinite(dr[vi, ui]) & ~(z > dr[vi, ui] + 0.03)
    tgtA = np.stack([u[ok], v[ok]], 1); XwA = Xe[ok]
    if src_mode == 'edge':
        ys, xs = np.nonzero(e_img)
        srcA = np.stack([xs, ys], 1).astype(float)
    else:
        import cv2
        from e9_fje import image_segments
        da3 = np.load(f'idea-stage/pilots/da3_depth/{pi}.npy')
        segsI = image_segments(img, da3, K, H, W)
        mask = np.zeros((H, W), np.uint8)
        for x1, y1, x2, y2 in segsI:
            cv2.line(mask, (int(round(x1)), int(round(y1))),
                     (int(round(x2)), int(round(y2))), 1, 1)
        ys, xs = np.nonzero(mask & e_img.astype(bool))
        srcA = np.stack([xs, ys], 1).astype(float)
    g0 = torch.from_numpy(img.mean(2))[None, None].float().cuda() / 255.
    g1 = torch.from_numpy(tgt_g)[None, None].float().cuda() / 255.
    with torch.no_grad():
        ret = NET.backbone(torch.cat([g0, g1], 0))
        c0, c1 = ret['feats_c'].split(1)
        c0, c1 = NET.loftr_coarse(c0, c1, None, None)

        def chn(p):
            return p / (p.norm(dim=0, keepdim=True) + 1e-6)
        F0 = sample_feats(chn(c0[0]), srcA, H, W).cpu().numpy()
        F1 = sample_feats(chn(c1[0]), tgtA, H, W).cpu().numpy()
    F0, F1 = l2(F0), l2(F1)
    return dict(img=img, cloud=cloud, K=K, T=T, H=H, W=W, src=srcA, tgt=tgtA,
                Xw=XwA, sim=F0 @ F1.T, view=Tc)


def precision(src, Xw, T, K, thr=5.0):
    Y = Xw @ T[:3, :3].T + T[:3, 3]
    z = np.maximum(Y[:, 2], 1e-6)
    u = K[0, 0] * Y[:, 0] / z + K[0, 2]
    v = K[1, 1] * Y[:, 1] / z + K[1, 2]
    return float(np.mean(np.hypot(u - src[:, 0], v - src[:, 1]) <= thr))


def report(name, i, j, s, B):
    Xw = B['Xw'][j]; su = B['src'][i]
    prec = precision(su, Xw, B['T'], B['K']) if len(i) else float('nan')
    r = pnp(Xw, su, B['K'], B['T']) if len(i) >= 6 else None
    rre = r['rre'] if r else None; rte = r['rte_t'] if r else None
    print(f'{name:34s} n={len(i):5d} prec@5px={prec:5.3f} '
          f'rre={rre if rre is None else round(rre, 2)} '
          f'rte_t={rte if rte is None else round(rte, 3)}')
    return dict(name=name, n=int(len(i)), prec=prec, rre=rre, rte_t=rte)


if __name__ == '__main__':
    pi = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    view = sys.argv[2] if len(sys.argv) > 2 else 'gt'
    src_mode = sys.argv[3] if len(sys.argv) > 3 else 'edge'
    NET = MatchAnything(dict(model_name='matchanything_eloftr', img_resize=832,
                             match_threshold=0.001)).net
    NET.eval()
    B = build(pi, view, src_mode)
    sim = B['sim']
    print(f'pair {pi} view {view} src={src_mode}: src {len(B["src"])} tgt {len(B["tgt"])} '
          f'sim max {sim.max():.3f} mean {sim.mean():.3f}')
    best = sim.max(0)
    print('per-target best sim percentiles',
          np.round(np.percentile(best, [5, 25, 50, 75, 95]), 3))
    out = []
    i, j, s = mutual_nn(sim, 0.92); out.append(report('A mutual+ratio0.92', i, j, s, B))
    i, j, s = mutual_nn(sim, None); out.append(report('mutual only', i, j, s, B))
    i, j, s = mutual_nn(sim, 0.98); out.append(report('mutual+ratio0.98', i, j, s, B))
    for k in (1, 3, 5, 10):
        i, j, s = target_centric(sim, topk=k, max_per_source=1)
        out.append(report(f'target-centric topk={k}', i, j, s, B))
    if src_mode == 'edge':
        for f in (0.2, 0.3, 0.4, 0.5):
            i, j, s = target_centric(sim, topk=5, floor=f, max_per_source=1)
            out.append(report(f'target-centric topk=5 floor={f}', i, j, s, B))
        for m in (2, 3, 5):
            i, j, s = target_centric(sim, topk=5, floor=None, max_per_source=m)
            out.append(report(f'target-centric topk=5 maxsrc={m}', i, j, s, B))
    json.dump(dict(pair=pi, view=view, src=src_mode, rows=out),
              open(f'experiments/freereg_sparse_match/diag_pair{pi}_{view}_{src_mode}.json', 'w'),
              indent=2)
