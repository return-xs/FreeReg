"""E10: sparse rendered-target matching with a RoMa front-end.

Failure of the E9 front-end (frozen EfficientLoFTR coarse features) on the
sparse pairs, measured with GT-only diagnostics:

  pair 5 (scene0457_023, 378 visible targets): the best correct source ranks
  at the 51st percentile of the similarity list — no signal; mutual-NN+ratio
  keeps 0 matches and every relaxed rule (target-centric, top-K pools,
  displacement voting, translation-prior RANSAC, USAC P3P) keeps mostly wrong
  matches (precision@5px 0.00-0.03).
  pair 6 (scene0457_022, 882 targets): signal exists (correct source in the
  top-100 for 36% of targets) but one-to-one competition discards it and the
  surviving wrong matches form a coherent consensus.

E10 therefore swaps only the frozen front-end to RoMa (DINOv2 dense matcher,
same image / rendered-depth pair) and keeps everything else: v4.3 anchors,
3D association by nearest visible cloud edge, RANSAC PnP, GT used only for
scoring.  It also reports the point-line refinement (A+L) from E9 for the
same match sets.

Outputs: e10_pair{pi}.json (rows), e10_matches_pair{pi}.npz (per view:
suv/tuv/Xw for RoMa and LoFTR), timing.
"""
import json
import os
import sys
import time

import cv2
import numpy as np
import torch

sys.path.insert(0, 'idea-stage/pilots')
sys.path.insert(0, 'experiments')
from experiments.freereg_matchanything.extract import MatchAnything, as_tensor  # noqa: E402
from experiments.freereg_sparse_match.common import anchors, views  # noqa: E402
from e8_pnp_probe import sample_feats, l2, pose_err  # noqa: E402
from e9_ablation import pnp, assoc_3d  # noqa: E402
from e9_pointline import fit_pose  # noqa: E402
from e9_fje import image_segments  # noqa: E402
from e9_fj_post import dist_to_seg2d  # noqa: E402


def loftr_matches(net, img, tgt_g, srcA, tgtA, H, W):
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
    nn01 = sim.argmax(1); nn10 = sim.argmax(0)
    best = sim.max(1); second = np.sort(sim, 1)[:, -2]
    m = (nn10[nn01] == np.arange(len(nn01))) & ((1 - best) < 0.92 * (1 - second))
    i = np.nonzero(m)[0]
    return srcA[i], tgtA[nn01[m]]


def assoc_target(uv, cloud, edge, K, Tc, dr, H, W):
    """target pixel -> the visible cloud edge point it renders (3 px)."""
    from scipy.spatial import cKDTree
    Xe = cloud[edge]
    Y = Xe @ Tc[:3, :3].T + Tc[:3, 3]
    z = Y[:, 2]; zz = np.maximum(z, 1e-6)
    u = K[0, 0] * Y[:, 0] / zz + K[0, 2]; v = K[1, 1] * Y[:, 1] / zz + K[1, 2]
    ok = (z > 0.1) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    ui = np.clip(np.round(u).astype(int), 0, W - 1)
    vi = np.clip(np.round(v).astype(int), 0, H - 1)
    ok &= np.isfinite(dr[vi, ui]) & ~(z > dr[vi, ui] + 0.03)
    tgt = np.stack([u[ok], v[ok]], 1); Xw = Xe[ok]
    d, idx = cKDTree(tgt).query(uv)
    Xout = np.full((len(uv), 3), np.nan)
    near = d <= 3.0
    Xout[near] = Xw[idx[near]]
    return Xout


def line_coeffs(uv, segsI, maxd=3.0):
    """same point-line rule as e9_pointline: image segment within 3 px."""
    if segsI is None or len(segsI) == 0:
        return None, 0.0
    si, _ = dist_to_seg2d(uv, segsI, maxd)
    lines = np.zeros((len(uv), 3))
    has = np.zeros(len(uv), bool)
    for k in range(len(uv)):
        if si[k] < 0:
            continue
        x1, y1, x2, y2 = segsI[si[k]]
        a, b, c = y1 - y2, x2 - x1, x1 * y2 - x2 * y1
        n = np.hypot(a, b)
        if n < 1e-9:
            continue
        lines[k] = [a / n, b / n, c / n]
        has[k] = True
    return lines, float(has.mean())


ASSOC = os.environ.get('E10_ASSOC', 'mixed')


def associate(uv, cloud, edge, K, Tc, dr, H, W):
    """3D support: 'mixed' = nearest cloud point <=3 px else metric-depth lift;
    'edge' = only visible cloud-edge points within 3 px (drop otherwise)."""
    if ASSOC == 'edge':
        return assoc_target(uv, cloud, edge, K, Tc, dr, H, W)
    return assoc_3d(uv[:, 0], uv[:, 1], cloud, K, Tc, dr, H, W)


def edge_flag(uv, cloud, K, Tc, dr, H, W, radius=3.0):
    from scipy.spatial import cKDTree
    Y = cloud @ Tc[:3, :3].T + Tc[:3, 3]
    z = Y[:, 2]; zz = np.maximum(z, 1e-6)
    u = K[0, 0] * Y[:, 0] / zz + K[0, 2]; v = K[1, 1] * Y[:, 1] / zz + K[1, 2]
    ok = (z > 0.1) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    ui = np.clip(np.round(u).astype(int), 0, W - 1)
    vi = np.clip(np.round(v).astype(int), 0, H - 1)
    ok &= np.isfinite(dr[vi, ui]) & ~(z > dr[vi, ui] + 0.03)
    d, _ = cKDTree(np.stack([u[ok], v[ok]], 1)).query(uv)
    return d <= radius


def score_matches(tag, Xw, uv, K, T, segsI=None, do_refine=True, seed=0):
    good = np.isfinite(Xw).all(1)
    Xw, uv = Xw[good], uv[good]
    row = dict(cfg=tag, nmatch=int(len(Xw)))
    if len(Xw) < 6:
        row.update(fail='match'); return row
    cv2.setRNGSeed(seed)
    r = pnp(Xw, uv, K, T) or dict(inliers=0)
    r = {k: v for k, v in r.items() if k != 'nmatch'}
    row.update(r)
    if do_refine:
        cv2.setRNGSeed(seed)
        rr = fit_pose(K, Xw, uv)
        if rr is not None:
            Tn = rr[0]
            rre, rte = pose_err(T, Tn)
            row.update(rre_ref=float(rre),
                       rte_t_ref=float(np.linalg.norm(Tn[:3, 3] - T[:3, 3])))
        lines, frac = line_coeffs(uv, segsI)
        row['line_frac'] = frac
        cv2.setRNGSeed(seed)
        rr = fit_pose(K, Xw, uv, lines=lines)
        if rr is not None:
            Tn = rr[0]
            rre, rte = pose_err(T, Tn)
            row.update(rre_L=float(rre),
                       rte_t_L=float(np.linalg.norm(Tn[:3, 3] - T[:3, 3])))
    return row


def run_pair(roma, net, pi, seed=0):
    d = np.load(f'idea-stage/pilots/e5v4/{pi}.npz', allow_pickle=True)
    img = d['image']; cloud = d['cloud']; K = d['K']; T = d['T']
    edge = d['cloud_edge']
    H, W = img.shape[:2]
    da3 = np.load(f'idea-stage/pilots/da3_depth/{pi}.npy')
    segsI = image_segments(img, da3, K, H, W)
    rows = []
    save = {}
    for name, Tc in views(T):
        t0 = time.perf_counter()
        dr, tgt_g, tgtA, XwA = anchors(cloud, edge, K, Tc, H, W)
        ys, xs = np.nonzero(d['edge_img'])
        srcA = np.stack([xs, ys], 1).astype(float)
        # LoFTR baseline (same as E9 A)
        u0, u1 = loftr_matches(net, img, tgt_g, srcA, tgtA, H, W)
        XL = associate(u1, cloud, edge, K, Tc, dr, H, W)
        r = score_matches('A_LoFTR', XL, u0, K, T, segsI, seed=seed)
        rows.append(dict(view=name, **r))
        # RoMa
        torch.manual_seed(seed); np.random.seed(seed)
        with torch.no_grad():
            out = roma({'image0': as_tensor(img),
                        'image1': as_tensor(np.stack([tgt_g] * 3, -1))})
        uv0 = out['keypoints0'].numpy(); uv1 = out['keypoints1'].numpy()
        conf = out['mconf'].numpy()
        m = conf >= 0.2
        XR = associate(uv1[m], cloud, edge, K, Tc, dr, H, W)
        r = score_matches('B_RoMa', XR, uv0[m], K, T, segsI, seed=seed)
        rows.append(dict(view=name, **r))
        dt = time.perf_counter() - t0
        rows[-1]['seconds'] = dt
        save[name] = dict(l_suv=u0, l_tuv=u1, r_suv=uv0[m], r_tuv=uv1[m],
                          l_X=XL, r_X=XR,
                          r_edge=edge_flag(uv1[m], cloud, K, Tc, dr, H, W))
        print(json.dumps([r for r in rows if r['view'] == name]), flush=True)
    json.dump(rows, open(f'experiments/freereg_sparse_match/e10_pair{pi}_seed{seed}_{ASSOC}.json', 'w'),
              indent=2)
    np.savez_compressed(f'experiments/freereg_sparse_match/e10_matches_pair{pi}_seed{seed}_{ASSOC}.npz',
                        **{f'{k}_{f}': v for k, dd in save.items()
                           for f, v in dd.items()})
    return rows


if __name__ == '__main__':
    from experiments.freereg_matchanything.extract import MatchAnything
    net = MatchAnything(dict(model_name='matchanything_eloftr', img_resize=832,
                             match_threshold=0.001)).net
    net.eval()
    roma = MatchAnything(dict(model_name='matchanything_roma', img_resize=832,
                              match_threshold=0.001))
    roma.net.eval()
    pis = [int(x) for x in sys.argv[1:]] or list(range(7))
    seed = int(os.environ.get('E10_SEED', '0'))
    all_rows = []
    for pi in pis:
        all_rows += run_pair(roma, net, pi, seed)
    print('done', len(all_rows), 'rows')
