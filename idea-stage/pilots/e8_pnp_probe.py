"""E8b: structural anchor matching with frozen-matcher INTERMEDIATE features,
then PnP.  No matcher output is used: we take the coarse cross-attention
feature maps, match them ourselves (mutual NN + ratio test), lift the matched
target pixels to 3D with the rendered depth, and solve PnP.

This tests the feed-forward loop:
    candidate view -> render cloud -> features -> structural matches -> PnP
for candidates at GT and at perturbed views (convergence basin).
"""
import json
import sys

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree

sys.path.insert(0, 'idea-stage/pilots')
from experiments.freereg_matchanything.extract import MatchAnything  # noqa: E402
from cn_crossmodal_pilot import render_depth  # noqa: E402


def sample_feats(feat, uv, H, W):
    gx = (uv[:, 0] + 0.5) / W * 2 - 1
    gy = (uv[:, 1] + 0.5) / H * 2 - 1
    grid = torch.from_numpy(np.stack([gx, gy], 1)).float()[None, None].to(feat.device)
    out = torch.nn.functional.grid_sample(feat[None], grid, align_corners=False,
                                          mode='bilinear')
    return out[0, :, 0, :].T


def l2(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)


FEAT_MODE = 'refined'


def match_feats(net, src_gray, tgt_gray, src_uv, tgt_uv, H, W, ratio=0.92, max_src=2500):
    g0 = torch.from_numpy(src_gray)[None, None].float().cuda() / 255.
    g1 = torch.from_numpy(tgt_gray)[None, None].float().cuda() / 255.
    with torch.no_grad():
        ret = net.backbone(torch.cat([g0, g1], 0))
        c0, c1 = ret['feats_c'].split(1)
        c0, c1 = net.loftr_coarse(c0, c1, None, None)
        def nch(p):
            # p is (C, H, W): normalise along channels (dim 0)
            return p / (p.norm(dim=0, keepdim=True) + 1e-6)

        rc = c0.shape[2:]
        parts0 = [nch(c0[0])]
        parts1 = [nch(c1[0])]
        if FEAT_MODE in ('fused', 'fused_all'):
            x2_0, x2_1 = ret['feats_x2'].split(1)
            parts0.append(0.5 * torch.nn.functional.interpolate(
                nch(x2_0[0])[None], size=rc, mode='bilinear',
                align_corners=False)[0])
            parts1.append(0.5 * torch.nn.functional.interpolate(
                nch(x2_1[0])[None], size=rc, mode='bilinear',
                align_corners=False)[0])
        if FEAT_MODE == 'fused_all':
            x1_0, x1_1 = ret['feats_x1'].split(1)
            parts0.append(0.25 * torch.nn.functional.interpolate(
                nch(x1_0[0])[None], size=rc, mode='bilinear',
                align_corners=False)[0])
            parts1.append(0.25 * torch.nn.functional.interpolate(
                nch(x1_1[0])[None], size=rc, mode='bilinear',
                align_corners=False)[0])
        F0 = sample_feats(torch.cat(parts0, 0), src_uv, H, W).cpu().numpy()
        F1 = sample_feats(torch.cat(parts1, 0), tgt_uv, H, W).cpu().numpy()
    if len(src_uv) > max_src:
        sel = np.random.default_rng(0).choice(len(src_uv), max_src, replace=False)
        src_uv, F0 = src_uv[sel], F0[sel]
    F0, F1 = l2(F0), l2(F1)
    sim = F0 @ F1.T
    nn01 = sim.argmax(1)
    nn10 = sim.argmax(0)
    best = sim.max(1)
    second = np.sort(sim, 1)[:, -2]
    # Lowe-style test on similarity: (1 - s1) < ratio * (1 - s2).  Using
    # s1/s2 is vacuous because s1 >= s2 always.
    ok = (nn10[nn01] == np.arange(len(nn01))) & ((1.0 - best) < ratio * (1.0 - second))
    return src_uv[ok], nn01[ok]


def pose_err(T1, T2):
    R1, t1 = T1[:3, :3], T1[:3, 3]
    R2, t2 = T2[:3, :3], T2[:3, 3]
    re = np.degrees(np.arccos(np.clip((np.trace(R1.T @ R2) - 1) / 2, -1, 1)))
    C1 = -R1.T @ t1; C2 = -R2.T @ t2
    return float(re), float(np.linalg.norm(C1 - C2))


def run(pi, cand_name, Tc, net, d):
    img = d['image']; cloud = d['cloud']; K = d['K']; T = d['T']
    H, W = img.shape[:2]
    e_img = d['edge_img']; cloud_edge = d['cloud_edge']
    src_gray = img.mean(2)
    dr = render_depth(cloud, K, Tc, H, W, splat=2)
    valid = np.isfinite(dr)
    lo, hi = np.percentile(dr[valid], [2, 98])
    tgt_gray = (np.clip((np.where(valid, dr, hi) - lo) / (hi - lo + 1e-6), 0, 1) * 255).astype(np.uint8)
    # target anchors: cloud structural edges projected under Tc
    Xe = cloud[cloud_edge]
    Y = Xe @ Tc[:3, :3].T + Tc[:3, 3]
    z = Y[:, 2]
    u = K[0, 0] * Y[:, 0] / z + K[0, 2]
    v = K[1, 1] * Y[:, 1] / z + K[1, 2]
    ok = (z > 0.1) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    ui = np.clip(np.round(u).astype(int), 0, W - 1)
    vi = np.clip(np.round(v).astype(int), 0, H - 1)
    ok &= valid[vi, ui]
    # occlusion: the projected structural point must not be behind the surface
    ok &= ~(np.isfinite(dr[vi, ui]) & (z > dr[vi, ui] + 0.03))
    tgt_uv = np.stack([u[ok], v[ok]], 1)
    tgt_Xw = Xe[ok]                      # keep the true 3D identity
    # source anchors: image structural edges
    ys, xs = np.nonzero(e_img)
    src_uv = np.stack([xs, ys], 1).astype(float)
    suv, tidx = match_feats(net, src_gray, tgt_gray, src_uv, tgt_uv, H, W)
    if len(suv) < 6:
        return dict(pair=pi, cand=cand_name, nmatch=int(len(suv)), pose_ok=False)
    # use the cloud point that generated the matched target pixel: its world
    # coordinates are exact, no depth-at-pixel lookup (which can pick a
    # foreground surface through the anchor)
    Xw = tgt_Xw[tidx]
    suv = suv
    if len(Xw) < 6:
        return dict(pair=pi, cand=cand_name, nmatch=int(len(Xw)), pose_ok=False)
    ok_pnp, rvec, tvec, inl = cv2.solvePnPRansac(
        Xw.astype(np.float64), suv.astype(np.float64), K, None,
        reprojectionError=8.0, iterationsCount=2000, confidence=0.999,
        flags=cv2.SOLVEPNP_SQPNP)
    if not ok_pnp or rvec is None:
        return dict(pair=pi, cand=cand_name, nmatch=int(len(Xw)), pose_ok=False)
    R, _ = cv2.Rodrigues(rvec)
    Tn = np.eye(4); Tn[:3, :3] = R; Tn[:3, 3] = tvec.ravel()
    rre, rte = pose_err(T, Tn)
    rte_t = float(np.linalg.norm(Tn[:3, 3] - T[:3, 3]))
    return dict(pair=pi, cand=cand_name, nmatch=int(len(Xw)),
                inliers=int(0 if inl is None else len(inl)),
                rre=rre, rte=rte, rte_t=rte_t,
                pose_ok=bool(rre <= 5 and rte_t <= 0.1))


def main():
    pi = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    npz = sys.argv[2] if len(sys.argv) > 2 else f'idea-stage/pilots/e5v4/{pi}.npz'
    global FEAT_MODE
    if len(sys.argv) > 3:
        FEAT_MODE = sys.argv[3]
    d = np.load(npz, allow_pickle=True)
    cloud = d['cloud']; K = d['K']; T = d['T']
    model = MatchAnything(dict(model_name='matchanything_eloftr', img_resize=832,
                               match_threshold=0.001))
    net = model.net; net.eval()
    H, W = d['image'].shape[:2]
    c0 = cloud.mean(0); C = -T[:3, :3].T @ T[:3, 3]
    import cn_crossmodal_pilot as P
    up = P.gravity(cloud, T)
    def rot_axis(axis, deg):
        a = np.asarray(axis, float); a = a / np.linalg.norm(a)
        th = np.deg2rad(deg)
        Kx = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
        return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * (Kx @ Kx)

    cands = [('gt', T)]
    # rotation ABOUT THE CAMERA CENTRE: T' = [Rc R | Rc t] keeps C fixed
    for deg in (2, 5, 10, 20):
        for ax, axis in (('x', (1, 0, 0)), ('y', (0, 1, 0))):
            for sgn in (-1, 1):
                Rc = rot_axis(axis, sgn * deg)
                Tc = np.eye(4); Tc[:3, :3] = Rc @ T[:3, :3]; Tc[:3, 3] = Rc @ T[:3, 3]
                cands.append((f'rot{ax}{sgn*deg}', Tc))
    for sh in (0.1, 0.25):
        for ax in (0, 1, 2):
            for sgn in (-1, 1):
                Tc = T.copy(); Tc[ax, 3] += sgn * sh
                cands.append((f't{ax}_{sgn*sh}', Tc))
    rows = []
    for name, Tc in cands:
        r = run(pi, name, Tc, net, d)
        rows.append(r); print(json.dumps(r), flush=True)
    tag = ('old' if 'noTopRect' in npz else 'new') + '_' + FEAT_MODE
    json.dump(rows, open(f'idea-stage/pilots/e8_pnp_pair{pi}_{tag}.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
