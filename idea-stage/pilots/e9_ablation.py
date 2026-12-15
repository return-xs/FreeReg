"""E9 gate 2: 2x2 ablation at fixed candidate views.

        | native matcher output | intermediate features + own matcher
no structural restriction | A | C
structural restriction    | B | D

All four share: candidate views, rendered target, the 3D association rule
(nearest cloud structural point within 3 px, else lift with rendered depth),
PnP settings and the confidence threshold.  We report matches, inliers, pose
error and wall time per view.
"""
import json
import sys
import time

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree

sys.path.insert(0, 'idea-stage/pilots')
from experiments.freereg_matchanything.extract import MatchAnything, as_tensor  # noqa: E402
from cn_crossmodal_pilot import render_depth  # noqa: E402
from e8_pnp_probe import sample_feats, l2, pose_err  # noqa: E402


def rot_axis(axis, deg):
    a = np.asarray(axis, float); a = a / np.linalg.norm(a)
    th = np.deg2rad(deg)
    Kx = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * (Kx @ Kx)


def target_gray(cloud, K, T, H, W):
    dr = render_depth(cloud, K, T, H, W, splat=2)
    valid = np.isfinite(dr)
    lo, hi = np.percentile(dr[valid], [2, 98])
    g = (np.clip((np.where(valid, dr, hi) - lo) / (hi - lo + 1e-6), 0, 1) * 255).astype(np.uint8)
    return dr, g


def assoc_3d(u, v, cloud, K, T, dr, H, W, radius_px=3.0):
    """target pixel -> world 3D: nearest cloud point within radius, else lift."""
    Y = cloud @ T[:3, :3].T + T[:3, 3]
    z = Y[:, 2]
    cu = K[0, 0] * Y[:, 0] / np.maximum(z, 1e-6) + K[0, 2]
    cv = K[1, 1] * Y[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
    ok = (z > 0.1) & (cu >= 0) & (cu < W) & (cv >= 0) & (cv < H)
    tree = cKDTree(np.stack([cu[ok], cv[ok]], 1))
    idx = np.nonzero(ok)[0]
    d, ii = tree.query(np.stack([u, v], 1), k=1)
    Xw = np.full((len(u), 3), np.nan)
    near = d <= radius_px
    Xw[near] = cloud[idx[ii[near]]]
    far = ~near
    if far.any():
        ui = np.clip(np.round(u[far]).astype(int), 0, W - 1)
        vi = np.clip(np.round(v[far]).astype(int), 0, H - 1)
        zz = dr[vi, ui]
        good = np.isfinite(zz)
        Xc = np.stack([(u[far][good] - K[0, 2]) / K[0, 0] * zz[good],
                       (v[far][good] - K[1, 2]) / K[1, 1] * zz[good], zz[good]], 1)
        Xw[far] = np.nan
        sub = np.nonzero(far)[0][good]
        Xw[sub] = (Xc - T[:3, 3]) @ T[:3, :3]
    return Xw


def pnp(Xw, uv, K, T_gt):
    good = np.isfinite(Xw).all(1)
    Xw, uv = Xw[good], uv[good]
    if len(Xw) < 6:
        return None
    okp, rvec, tvec, inl = cv2.solvePnPRansac(
        Xw.astype(np.float64), uv.astype(np.float64), K, None,
        reprojectionError=8.0, iterationsCount=2000, confidence=0.999,
        flags=cv2.SOLVEPNP_SQPNP)
    if not okp:
        return None
    R, _ = cv2.Rodrigues(rvec)
    Tn = np.eye(4); Tn[:3, :3] = R; Tn[:3, 3] = tvec.ravel()
    rre, rte = pose_err(T_gt, Tn)
    return dict(nmatch=int(len(Xw)), inliers=int(0 if inl is None else len(inl)),
                rre=rre, rte=rte, rte_t=float(np.linalg.norm(Tn[:3, 3] - T_gt[:3, 3])))


def own_match(net, src_g, tgt_g, src_uv, tgt_uv, H, W):
    g0 = torch.from_numpy(src_g)[None, None].float().cuda() / 255.
    g1 = torch.from_numpy(tgt_g)[None, None].float().cuda() / 255.
    with torch.no_grad():
        ret = net.backbone(torch.cat([g0, g1], 0))
        c0, c1 = ret['feats_c'].split(1)
        c0, c1 = net.loftr_coarse(c0, c1, None, None)
        # per-channel normalisation before sampling: channels have very
        # different scales, without this the descriptor is dominated by a few
        def chn(p):
            return p / (p.norm(dim=0, keepdim=True) + 1e-6)
        F0 = sample_feats(chn(c0[0]), src_uv, H, W).cpu().numpy()
        F1 = sample_feats(chn(c1[0]), tgt_uv, H, W).cpu().numpy()
    F0, F1 = l2(F0), l2(F1)
    sim = F0 @ F1.T
    nn01 = sim.argmax(1); nn10 = sim.argmax(0)
    best = sim.max(1); second = np.sort(sim, 1)[:, -2]
    ok = (nn10[nn01] == np.arange(len(nn01))) & ((1 - best) < 0.92 * (1 - second))
    return src_uv[ok], nn01[ok]


def run_view(model, net, d, Tc, name):
    img = d['image']; cloud = d['cloud']; K = d['K']; T = d['T']
    H, W = img.shape[:2]
    e_img = d['edge_img']; edge = d['cloud_edge']
    src_g = img.mean(2)
    dr, tgt_g = target_gray(cloud, K, Tc, H, W)
    # structural anchors under this candidate
    Xe = cloud[edge]
    Y = Xe @ Tc[:3, :3].T + Tc[:3, 3]
    z = Y[:, 2]
    u = K[0, 0] * Y[:, 0] / z + K[0, 2]
    v = K[1, 1] * Y[:, 1] / z + K[1, 2]
    ok = (z > 0.1) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    ui = np.clip(np.round(u).astype(int), 0, W - 1); vi = np.clip(np.round(v).astype(int), 0, H - 1)
    ok &= np.isfinite(dr[vi, ui]) & ~(z > dr[vi, ui] + 0.03)
    tgt_struct = np.stack([u[ok], v[ok]], 1)
    ys, xs = np.nonzero(e_img)
    src_struct = np.stack([xs, ys], 1).astype(float)
    rng0 = np.random.default_rng(0)
    if len(src_struct) > 2500:
        src_struct = src_struct[rng0.choice(len(src_struct), 2500, replace=False)]
    # uniform samples with the same counts
    rng = np.random.default_rng(0)
    src_unif = np.stack([rng.integers(0, W, len(src_struct)),
                         rng.integers(0, H, len(src_struct))], 1).astype(float)
    valid_pix = np.stack(np.nonzero(np.isfinite(dr))[::-1], 1)
    sel = rng.permutation(len(valid_pix))[:len(tgt_struct)]
    tgt_unif = valid_pix[sel].astype(float)
    rows = []
    # A/B native output
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model({'image0': as_tensor(img), 'image1': as_tensor(np.stack([tgt_g]*3, -1))})
    tA = time.perf_counter() - t0
    uv0 = out['keypoints0'].numpy().astype(np.float32)
    uv1 = out['keypoints1'].numpy().astype(np.float32)
    conf = out['mconf'].numpy().astype(np.float32)
    keep = conf >= 0.05
    uv0, uv1 = uv0[keep], uv1[keep]
    src_tree = cKDTree(src_struct); tgt_tree = cKDTree(tgt_struct)
    for tag, s_uv, t_uv in (
            ('A_native_all', uv0, uv1),
            ('B_native_struct', None, None)):
        if tag.startswith('B'):
            ds, _ = src_tree.query(uv0, k=1)
            dt, _ = tgt_tree.query(uv1, k=1)
            m = (ds <= 3) & (dt <= 3)
            su, tu = uv0[m], uv1[m]
        else:
            su, tu = s_uv, t_uv
        Xw = assoc_3d(tu[:, 0], tu[:, 1], cloud, K, Tc, dr, H, W)
        r = pnp(Xw, su, K, T)
        r = dict(view=name, method=tag, seconds=tA, **(r or dict(nmatch=int(len(su)), inliers=0)))
        rows.append(r)
    # C/D own matcher
    t0 = time.perf_counter()
    for tag, s_uv, t_uv in (('C_own_uniform', src_unif, tgt_unif),
                            ('D_own_struct', src_struct, tgt_struct)):
        su, ti = own_match(net, src_g, tgt_g, s_uv, t_uv, H, W)
        if len(su) < 6:
            rows.append(dict(view=name, method=tag, seconds=time.perf_counter()-t0,
                             nmatch=int(len(su)), inliers=0))
            continue
        tu = t_uv[ti]
        Xw = assoc_3d(tu[:, 0], tu[:, 1], cloud, K, Tc, dr, H, W)
        r = pnp(Xw, su, K, T)
        rows.append(dict(view=name, method=tag, seconds=time.perf_counter()-t0,
                         **(r or dict(nmatch=int(len(su)), inliers=0))))
    return rows


def main():
    pi = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    d = np.load(f'idea-stage/pilots/e5v4/{pi}.npz', allow_pickle=True)
    model = MatchAnything(dict(model_name='matchanything_eloftr', img_resize=832,
                               match_threshold=0.001))
    net = model.net; net.eval()
    T = d['T']
    views = [('gt', T)]
    for deg in (5,):
        for ax, axis in (('x', (1, 0, 0)), ('y', (0, 1, 0))):
            Rc = rot_axis(axis, deg)
            Tc = np.eye(4); Tc[:3, :3] = Rc @ T[:3, :3]; Tc[:3, 3] = Rc @ T[:3, 3]
            views.append((f'rot{ax}{deg}', Tc))
    Tc = T.copy(); Tc[0, 3] += 0.1; views.append(('t0_0.1', Tc))
    rows = []
    for name, Tc in views:
        rows += run_view(model, net, d, Tc, name)
        print(json.dumps(rows[-4:], ensure_ascii=False), flush=True)
    json.dump(rows, open(f'idea-stage/pilots/e9_ablation_pair{pi}.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
