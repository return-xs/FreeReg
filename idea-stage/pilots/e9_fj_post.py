"""E9 gate 2 (post-match form): F filters the matches, J constrains direction.

  A       : all dense structural anchors (v4.3), feature matches, PnP
  A+F     : keep only matches whose image endpoint is within 3 px of a
            validated image segment AND whose 3D endpoint is within 3 cm of a
            fitted cloud 3D segment
  A+J     : keep only matches whose image-segment direction agrees with the
            projection of the cloud-segment direction (<= 15 deg) at the
            candidate pose
  A+F+J   : both

Saves the match sets so the process can be visualised per pair.
"""
import json
import sys

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree

sys.path.insert(0, 'idea-stage/pilots')
from experiments.freereg_matchanything.extract import MatchAnything  # noqa: E402
from e8_pnp_probe import sample_feats, l2  # noqa: E402
from e9_ablation import target_gray, assoc_3d, pnp, rot_axis  # noqa: E402
from e9_fje import image_segments, image_anchor_masks  # noqa: E402
from e5_artifacts_v5 import _line_ransac  # noqa: E402


def cloud_segments(cloud, edge):
    idx = np.nonzero(edge)[0]
    segs = []
    if len(idx) >= 25:
        for s in _line_ransac(cloud[idx]):
            P = cloud[idx[s]]
            d = P[-1] - P[0]
            if np.linalg.norm(d) > 1e-6:
                segs.append((P[np.argmin(P @ d)], P[np.argmax(P @ d)]))
    return segs


def dist_to_seg2d(pts, segs, maxd=3.0):
    """nearest image-segment index and direction for each 2D point"""
    idx = np.full(len(pts), -1)
    ang = np.zeros(len(pts))
    for k, (x1, y1, x2, y2) in enumerate(segs):
        p0 = np.array([x1, y1], float)
        p1 = np.array([x2, y2], float)
        d = p1 - p0
        L = np.linalg.norm(d)
        if L < 1e-6:
            continue
        d = d / L
        t = (pts - p0) @ d
        proj = p0 + np.outer(t, d)
        dist = np.linalg.norm(pts - proj, axis=1)
        ok = (dist < maxd) & (t > -1) & (t < L + 1)
        idx[ok] = k
        ang[ok] = np.arctan2(d[1], d[0])
    return idx, ang


def dist_to_seg3d(P, segs, maxd=0.03):
    idx = np.full(len(P), -1)
    for k, (p0, p1) in enumerate(segs):
        d = p1 - p0
        L = np.linalg.norm(d)
        if L < 1e-6:
            continue
        d = d / L
        t = (P - p0) @ d
        proj = p0 + np.outer(t, d)
        dist = np.linalg.norm(P - proj, axis=1)
        ok = (dist < maxd) & (t > -1) & (t < L + 1)
        idx[ok] = k
    return idx


def run_view(net, d, Tc, name, rows, save):
    img = d['image']; cloud = d['cloud']; K = d['K']; T = d['T']
    H, W = img.shape[:2]
    e_img = d['edge_img']; edge = d['cloud_edge']
    da3 = np.load(f'idea-stage/pilots/da3_depth/{PAIR}.npy')
    segsI = image_segments(img, da3, K, H, W)
    segsC = cloud_segments(cloud, edge)
    dr, tgt_g = target_gray(cloud, K, Tc, H, W)
    # target anchors
    Xe = cloud[edge]
    Y = Xe @ Tc[:3, :3].T + Tc[:3, 3]
    z = Y[:, 2]
    u = K[0, 0] * Y[:, 0] / z + K[0, 2]
    v = K[1, 1] * Y[:, 1] / z + K[1, 2]
    ok = (z > 0.1) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    ui = np.clip(np.round(u).astype(int), 0, W - 1)
    vi = np.clip(np.round(v).astype(int), 0, H - 1)
    ok &= np.isfinite(dr[vi, ui]) & ~(z > dr[vi, ui] + 0.03)
    tgtA = np.stack([u[ok], v[ok]], 1)
    XwA = Xe[ok]
    ys, xs = np.nonzero(e_img)
    srcA = np.stack([xs, ys], 1).astype(float)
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
    suv, tuv = srcA[m], tgtA[nn01[m]]
    Xw = XwA[nn01[m]]
    if len(suv) < 6:
        for tag in ('A', 'A+F', 'A+J', 'A+F+J'):
            rows.append(dict(view=name, cfg=tag, nmatch=int(len(suv)), inliers=0,
                             fail='match'))
        # save the evidence anyway: the validated segments exist, only the
        # match set is too small to solve.  Without this the viewer cannot
        # distinguish "no segments detected" from "too few matches".
        save[name] = dict(suv=suv, tuv=tuv, keepF=np.zeros(len(suv), bool),
                          keepJ=np.zeros(len(suv), bool),
                          segsI=np.array(segsI, float), segsC=np.array(segsC))
        return
    # F: both endpoints on line support
    si, sang = dist_to_seg2d(suv, segsI, 3.0)
    ci = dist_to_seg3d(Xw, segsC, 0.03)
    keepF = (si >= 0) & (ci >= 0)
    # J: direction agreement between image segment and projected cloud segment
    keepJ = np.zeros(len(suv), bool)
    for k in range(len(suv)):
        if ci[k] < 0 or si[k] < 0:
            continue
        p0, p1 = segsC[ci[k]]
        d3 = (p1 - p0) / (np.linalg.norm(p1 - p0) + 1e-9)
        a = p0 @ Tc[:3, :3].T + Tc[:3, 3]
        b = (p0 + 0.1 * d3) @ Tc[:3, :3].T + Tc[:3, 3]
        if a[2] <= 0 or b[2] <= 0:
            continue
        ua = K[0, 0] * a[0] / a[2] + K[0, 2]; va = K[1, 1] * a[1] / a[2] + K[1, 2]
        ub = K[0, 0] * b[0] / b[2] + K[0, 2]; vb = K[1, 1] * b[1] / b[2] + K[1, 2]
        ang2 = np.arctan2(vb - va, ub - ua)
        diff = abs((ang2 - sang[k] + np.pi / 2) % np.pi - np.pi / 2)
        keepJ[k] = diff <= np.deg2rad(15)
    for tag, sel in (('A', np.ones(len(suv), bool)), ('A+F', keepF),
                     ('A+J', keepJ), ('A+F+J', keepF & keepJ)):
        if sel.sum() < 6:
            rows.append(dict(view=name, cfg=tag, nmatch=int(sel.sum()),
                             inliers=0, fail='match'))
            continue
        r = pnp(Xw[sel], suv[sel], K, T) or dict(inliers=0)
        r = {k: v for k, v in r.items() if k != 'nmatch'}
        rows.append(dict(view=name, cfg=tag, nmatch=int(sel.sum()), **r))
    save[name] = dict(suv=suv, tuv=tuv, keepF=keepF, keepJ=keepJ,
                      segsI=np.array(segsI, float), segsC=np.array(segsC))


def main():
    global PAIR
    PAIR = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    d = np.load(f'idea-stage/pilots/e5v4/{PAIR}.npz', allow_pickle=True)
    model = MatchAnything(dict(model_name='matchanything_eloftr', img_resize=832,
                               match_threshold=0.001))
    net = model.net; net.eval()
    T = d['T']
    views = [('gt', T)]
    for ax, axis in (('x', (1, 0, 0)), ('y', (0, 1, 0))):
        Rc = rot_axis(axis, 5)
        Tc = np.eye(4); Tc[:3, :3] = Rc @ T[:3, :3]; Tc[:3, 3] = Rc @ T[:3, 3]
        views.append((f'rot{ax}5', Tc))
    Tc = T.copy(); Tc[0, 3] += 0.1; views.append(('t0_0.1', Tc))
    rows = []
    save = {}
    for name, Tc in views:
        run_view(net, d, Tc, name, rows, save)
        print(json.dumps([r for r in rows if r['view'] == name]), flush=True)
    json.dump(rows, open(f'idea-stage/pilots/e9_fj_post_pair{PAIR}.json', 'w'), indent=2)
    np.savez_compressed(f'idea-stage/pilots/e9_fj_matches_pair{PAIR}.npz',
                        **{f'{k}_{f}': v for k, dd in save.items()
                           for f, v in dd.items()})


PAIR = 0
if __name__ == '__main__':
    main()
