"""E9 gate 2: A/B/C/D/E factorial on the seven pairs.

  A  v4.3 anchors (baseline)
  B  A + line-support filter (image pixels near validated segments; cloud
     points near 3D line segments)
  C  junction anchors only (image segment endpoints/intersections; cloud
     segment endpoints/near-intersections)
  D  B + junction anchors (union)
  E  A sampled to |D| anchors with spatial stratification (control for
     "fewer points")

Matching: the frozen matcher's coarse cross-attention features (intermediate,
not its output), mutual NN + Lowe ratio; target pixels -> 3D by nearest cloud
edge point (3 px) else rendered depth; RANSAC PnP.
"""
import json
import sys

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree

sys.path.insert(0, 'idea-stage/pilots')
from experiments.freereg_matchanything.extract import MatchAnything  # noqa: E402
from e8_pnp_probe import sample_feats, l2, pose_err  # noqa: E402
from e9_ablation import target_gray, assoc_3d, pnp, rot_axis  # noqa: E402
from e5_artifacts_v5 import _line_ransac  # noqa: E402

STRUCT = {'wall', 'floor', 'ceiling', 'door', 'whiteboard', 'window',
          'floor mat', 'carpet', 'curtain', 'blind'}


def image_segments(img, depth, K, H, W, min_len=25, border=5):
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), (0, 0), 2)
    segs = cv2.HoughLinesP(cv2.Canny(g, 30, 80), 1, np.pi / 360,
                           threshold=30, minLineLength=min_len, maxLineGap=4)
    dsm = cv2.GaussianBlur(np.where(np.isfinite(depth), depth, 0).astype(np.float32),
                           (0, 0), 2)
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    Xc = np.stack([(uu - K[0, 2]) / K[0, 0] * dsm,
                   (vv - K[1, 2]) / K[1, 1] * dsm, dsm], -1)
    nr = np.cross(np.gradient(Xc, axis=1), np.gradient(Xc, axis=0))
    nr /= np.linalg.norm(nr, axis=-1, keepdims=True) + 1e-9
    gx = cv2.Sobel(dsm, cv2.CV_32F, 1, 0, 3); gy = cv2.Sobel(dsm, cv2.CV_32F, 0, 1, 3)
    kept = []
    if segs is None:
        return kept
    for s in segs:
        x1, y1, x2, y2 = s[0]
        if (min(x1, y1, x2, y2) < border or max(x1, x2) >= W - border
                or max(y1, y2) >= H - border):
            continue
        L = float(np.hypot(x2 - x1, y2 - y1))
        if L < min_len:
            continue
        dx, dy = (x2 - x1) / L, (y2 - y1) / L
        nx, ny = -dy, dx
        ts = np.linspace(0.15, 0.85, 10)
        xs = np.clip((x1 + (x2 - x1) * ts).astype(int), 4, W - 5)
        ys = np.clip((y1 + (y2 - y1) * ts).astype(int), 4, H - 5)
        xa = np.clip((xs + 4 * nx).astype(int), 0, W - 1)
        ya = np.clip((ys + 4 * ny).astype(int), 0, H - 1)
        xb = np.clip((xs - 4 * nx).astype(int), 0, W - 1)
        yb = np.clip((ys - 4 * ny).astype(int), 0, H - 1)
        pred = gx * (8 * nx) + gy * (8 * ny)
        dj = np.abs((dsm[ya, xa] - dsm[yb, xb]) - pred[ya, xa])
        av = np.degrees(np.arccos(np.clip(np.abs((nr[ya, xa] * nr[yb, xb]).sum(-1)), -1, 1)))
        if np.nanmean(dj) > 0.02 or np.nanmean(av) > 20:
            kept.append((x1, y1, x2, y2))
    return kept


def image_anchor_masks(img, depth, K, H, W, segs):
    line = np.zeros((H, W), np.uint8)
    for x1, y1, x2, y2 in segs:
        cv2.line(line, (x1, y1), (x2, y2), 1, 3)
    junc = np.zeros((H, W), np.uint8)
    E = np.array(segs, float)
    if len(E):
        ep = np.concatenate([E[:, :2], E[:, 2:]], 0)
        tr = cKDTree(ep)
        for i in range(len(ep)):
            if len(tr.query_ball_point(ep[i], 5)) >= 2:
                cv2.circle(junc, (int(round(ep[i][0])), int(round(ep[i][1]))), 2, 1, -1)
    return line > 0, junc > 0


def cloud_anchor_masks(cloud, edge):
    idx = np.nonzero(edge)[0]
    if len(idx) < 25:
        return edge.copy(), np.zeros(len(cloud), bool)
    segs = _line_ransac(cloud[idx])
    # line support = within 3 cm of any fitted 3D segment (not only inliers)
    line = np.zeros(len(cloud), bool)
    ends = []
    for s in segs:
        P = cloud[idx[s]]
        p0, p1 = P[0], P[-1]
        d = p1 - p0
        L = np.linalg.norm(d)
        if L < 1e-6:
            continue
        d = d / L
        t = (cloud - p0) @ d
        proj = p0 + np.outer(t, d)
        dist = np.linalg.norm(cloud - proj, axis=1)
        line |= (dist < 0.03) & (t > -0.02) & (t < L + 0.02)
        ends += [P[np.argmin(P @ d)], P[np.argmax(P @ d)]]
    junc = np.zeros(len(cloud), bool)
    if len(ends) >= 2:
        ends = np.stack(ends)
        tr = cKDTree(ends)
        tc = cKDTree(cloud)
        for i, js in enumerate(tr.query_ball_point(ends, 0.08)):
            for j in js:
                if j <= i:
                    continue
                mid = 0.5 * (ends[i] + ends[j])
                for k in tc.query_ball_point(mid, 0.03):
                    junc[k] = True
    return line, junc


def strat_sample(uv, n, H, W, seed=0):
    if len(uv) <= n:
        return uv
    rng = np.random.default_rng(seed)
    gx, gy = 6, 4
    cells = (uv[:, 0] // (W / gx)).astype(int) * gy + (uv[:, 1] // (H / gy)).astype(int)
    out = []
    per = max(1, n // (gx * gy))
    for c in np.unique(cells):
        sel = uv[cells == c]
        take = min(per, len(sel))
        out.append(sel[rng.choice(len(sel), take, replace=False)])
    out = np.vstack(out)
    if len(out) > n:
        out = out[rng.choice(len(out), n, replace=False)]
    return out


def run_view(net, d, Tc, name, rows):
    img = d['image']; cloud = d['cloud']; K = d['K']; T = d['T']
    H, W = img.shape[:2]
    e_img = d['edge_img']; edge = d['cloud_edge']
    segs = image_segments(img, np.load(f'idea-stage/pilots/da3_depth/{PAIR}.npy'),
                          K, H, W)
    lineI, juncI = image_anchor_masks(img, None, K, H, W, segs)
    lineC, juncC = cloud_anchor_masks(cloud, edge)
    dr, tgt_g = target_gray(cloud, K, Tc, H, W)
    # target cloud anchors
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
    tgt_line = lineC[edge][ok]
    tgt_junc = juncC[edge][ok]
    # source image anchors
    ys, xs = np.nonzero(e_img)
    srcA = np.stack([xs, ys], 1).astype(float)
    src_line = lineI[ys, xs]
    src_junc = juncI[ys, xs]
    # feature maps once per view
    g0 = torch.from_numpy(img.mean(2))[None, None].float().cuda() / 255.
    g1 = torch.from_numpy(tgt_g)[None, None].float().cuda() / 255.
    with torch.no_grad():
        ret = net.backbone(torch.cat([g0, g1], 0))
        c0, c1 = ret['feats_c'].split(1)
        c0, c1 = net.loftr_coarse(c0, c1, None, None)

        def chn(p):
            return p / (p.norm(dim=0, keepdim=True) + 1e-6)
        F0all = sample_feats(chn(c0[0]), srcA, H, W).cpu().numpy()
        F1all = sample_feats(chn(c1[0]), tgtA, H, W).cpu().numpy()
    # configs
    srcB = srcA[src_line]
    tgtB = tgtA[tgt_line]
    # junctions as anchors: take the junction pixels themselves (they need not
    # coincide with the dense edge map) and the cloud junction points
    ysJ, xsJ = np.nonzero(juncI)
    srcC = np.stack([xsJ, ysJ], 1).astype(float) if len(ysJ) else np.zeros((0, 2))
    jidx = np.nonzero(juncC)[0]
    if len(jidx):
        Yj = cloud[jidx] @ Tc[:3, :3].T + Tc[:3, 3]
        zj = Yj[:, 2]
        uj = K[0, 0] * Yj[:, 0] / zj + K[0, 2]
        vj = K[1, 1] * Yj[:, 1] / zj + K[1, 2]
        okj = (zj > 0.1) & (uj >= 0) & (uj < W) & (vj >= 0) & (vj < H)
        tgtC = np.stack([uj[okj], vj[okj]], 1)
    else:
        tgtC = np.zeros((0, 2))
    if len(srcC) and len(tgtC):
        srcD = np.unique(np.vstack([srcB, srcC]), axis=0)
        tgtD = np.unique(np.vstack([tgtB, tgtC]), axis=0)
    else:
        srcD, tgtD = srcB, tgtB
    nD = min(len(srcD), 4000)
    srcE = strat_sample(srcA, min(len(srcD), nD), H, W)
    tgtE = strat_sample(tgtA, min(len(tgtD), nD), H, W)
    configs = [('A', srcA, tgtA), ('B', srcB, tgtB), ('C', srcC, tgtC),
               ('D', srcD, tgtD), ('E', srcE, tgtE)]
    for tag, suv, tuv in configs:
        if len(suv) < 6 or len(tuv) < 6:
            rows.append(dict(view=name, cfg=tag, nmatch=0, inliers=0, fail='few'))
            continue
        F0 = sample_feats(chn(c0[0]), suv, H, W).cpu().numpy()
        F1 = sample_feats(chn(c1[0]), tuv, H, W).cpu().numpy()
        F0, F1 = l2(F0), l2(F1)
        sim = F0 @ F1.T
        nn01 = sim.argmax(1); nn10 = sim.argmax(0)
        best = sim.max(1); second = np.sort(sim, 1)[:, -2]
        m = (nn10[nn01] == np.arange(len(nn01))) & ((1 - best) < 0.92 * (1 - second))
        su, ti = suv[m], nn01[m]
        if len(su) < 6:
            rows.append(dict(view=name, cfg=tag, nmatch=int(len(su)), inliers=0, fail='match'))
            continue
        tu = tuv[ti]
        Xw = assoc_3d(tu[:, 0], tu[:, 1], cloud, K, Tc, dr, H, W)
        r = pnp(Xw, su, K, T) or dict(inliers=0)
        r = {k: v for k, v in r.items() if k != 'nmatch'}
        rows.append(dict(view=name, cfg=tag, nmatch=int(len(su)), **r))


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
    for name, Tc in views:
        run_view(net, d, Tc, name, rows)
        print(json.dumps([r for r in rows if r['view'] == name]), flush=True)
    json.dump(rows, open(f'idea-stage/pilots/e9_fje_pair{PAIR}.json', 'w'), indent=2)


PAIR = 0
if __name__ == '__main__':
    main()
