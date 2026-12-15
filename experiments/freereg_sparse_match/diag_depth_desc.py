"""Depth-structure descriptor test for sparse targets.

Match image edge pixels to rendered cloud edges using *depth* on both sides
(DA3 monocular depth for the photo, metric render depth for the cloud) instead
of RGB features against depth features.  Descriptor: plane-detrended local
depth patch, normalised by its own scale (so the unknown DA3 scale drops out),
plus the local depth-gradient direction.  GT is used only for scoring.
"""
import sys

import cv2
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, 'idea-stage/pilots')
sys.path.insert(0, 'experiments')
from experiments.freereg_sparse_match.common import anchors, views  # noqa: E402
from e9_ablation import pnp  # noqa: E402


def fill_depth(d):
    d = d.astype(np.float32)
    bad = ~np.isfinite(d) | (d <= 0)
    dd = np.where(bad, 0.0, d)
    for _ in range(8):
        if not bad.any():
            break
        blur = cv2.dilate(dd, np.ones((3, 3), np.float32))
        cnt = cv2.dilate((~bad).astype(np.float32), np.ones((3, 3), np.float32))
        newly = bad & (cnt > 0)
        dd[newly] = blur[newly] / np.maximum(cnt[newly], 1)
        bad = bad & ~newly
    if bad.any():
        good = np.isfinite(d) & (d > 0)
        dd[bad] = float(np.median(d[good])) if good.any() else 1.0
    return dd


def patch_desc(depth, pts, rad=5):
    H, W = depth.shape
    gx = cv2.Sobel(depth, cv2.CV_32F, 1, 0, 3)
    gy = cv2.Sobel(depth, cv2.CV_32F, 0, 1, 3)
    out = []
    for u, v in pts:
        ui, vi = int(round(u)), int(round(v))
        if ui < rad or vi < rad or ui >= W - rad or vi >= H - rad:
            out.append(np.zeros((2 * rad + 1) ** 2 + 2)); continue
        p = depth[vi - rad:vi + rad + 1, ui - rad:ui + rad + 1].astype(np.float64)
        yy, xx = np.mgrid[-rad:rad + 1, -rad:rad + 1]
        A = np.stack([xx.ravel(), yy.ravel(), np.ones(p.size)], 1)
        coef, *_ = np.linalg.lstsq(A, p.ravel(), rcond=None)
        res = (p.ravel() - A @ coef).reshape(p.shape)
        res = res - res.mean()
        s = np.std(res) + 1e-6
        res = res / s
        gdir = np.array([gx[vi, ui], gy[vi, ui]])
        gdir = gdir / (np.linalg.norm(gdir) + 1e-6)
        out.append(np.r_[res.ravel(), gdir])
    X = np.array(out)
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
    return X


def run(pi, view='gt'):
    d = np.load(f'idea-stage/pilots/e5v4/{pi}.npz', allow_pickle=True)
    img = d['image']; cloud = d['cloud']; K = d['K']; T = d['T']
    H, W = img.shape[:2]
    Tc = dict(views(T))[view]
    dr, tgt_g, tgtA, XwA = anchors(cloud, d['cloud_edge'], K, Tc, H, W)
    ys, xs = np.nonzero(d['edge_img'])
    srcA = np.stack([xs, ys], 1).astype(float)
    da3 = np.load(f'idea-stage/pilots/da3_depth/{pi}.npy')
    di = fill_depth(np.where(np.isfinite(da3), da3, np.nan))
    dt = fill_depth(dr)
    Fi = patch_desc(di, srcA)
    Ft = patch_desc(dt, tgtA)
    sim = Fi @ Ft.T
    # rank diagnostic
    Yg = XwA @ T[:3, :3].T + T[:3, 3]
    zg = np.maximum(Yg[:, 2], 1e-6)
    ug = K[0, 0] * Yg[:, 0] / zg + K[0, 2]; vg = K[1, 1] * Yg[:, 1] / zg + K[1, 2]
    dist = np.hypot(srcA[None, :, 0] - ug[:, None], srcA[None, :, 1] - vg[:, None])
    correct = dist <= 5
    has = correct.any(1)
    order = np.argsort(-sim, 0)
    ranks = []
    for j in np.nonzero(has)[0]:
        r = np.empty(len(srcA), int); r[order[:, j]] = np.arange(len(srcA))
        ranks.append(r[correct[j]].min())
    ranks = np.array(ranks)
    print(f'pair {pi} {view}: src {len(srcA)} tgt {len(tgtA)} corr {has.sum()} '
          f'rank<=1 {np.mean(ranks <= 0):.3f} <=10 {np.mean(ranks < 10):.3f} '
          f'<=100 {np.mean(ranks < 100):.3f} median pct {np.median(ranks) / len(srcA):.4f}')
    # mutual + ratio
    nn01 = sim.argmax(1); nn10 = sim.argmax(0)
    best = sim.max(1); second = np.sort(sim, 1)[:, -2]
    m = (nn10[nn01] == np.arange(len(nn01))) & ((1 - best) < 0.92 * (1 - second))
    i = np.nonzero(m)[0]; j = nn01[m]
    Xw = XwA[j]
    Xg = Xw @ T[:3, :3].T + T[:3, 3]; z = np.maximum(Xg[:, 2], 1e-6)
    u = K[0, 0] * Xg[:, 0] / z + K[0, 2]; v = K[1, 1] * Xg[:, 1] / z + K[1, 2]
    prec = float(np.mean(np.hypot(u - srcA[i, 0], v - srcA[i, 1]) <= 5)) if len(i) else float('nan')
    r = pnp(Xw, srcA[i], K, T) if len(i) >= 6 else None
    print(f'  mutual+ratio: n={len(i)} prec {prec:.3f} '
          f"rre {None if r is None else round(r['rre'], 2)} "
          f"rte {None if r is None else round(r['rte_t'], 3)}")
    # target-centric (top-3, 1 per source)
    order_t = np.argsort(-sim, 0)
    kept = {}
    for j in range(sim.shape[1]):
        for i_ in order_t[:3, j]:
            if i_ not in kept:
                kept[i_] = j
    i = np.array(list(kept)); j = np.array([kept[k] for k in kept])
    r = pnp(XwA[j], srcA[i], K, T) if len(i) >= 6 else None
    print(f'  target-centric top3: n={len(i)} '
          f"rre {None if r is None else round(r['rre'], 2)} "
          f"rte {None if r is None else round(r['rte_t'], 3)}")


if __name__ == '__main__':
    for pi in (5, 6, 0):
        for v in ('gt', 'rotx5'):
            run(pi, v)
