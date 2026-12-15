"""E11: depth-structure front-end for sparse rendered targets.

Both sides are depth images here: the photo's monocular depth (DA3, unknown
scale) and the cloud's metric render.  Descriptor = plane-detrended local depth
patch (radius 20, scale-normalised) + depth-gradient orientation/magnitude.
The patch is large because sparse targets live on smooth surfaces; at r=12-20
the correct source rises from rank ~10000/18000 (EfficientLoFTR) to rank ~10-200.

Assignment: one source per target (target-centric), de-duplicated per source,
then keep the top-N by similarity.  Pose: legacy SQPNP RANSAC (20k iters) and
soft-L1 reprojection refit.
"""
import json
import sys

import cv2
import numpy as np

sys.path.insert(0, 'idea-stage/pilots')
sys.path.insert(0, 'experiments')
from experiments.freereg_sparse_match.common import anchors, views  # noqa: E402
from experiments.freereg_sparse_match.diag_depth_desc import fill_depth  # noqa: E402
from e9_pointline import fit_pose  # noqa: E402
from e8_pnp_probe import pose_err  # noqa: E402


def desc(depth, pts, rad=20):
    H, W = depth.shape
    gx = cv2.Sobel(depth, cv2.CV_32F, 1, 0, 3)
    gy = cv2.Sobel(depth, cv2.CV_32F, 0, 1, 3)
    out = []
    for u, v in pts:
        ui, vi = int(round(u)), int(round(v))
        if ui < rad or vi < rad or ui >= W - rad or vi >= H - rad:
            out.append(np.zeros((2 * rad + 1) ** 2 + 3)); continue
        p = depth[vi - rad:vi + rad + 1, ui - rad:ui + rad + 1].astype(np.float64)
        yy, xx = np.mgrid[-rad:rad + 1, -rad:rad + 1]
        A = np.stack([xx.ravel(), yy.ravel(), np.ones(p.size)], 1)
        coef, *_ = np.linalg.lstsq(A, p.ravel(), rcond=None)
        res = (p.ravel() - A @ coef).reshape(p.shape)
        res -= res.mean(); res /= (np.std(res) + 1e-6)
        g = np.array([gx[vi, ui], gy[vi, ui]]); mag = np.linalg.norm(g)
        th = np.arctan2(g[1], g[0]) if mag > 1e-9 else 0.0
        out.append(np.r_[res.ravel(), np.cos(2 * th), np.sin(2 * th),
                         min(mag / (abs(depth[vi, ui]) + 1e-3), 5)])
    X = np.array(out)
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
    return X


def pnp_legacy(K, Xw, uv, iters=20000):
    cv2.setRNGSeed(0)
    ok, rvec, tvec, inl = cv2.solvePnPRansac(
        Xw.astype(np.float64), uv.astype(np.float64), K, None,
        reprojectionError=8.0, iterationsCount=iters, confidence=0.9999,
        flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        return None
    R, _ = cv2.Rodrigues(rvec)
    Tn = np.eye(4); Tn[:3, :3] = R; Tn[:3, 3] = tvec.ravel()
    return Tn


def run(pi, topn=(20, 50, 100)):
    d = np.load(f'idea-stage/pilots/e5v4/{pi}.npz', allow_pickle=True)
    img = d['image']; cloud = d['cloud']; K = d['K']; T = d['T']
    H, W = img.shape[:2]
    da3 = np.load(f'idea-stage/pilots/da3_depth/{pi}.npy')
    di = fill_depth(np.where(np.isfinite(da3), da3, np.nan))
    src = np.stack(np.nonzero(d['edge_img'])[::-1], 1).astype(float)
    Fi = desc(di, src)
    rows = []
    for name, Tc in views(T):
        dr, tg, tgt, Xw = anchors(cloud, d['cloud_edge'], K, Tc, H, W)
        Ft = desc(fill_depth(dr), tgt)
        sim = Fi @ Ft.T
        order = np.argsort(-sim, 0)
        i = order[0]; j = np.arange(sim.shape[1]); sc = sim[i, j]
        best = np.full(len(src), -1); bs = np.full(len(src), -1.0)
        for t_, s_ in zip(j, sc):
            si = i[t_]
            if s_ > bs[si]:
                bs[si] = s_; best[si] = t_
        srcu = np.nonzero(best >= 0)[0]; tgtu = best[srcu]; su = bs[srcu]
        o = np.argsort(-su)
        for n in topn:
            sel = o[:n]
            uv = src[srcu[sel]]; X = Xw[tgtu[sel]]
            row = dict(view=name, topn=n, ncand=len(sel))
            Tn = pnp_legacy(K, X, uv)
            if Tn is None:
                row['fail'] = 'pnp'; rows.append(row); continue
            rre, rte = pose_err(T, Tn)
            row.update(rre=float(rre), rte_t=float(np.linalg.norm(Tn[:3, 3] - T[:3, 3])))
            rr = fit_pose(K, X, uv)
            if rr is not None:
                row.update(rre_ref=float(pose_err(T, rr[0])[0]),
                           rte_t_ref=float(np.linalg.norm(rr[0][:3, 3] - T[:3, 3])))
            rows.append(row)
        print(json.dumps([r for r in rows if r['view'] == name]), flush=True)
    json.dump(rows, open(f'experiments/freereg_sparse_match/e11_pair{pi}.json', 'w'),
              indent=2)
    return rows


if __name__ == '__main__':
    for pi in (int(x) for x in sys.argv[1:]) if len(sys.argv) > 1 else range(7):
        run(pi)
