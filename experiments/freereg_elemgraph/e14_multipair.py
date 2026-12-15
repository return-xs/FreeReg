"""E14 step 3: 7 pairs x 4 candidate poses, pose-free cloud elements.

Cloud elements are found from the raw cloud only (RANSAC planes -> rectangles),
no pose involved.  The image side is the projection of those elements at the
candidate pose plus a depth lift -- an oracle-2D diagnostic (the truth is used
to place the 2D elements, as the user asked), NOT an automatic image detector.

Two depth sources, which answer different questions:
  render : depth rendered at the candidate pose Tc.  The lifted elements are then
           consistent with Tc, so a correct estimator reproduces Tc.  Reported
           against the TRUE T, this shows whether the estimator can IMPROVE on a
           wrong candidate (cand_err -> est_err) or is a no-op on it.
  da3    : monocular depth.  Candidate-free: the estimate does not depend on any
           candidate, so the 4 candidates collapse to one run per pair.

FPS = pairs per second (pair throughput, the project's FPS metric).
"""
import json
import sys
import time

import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
sys.path.insert(0, 'experiments')
import experiments.freereg_elemgraph.e14_nodes as N  # noqa: E402
import experiments.freereg_elemgraph.e14_match as M  # noqa: E402
import experiments.freereg_elemgraph.e14_mit76 as D  # noqa: E402
import experiments.freereg_sparse_match.diag_planes_depth as dpd  # noqa: E402
from experiments.freereg_sparse_match.common import views  # noqa: E402


def rect_of(e):
    n_, c = e['n'], e['c']
    e1 = np.cross(n_, [0, 0, 1.0])
    if np.linalg.norm(e1) < 1e-3:
        e1 = np.cross(n_, [0, 1.0, 0])
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(n_, e1)
    w, h = e['w'], e['h']
    return np.array([c - w / 2 * e1 - h / 2 * e2, c + w / 2 * e1 - h / 2 * e2,
                     c + w / 2 * e1 + h / 2 * e2, c - w / 2 * e1 + h / 2 * e2])


def detect_cloud_elements(cloud, top=5, min_inliers=600):
    pls = dpd.ransac_planes(cloud, 0.02, min_inliers, 600, 10)
    rows = []
    for n, d, cnt in pls:
        m = np.abs(cloud @ n + d) < 0.02
        P = cloud[m]
        if len(P) < min_inliers:
            continue
        e1 = np.cross(n, [0, 0, 1.0])
        if np.linalg.norm(e1) < 1e-3:
            e1 = np.cross(n, [0, 1.0, 0])
        e1 = e1 / np.linalg.norm(e1)
        e2 = np.cross(n, e1)
        A = np.stack([P @ e1, P @ e2], 1)
        lo, hi = np.percentile(A, 2, axis=0), np.percentile(A, 98, axis=0)
        w, h = hi - lo
        if w < 0.08 or h < 0.08:
            continue
        c2 = (lo + hi) / 2
        c = c2[0] * e1 + c2[1] * e2
        c = c + (-d - n @ c) * n          # put the centroid on the plane
        rows.append((len(P), dict(type='quad', c=c, n=n,
                                  w=float(w), h=float(h), aspect=min(w, h) / max(w, h),
                                  corners=None, idx=np.nonzero(m)[0])))
    rows.sort(key=lambda r: -r[0])
    return [r[1] for r in rows[:top]]


def visible_nodes(cloud, els, codes, K, Tc, depth, H, W, min_pts=150, depth_is_relative=False):
    """Node = the VISIBLE part of an element: its centroid is the mean of the
    visible surface points, in the world frame and in the camera frame.

    Using the element's full rectangle clipped to the image breaks the node
    correspondence (a clipped patch has a different centroid), and requiring all
    corners inside discarded every element (the planes are 1-3 m and do not fit
    a 640x480 view).  Averaging the *same* visible point set on both sides keeps
    the correspondence exact and is much more robust than corners.
    """
    Y = cloud @ Tc[:3, :3].T + Tc[:3, 3]
    z = Y[:, 2]
    u = K[0, 0] * Y[:, 0] / np.maximum(z, 1e-6) + K[0, 2]
    v = K[1, 1] * Y[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
    ok = (z > 0.1) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    ui = np.clip(np.round(u).astype(int), 0, W - 1)
    vi = np.clip(np.round(v).astype(int), 0, H - 1)
    d_at = depth[vi, ui]
    if depth_is_relative:
        # monocular depth is only defined up to a scale: estimate it from the
        # overlap (a standard robust ratio), then the visibility test is metric
        good = ok & np.isfinite(d_at) & (d_at > 0.05)
        if good.sum() < 100:
            return None
        s0 = float(np.median(z[good] / d_at[good]))
        depth = depth * s0
        d_at = depth[vi, ui]
    ok &= np.isfinite(d_at) & ~(z > d_at + 0.05)                     # visibility
    out = {}
    for c in codes:
        idx = els[c]['idx']
        sel = idx[ok[idx]]
        if len(sel) < min_pts:
            continue
        zd = depth[vi[sel], ui[sel]]
        cam = np.stack([(u[sel] - K[0, 2]) / K[0, 0] * zd,
                        (v[sel] - K[1, 2]) / K[1, 1] * zd, zd], 1)
        out[c] = dict(type='quad', c=cam.mean(0), n=None, aspect=None,
                      corners=cam, uv=np.stack([u[sel], v[sel]], 1),
                      cond=1.0, corners_reliable=False,
                      c_world=cloud[sel].mean(0),
                      n_vis=int(len(sel)))
    return out if len(out) >= 2 else None


def run(depth_mode, n_pairs=7):
    rows = []
    for pi in range(n_pairs):
        try:
            img, cloud, K, T = N.load_pair(pi)
        except Exception as e:  # noqa: BLE001
            print('skip', pi, e); continue
        H, W = img.shape[:2]
        els = detect_cloud_elements(cloud)
        if len(els) < 3:
            print('pair', pi, 'elements', len(els)); continue
        codes = [f'E{k}' for k in range(len(els))]
        cld = dict(zip(codes, els))
        if depth_mode == 'da3':
            dpath = f'idea-stage/pilots/da3_depth/{pi}.npy'
            depth = D.fill_depth(np.where(np.isfinite(np.load(dpath)), np.load(dpath), np.nan))
            ni = visible_nodes(cloud, cld, codes, K, T, depth, H, W, depth_is_relative=True)
            if ni is None:
                print('pair', pi, 'da3 no nodes'); continue
            used = sorted(ni)
            Xi = np.array([ni[c]['c_world'] for c in used])
            Yi = np.array([ni[c]['c'] for c in used])
            t0 = time.time()
            s, R, t = M.umeyama(Xi, Yi)
            ms = (time.time() - t0) * 1e3
            re, rte, rce = M.pose_err(R, t, T, s)
            rows.append(dict(pair=pi, view='da3', n_elem=len(used), rre=round(re, 2),
                             rte=round(rte, 3), rce=round(rce, 3), s=round(float(s), 3),
                             cand_rre=0.0, cand_rte=0.0, t_ms=round(ms, 2),
                             pass_=bool(re <= 5 and rte <= 0.1)))
            print(pi, 'da3', rows[-1])
        else:
            for name, Tc in views(T):
                depth = D.dense_depth(cloud, K, Tc, H, W)
                ni = visible_nodes(cloud, cld, codes, K, Tc, depth, H, W)
                if ni is None:
                    continue
                used = sorted(ni)
                Xi = np.array([ni[c]['c_world'] for c in used])
                Yi = np.array([ni[c]['c'] for c in used])
                t0 = time.time()
                s, R, t = M.umeyama(Xi, Yi)
                ms = (time.time() - t0) * 1e3
                re, rte, rce = M.pose_err(R, t, T, s)
                cre, crte, _ = M.pose_err(Tc[:3, :3], Tc[:3, 3], T, 1.0)
                rows.append(dict(pair=pi, view=name, n_elem=len(used), rre=round(re, 2),
                                 rte=round(rte, 3), rce=round(rce, 3), s=round(float(s), 3),
                                 cand_rre=round(cre, 2), cand_rte=round(crte, 3),
                                 t_ms=round(ms, 2), pass_=bool(re <= 5 and rte <= 0.1)))
                print(pi, name, rows[-1])
    return rows


def summarize(rows):
    if not rows:
        return {}
    re = np.array([r['rre'] for r in rows])
    rte = np.array([r['rte'] for r in rows])
    ms = np.array([r['t_ms'] for r in rows])
    return dict(n=len(rows), rre_median=round(float(np.median(re)), 2),
                rre_p90=round(float(np.percentile(re, 90)), 2),
                rte_median=round(float(np.median(rte)), 3),
                rte_p90=round(float(np.percentile(rte, 90)), 3),
                pass_rate=round(float(np.mean((re <= 5) & (rte <= 0.1))), 2),
                median_ms=round(float(np.median(ms)), 2),
                pair_fps=round(float(1000.0 / max(np.median(ms), 1e-6)), 1))


if __name__ == '__main__':
    out = {}
    for mode in ('render', 'da3'):
        rows = run(mode)
        out[mode] = dict(rows=rows, summary=summarize(rows))
        print(mode, json.dumps(out[mode]['summary']))
    json.dump(out, open('experiments/freereg_elemgraph/e14_multipair.json', 'w'), indent=2)
