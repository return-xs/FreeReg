"""Oracle PnP on the user's 7 hard pairs using supported plane-intersection
points (and, when too few, cluster bbox corners).

GT pose is used only to create the oracle 2D projections; this is an upper
bound on whether the structural primitives are sufficient.
"""
import json
import sys

import cv2
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

sys.path.insert(0, 'idea-stage/pilots')
from primitive_viz_pilot import (load_pair, segment_planes, plane_pair_line,
                                 plane_triple_point, project)  # noqa: E402


def primitive_points(cloud, T, K, use_clusters=True):
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(cloud)
    pc = pc.voxel_down_sample(0.015)
    pts = np.asarray(pc.points)
    tree = cKDTree(pts)
    planes, rest = segment_planes(pts, max_planes=10, dist=0.02, min_pts=200)
    planes = [pl for pl in planes if pl['npts'] >= max(200, 0.02 * len(pts))]
    lo, hi = pts.min(0) - 0.2, pts.max(0) + 0.2
    P3 = []
    for i in range(len(planes)):
        for j in range(i + 1, len(planes)):
            for k in range(j + 1, len(planes)):
                q = plane_triple_point(planes[i], planes[j], planes[k])
                if q is None:
                    continue
                if not (np.all(q >= lo) and np.all(q <= hi)):
                    continue
                d, _ = tree.query(q[None], k=1)
                if d[0] < 0.10:
                    P3.append(q)
    # visible plane-pair line samples: add points along supported lines
    for i in range(len(planes)):
        for j in range(i + 1, len(planes)):
            r = plane_pair_line(planes[i], planes[j])
            if r is None:
                continue
            x0, L = r
            ts = []
            for ax in range(3):
                if abs(L[ax]) > 1e-6:
                    for b in (lo[ax], hi[ax]):
                        t = (b - x0[ax]) / L[ax]
                        q = x0 + t * L
                        if np.all(q >= lo - 1e-6) and np.all(q <= hi + 1e-6):
                            ts.append(t)
            if len(ts) < 2:
                continue
            t0, t1 = min(ts), max(ts)
            if t1 - t0 < 0.10:
                continue
            samp = np.stack([x0 + t * L for t in np.linspace(t0, t1, 20)])
            d, _ = tree.query(samp, k=1)
            if not (np.median(d) < 0.06 and np.mean(d < 0.10) > 0.6):
                continue
            # add a few samples along the line as candidate 3D points
            for t in np.linspace(t0, t1, 6):
                P3.append(x0 + t * L)
    if use_clusters and len(rest) >= 50:
        rp = o3d.geometry.PointCloud()
        rp.points = o3d.utility.Vector3dVector(rest)
        lab = np.array(rp.cluster_dbscan(eps=0.06, min_points=20,
                                         print_progress=False))
        for c in range(lab.max() + 1):
            m = lab == c
            if m.sum() < 80:
                continue
            P = rest[m]
            P3.extend([[x, y, z] for x in (P[:, 0].min(), P[:, 0].max())
                       for y in (P[:, 1].min(), P[:, 1].max())
                       for z in (P[:, 2].min(), P[:, 2].max())])
    return np.array(P3), len(planes)


def _err(R, t, T):
    Rg, tg = T[:3, :3], T[:3, 3]
    re = np.rad2deg(np.arccos(np.clip((np.trace(R.T @ Rg) - 1) / 2, -1, 1)))
    te = np.linalg.norm(t - tg)
    return float(re), float(te)


def pnp_success(X3, uv, K, T, noise=3.0, rng=None, n=None):
    n = min(n or len(X3), len(X3))
    idx = rng.choice(len(X3), size=n, replace=False)
    uv_n = uv[idx] + rng.normal(scale=noise, size=(n, 2))
    if n == 3:
        # minimal P3P: up to 4 solutions; no 4th point to disambiguate
        try:
            ok, rvecs, tvecs = cv2.solveP3P(
                X3[idx].astype(np.float64), uv_n.astype(np.float64),
                K, None, flags=cv2.SOLVEPNP_P3P)
        except Exception:
            return None
        if not ok:
            return None
        sols = []
        for rv, tv in zip(rvecs, tvecs):
            R, _ = cv2.Rodrigues(rv)
            sols.append(_err(R, tv.ravel(), T))
        # success if any solution is within threshold; also return best
        best = min(sols, key=lambda e: e[0] + e[1])
        return (best[0], best[1], len(sols))
    ok, rvec, tvec, inl = cv2.solvePnPRansac(
        X3[idx].astype(np.float64), uv_n.astype(np.float64), K, None,
        flags=cv2.SOLVEPNP_EPNP, reprojectionError=4.0,
        iterationsCount=200, confidence=0.99)
    if not ok or rvec is None:
        return None
    R, _ = cv2.Rodrigues(rvec)
    return (*_err(R, tvec.ravel(), T), int(np.sum(inl)))


def main():
    pairs = json.load(open('idea-stage/pilots/hard7_pairs.json'))
    rng = np.random.default_rng(0)
    out = []
    for p in pairs:
        ds, sc, im, cl = p['ds'], p['scene'], p['image'], p['cloud']
        img, K, cloud, T = load_pair(ds, sc, im, cl)
        P3, nplanes = primitive_points(cloud, T, K)
        rec = dict(pair=p, nplanes=nplanes, npoints=len(P3))
        if len(P3) >= 3:
            u, v, z = project(P3, K, T)
            ok = (z > 0) & (u >= 0) & (u < img.shape[1]) & (v >= 0) & (v < img.shape[0])
            X3 = P3[ok]; uv = np.stack([u[ok], v[ok]], 1)
            rec['n_visible'] = int(ok.sum())
            for n in [3, 4, 6, 8]:
                if len(X3) < n:
                    continue
                res = []
                for _ in range(100):
                    e = pnp_success(X3, uv, K, T, noise=3.0, rng=rng, n=n)
                    res.append(e)
                good = [e for e in res if e is not None]
                succ = sum(1 for e in good if e[0] < 20 and e[1] < 0.5)
                rec[f'n{n}'] = dict(attempts=100, valid=len(good), success=succ,
                                    rate=succ / 100,
                                    rre_med=float(np.median([e[0] for e in good])) if good else None,
                                    rte_med=float(np.median([e[1] for e in good])) if good else None)
        out.append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
    json.dump(out, open('idea-stage/pilots/hard7_oracle_pnp.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
