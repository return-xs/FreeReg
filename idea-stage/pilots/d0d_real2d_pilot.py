"""D0d-lite: real image evidence instead of GT-projected 2D points.

The D0 pilot projected 3D candidates with GT and used those projections as 2D
observations, which guarantees a perfect 2D point and made even known-negative
pairs look solvable. Here the 2D observations are *detected* in the image:
  - Shi-Tomasi corners (minDistance 5 px);
  - LSD segment endpoints and pairwise intersections.
A 3D candidate is "detectable" only if a real image feature lies within 5 px of
its GT projection; the 2D observation used for PnP is the detected feature, not
the projection. Association stays oracle (upper bound on geometry), but the
measurement error and the detectability rate are now real.

Per pair we report:
  n_cand, n_detectable, detectability, PnP on detected 2D vs PnP on GT 2D.
The gap between the two is the size of the old leak.
"""
import json

import cv2
import numpy as np
from PIL import Image

ROOT = '/home/data/return/paper_exam/datasets'


def load(p):
    base = f'{ROOT}/{p["ds"]}/data/{p["scene"]}'
    img = np.array(Image.open(f'{base}/{p["image"]}'))
    K = np.loadtxt(f'{base}/camera-intrinsics.txt')
    cloud = np.load(f'{base}/{p["cloud"]}')
    T = np.array(json.load(open('idea-stage/pilots/hard7_meta.json'))[
        f'{p["ds"]}|{p["scene"]}|{p["image"]}|{p["cloud"]}'], float)
    return img, K, cloud, T


def project(X, K, T):
    Y = X @ T[:3, :3].T + T[:3, 3]
    z = Y[:, 2]
    u = K[0, 0] * Y[:, 0] / np.maximum(z, 1e-6) + K[0, 2]
    v = K[1, 1] * Y[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
    return u, v, z


def image_features(img):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    pts = cv2.goodFeaturesToTrack(gray, maxCorners=1500, qualityLevel=0.01,
                                 minDistance=5, blockSize=7)
    pts = pts.reshape(-1, 2) if pts is not None else np.zeros((0, 2))
    edges = cv2.Canny(gray, 60, 160)
    hl = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=40,
                         minLineLength=30, maxLineGap=5)
    ends, inter = [], []
    if hl is not None:
        segs = hl.reshape(-1, 2, 2).astype(float)
        for a, b in segs:
            ends.extend([a, b])
        # intersections of segment pairs (limited)
        n = len(segs)
        if n > 120:
            segs = segs[np.linspace(0, n - 1, 120).astype(int)]
        for i in range(len(segs)):
            for j in range(i + 1, len(segs)):
                p = seg_inter(segs[i][0], segs[i][1], segs[j][0], segs[j][1])
                if p is not None:
                    inter.append(p)
    img_pts = np.vstack([pts, np.array(ends).reshape(-1, 2),
                         np.array(inter).reshape(-1, 2)]) if ends or inter else pts
    return img_pts.astype(float)


def seg_inter(p1, p2, p3, p4):
    d1, d2 = p2 - p1, p4 - p3
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < 1e-6:
        return None
    t = ((p3[0] - p1[0]) * d2[1] - (p3[1] - p1[1]) * d2[0]) / den
    s = ((p3[0] - p1[0]) * d1[1] - (p3[1] - p1[1]) * d1[0]) / den
    if -0.02 <= t <= 1.02 and -0.02 <= s <= 1.02:
        return p1 + t * d1
    return None


def candidates(cloud):
    import open3d as o3d
    from scipy.spatial import cKDTree
    import itertools
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(cloud)
    pc = pc.voxel_down_sample(0.02)
    pts = np.asarray(pc.points)
    tree = cKDTree(pts)
    work = o3d.geometry.PointCloud()
    work.points = o3d.utility.Vector3dVector(pts)
    planes = []
    for _ in range(10):
        if len(work.points) < 200:
            break
        model, inl = work.segment_plane(0.02, 3, 500)
        if len(inl) < 200:
            break
        n = np.array(model[:3], float)
        n /= np.linalg.norm(n)
        d = -float(np.mean(np.asarray(work.points)[inl] @ n))
        planes.append((n, d))
        work = work.select_by_index(inl, invert=True)
    lo, hi = pts.min(0) - 0.2, pts.max(0) + 0.2
    out = []
    for i, j, k in itertools.combinations(range(len(planes)), 3):
        N = np.stack([planes[i][0], planes[j][0], planes[k][0]])
        b = -np.array([planes[i][1], planes[j][1], planes[k][1]])
        if abs(np.linalg.det(N)) < 1e-6:
            continue
        q = np.linalg.solve(N, b)
        if not (np.all(q >= lo) and np.all(q <= hi)):
            continue
        if tree.query(q[None], k=1)[0][0] < 0.10:
            out.append(q)
    # supported pair lines -> endpoints (and a few samples)
    for i, j in itertools.combinations(range(len(planes)), 2):
        L = np.cross(planes[i][0], planes[j][0])
        ln = np.linalg.norm(L)
        if ln < 1e-6:
            continue
        L /= ln
        A = np.stack([planes[i][0], planes[j][0]])
        b = -np.array([planes[i][1], planes[j][1]])
        x0, *_ = np.linalg.lstsq(A, b, rcond=None)
        ts = []
        for ax in range(3):
            if abs(L[ax]) > 1e-6:
                for bb in (lo[ax], hi[ax]):
                    t = (bb - x0[ax]) / L[ax]
                    q = x0 + t * L
                    if np.all(q >= lo - 1e-6) and np.all(q <= hi + 1e-6):
                        ts.append(t)
        if len(ts) < 2:
            continue
        t0, t1 = min(ts), max(ts)
        if t1 - t0 < 0.10:
            continue
        samp = np.stack([x0 + t * L for t in np.linspace(t0, t1, 30)])
        d, _ = tree.query(samp, k=1)
        if np.median(d) < 0.06 and np.mean(d < 0.10) > 0.6:
            for t in np.linspace(t0, t1, 4):
                out.append(x0 + t * L)
    return np.array(out) if out else np.zeros((0, 3))


def pnp(X, uv, K, T, trials=200, noise=0.0, seed=0):
    ok = (uv[:, 0] >= 0) & (uv[:, 0] < 640) & (uv[:, 1] >= 0) & (uv[:, 1] < 480)
    X, uv = X[ok], uv[ok]
    if len(X) < 4:
        return dict(n=len(X), rate=0.0, valid=0)
    rng = np.random.default_rng(seed)
    succ = valid = 0
    for _ in range(trials):
        idx = rng.choice(len(X), size=min(8, len(X)), replace=False)
        uvn = uv[idx] + rng.normal(scale=noise, size=(len(idx), 2)) if noise else uv[idx]
        okp, rvec, tvec, inl = cv2.solvePnPRansac(
            X[idx].astype(np.float64), uvn.astype(np.float64), K, None,
            flags=cv2.SOLVEPNP_EPNP, reprojectionError=6.0,
            iterationsCount=300, confidence=0.99)
        if not okp or rvec is None:
            continue
        valid += 1
        R, _ = cv2.Rodrigues(rvec)
        re = np.rad2deg(np.arccos(np.clip((np.trace(R.T @ T[:3, :3]) - 1) / 2, -1, 1)))
        te = np.linalg.norm(tvec.ravel() - T[:3, 3])
        if re < 20 and te < 0.5:
            succ += 1
    return dict(n=len(X), valid=valid, success=succ, rate=succ / trials)


def main():
    pairs = json.load(open('idea-stage/pilots/hard7_pairs.json'))
    rows = []
    for p in pairs:
        img, K, cloud, T = load(p)
        H, W = img.shape[:2]
        feat = image_features(img)
        X = candidates(cloud)
        if len(X) == 0:
            rows.append(dict(pair=f'{p["scene"]}/{p["image"]}', n_cand=0,
                             detectable=0, rate=0.0))
            continue
        u, v, z = project(X, K, T)
        inb = (z > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        X, u, v = X[inb], u[inb], v[inb]
        uv_gt = np.stack([u, v], 1)
        # nearest real feature within 5 px
        from scipy.spatial import cKDTree
        ft = cKDTree(feat)
        d, nn = ft.query(uv_gt, k=1)
        det = d <= 5.0
        uv_real = feat[nn]
        r_gt = pnp(X, uv_gt, K, T)
        r_real = pnp(X[det], uv_real[det], K, T)
        rows.append(dict(pair=f'{p["scene"]}/{p["image"]}',
                         n_cand=int(len(X)), detectable=int(det.sum()),
                         rate=float(det.mean()),
                         mean_feat_dist=float(d[det].mean()) if det.any() else None,
                         pnp_gt2d=r_gt, pnp_real2d=r_real))
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    json.dump(rows, open('idea-stage/pilots/d0d_real2d.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
