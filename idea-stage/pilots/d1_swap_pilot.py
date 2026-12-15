"""D1-swap: are two same-model instances enough, once identity is unknown?

D1a solved only the *correct* correspondence and reported a unique yaw
minimum. Codex's objection: with 2 correspondences and 4 unknowns (yaw + 3D
translation) the problem is exactly determined, so the swapped assignment
(bin1<->image2, bin2<->image1) may also fit exactly at a different yaw. A
unique minimum under the correct assignment therefore says nothing about
identifiability under unknown identity.

This pilot enumerates both assignments, solves pose for each without using GT
(translation by linear least squares per yaw), and counts:
  - how often the correct assignment wins;
  - how often the swapped assignment is also a low-residual solution with a
    clearly different pose (ambiguous);
for point-retention 100/50/25% and image-centre noise 0/3/5 px.
"""
import itertools
import json

import numpy as np
import cv2
from PIL import Image

ROOT = '/home/data/return/paper_exam/datasets'


def load():
    p = json.load(open('idea-stage/pilots/hard7_pairs.json'))[0]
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
    u = K[0, 0] * Y[:, 0] / z + K[0, 2]
    v = K[1, 1] * Y[:, 1] / z + K[1, 2]
    return np.stack([u, v], 1)


def bins_from_mask(img, K, cloud, T):
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    m = cv2.inRange(hsv, np.array([95, 80, 40]), np.array([135, 255, 255]))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    H, W = img.shape[:2]
    Y = cloud @ T[:3, :3].T + T[:3, 3]
    z = Y[:, 2]
    u = np.round(K[0, 0] * Y[:, 0] / z + K[0, 2]).astype(int)
    v = np.round(K[1, 1] * Y[:, 1] / z + K[1, 2]).astype(int)
    inb = (z > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    ui, vi = np.clip(u, 0, W - 1), np.clip(v, 0, H - 1)
    out = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] <= 3000:
            continue
        sel = inb & (lab[vi, ui] == i)
        X = cloud[sel]
        if len(X) < 100:
            continue
        zz = z[sel]
        X = X[zz <= np.quantile(zz, 0.2) + 0.35]
        if len(X) >= 100:
            out.append(X)
    return out[:2]


def rot_about(axis, th):
    a = axis / np.linalg.norm(axis)
    Kx = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * (Kx @ Kx)


def solve_t_linear(X, uv, R, K):
    """Translation-only linear least squares for fixed R, 2D-3D correspondences.

    (u-cx)*(r3.X + tz) = fx*(r1.X + tx)
    (v-cy)*(r3.X + tz) = fy*(r2.X + ty)
    """
    cx, cy = K[0, 2], K[1, 2]
    fx, fy = K[0, 0], K[1, 1]
    rows, rhs = [], []
    for (Xp, (u, v)) in zip(X, uv):
        r = R @ Xp
        rows.append([-fx, 0, u - cx]); rhs.append(fx * r[0] - (u - cx) * r[2])
        rows.append([0, -fy, v - cy]); rhs.append(fy * r[1] - (v - cy) * r[2])
    A = np.array(rows); b = np.array(rhs)
    t, *_ = np.linalg.lstsq(A, b, rcond=None)
    return t


def fit(X, uv, K, up, yaws):
    best = (1e18, None, None)
    for deg in yaws:
        R = rot_about(up, np.deg2rad(deg))
        t = solve_t_linear(X, uv, R, K)
        p = project(X, K, np.block([[R, t[:, None]], [np.zeros((1, 3)), 1.0]]))
        err = float(np.mean(np.linalg.norm(p - uv, axis=1)))
        if err < best[0]:
            best = (err, deg, t)
    return best


def R_of(up, deg):
    return rot_about(up, np.deg2rad(deg))


def main():
    img, K, cloud, T = load()
    # gravity axis from the largest plane (oriented toward the camera)
    import open3d as o3d
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(cloud)
    work = pc
    bestp = None
    for _ in range(3):
        model, inl = work.segment_plane(0.02, 3, 800)
        if bestp is None or len(inl) > len(bestp[1]):
            bestp = (np.array(model[:3], float), inl)
        work = work.select_by_index(inl, invert=True)
    n, inl = bestp
    n = n / np.linalg.norm(n)
    d = -float(np.mean(cloud[inl] @ n))
    C = -T[:3, :3].T @ T[:3, 3]
    if n @ C + d < 0:
        n = -n
    up = n

    Ps = bins_from_mask(img, K, cloud, T)
    assert len(Ps) == 2, len(Ps)
    yaws = np.arange(0.25, 360, 0.5)
    rng = np.random.default_rng(0)
    rows = []
    for frac in (1.0, 0.5, 0.25):
        for noise in (0.0, 3.0, 5.0):
            wins = amb = 0
            rres, sres, gap = [], [], []
            trials = 40
            for _ in range(trials):
                cs = []
                for P in Ps:
                    k = max(20, int(len(P) * frac))
                    idx = rng.choice(len(P), size=k, replace=False)
                    cs.append(P[idx].mean(0))
                cs = np.array(cs)
                uv_true = project(cs, K, T) + rng.normal(scale=noise, size=(2, 2)) \
                    if noise else project(cs, K, T)
                # correct assignment
                e0, d0, t0 = fit(cs, uv_true, K, up, yaws)
                # swapped assignment
                e1, d1, t1 = fit(cs, uv_true[[1, 0]], K, up, yaws)
                rres.append(e0); sres.append(e1)
                gap.append(e1 - e0)
                if e0 < e1:
                    wins += 1
                # pose difference between the two solutions
                R0, R1 = R_of(up, d0), R_of(up, d1)
                re = np.rad2deg(np.arccos(np.clip((np.trace(R0.T @ R1) - 1) / 2, -1, 1)))
                te = float(np.linalg.norm(t0 - t1))
                if e1 < 5.0 and (re > 20 or te > 0.5):
                    amb += 1
            rows.append(dict(frac=frac, noise=noise, trials=trials,
                             correct_wins=wins, ambiguous=amb,
                             mean_err_correct=float(np.mean(rres)),
                             mean_err_swap=float(np.mean(sres)),
                             mean_gap=float(np.mean(gap))))
            print(json.dumps(rows[-1]), flush=True)
    json.dump(rows, open('idea-stage/pilots/d1_swap.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
