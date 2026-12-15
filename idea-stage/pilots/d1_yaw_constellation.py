"""D1: how many instances are needed to pin the yaw?

The vertex tests showed that a single instance is symmetric and that short
visible arcs make circle fits ill-conditioned (mit_76 bin1: 48 deg of arc ->
r=0.50 m for a ~0.23 m bin). The human instead uses the *constellation*: two
bins of different size between a wall, a door, a board. This pilot asks whether
that constellation is enough to fix the remaining unknown.

Setup (diagnostic): nodes are 3D landmarks (instance centroids + supported
plane-triple corners) and their GT projections. With GT correspondences known,
sweep yaw about the gravity axis, solve the 3D translation by least squares at
each yaw, and count yaw values whose mean reprojection error is below 2 px.
A unique minimum means the constellation fixes the pose; several minima mean
the layout is still symmetric.

We report n = 2..N nodes (the strongest ones) so the result is a curve:
how many instances are needed.
"""
import json
import itertools

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
from PIL import Image
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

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
    u = K[0, 0] * Y[:, 0] / np.maximum(z, 1e-6) + K[0, 2]
    v = K[1, 1] * Y[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
    return u, v, z


def floor_up(cloud, T):
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(cloud)
    best = None
    work = pc
    for _ in range(4):
        model, inl = work.segment_plane(0.02, 3, 800)
        if best is None or len(inl) > len(best[1]):
            best = (np.array(model[:3], float), inl)
        work = work.select_by_index(inl, invert=True)
        if len(work.points) < 300:
            break
    n, inl = best
    n = n / np.linalg.norm(n)
    d = -float(np.mean(np.asarray(cloud)[inl] @ n))
    C = -T[:3, :3].T @ T[:3, 3]
    if n @ C + d < 0:
        n, d = -n, -d
    return n


def rot_about(axis, th):
    a = axis / np.linalg.norm(axis)
    Kx = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * (Kx @ Kx)


def reproj(X, R, t, K):
    Y = X @ R.T + t
    z = Y[:, 2]
    return np.stack([K[0, 0] * Y[:, 0] / z + K[0, 2],
                     K[1, 1] * Y[:, 1] / z + K[1, 2]], 1), z


def score_at(X, uv, K, R, t0):
    def f(t):
        p, z = reproj(X, R, t, K)
        r = p - uv
        r[z <= 0.1] = 50.0
        return r.ravel()
    out = least_squares(f, t0, method='lm', max_nfev=60)
    p, z = reproj(X, R, out.x, K)
    err = np.linalg.norm(p - uv, axis=1)
    return float(np.mean(err)), out.x


def main():
    img, K, cloud, T = load()
    up = floor_up(cloud, T)
    # --- nodes: bins + supported plane-triple corners (same extraction as the
    # primitive pilot, but we only need their 3D centres) ---
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    m = cv2.inRange(hsv, np.array([95, 80, 40]), np.array([135, 255, 255]))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    nlab, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    H, W = img.shape[:2]
    u, v, z = project(cloud, K, T)
    inb = (z > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    ui = np.clip(np.round(u).astype(int), 0, W - 1)
    vi = np.clip(np.round(v).astype(int), 0, H - 1)
    nodes = []
    for i in range(1, nlab):
        if stats[i, cv2.CC_STAT_AREA] <= 3000:
            continue
        sel = inb & (lab[vi, ui] == i)
        X = cloud[sel]
        if len(X) < 100:
            continue
        zz = z[sel]
        X = X[zz <= np.quantile(zz, 0.2) + 0.35]
        if len(X) < 100:
            continue
        nodes.append(dict(name=f'bin{i}', X=X.mean(0), w=len(X)))
    # planes and their triple points
    work = o3d.geometry.PointCloud()
    work.points = o3d.utility.Vector3dVector(cloud)
    pts = np.asarray(cloud)
    tree = cKDTree(pts)
    planes = []
    for _ in range(8):
        if len(work.points) < 300:
            break
        model, inl = work.segment_plane(0.02, 3, 800)
        if len(inl) < 250:
            break
        n = np.array(model[:3], float)
        n /= np.linalg.norm(n)
        d = -float(np.mean(np.asarray(work.points)[inl] @ n))
        planes.append((n, d))
        work = work.select_by_index(inl, invert=True)
    lo, hi = pts.min(0) - 0.2, pts.max(0) + 0.2
    tp = []
    for i, j, k in itertools.combinations(range(len(planes)), 3):
        N = np.stack([planes[i][0], planes[j][0], planes[k][0]])
        b = -np.array([planes[i][1], planes[j][1], planes[k][1]])
        if abs(np.linalg.det(N)) < 1e-6:
            continue
        q = np.linalg.solve(N, b)
        if not (np.all(q >= lo) and np.all(q <= hi)):
            continue
        dmin, _ = tree.query(q[None], k=1)
        if dmin[0] < 0.10:
            tp.append(q)
    for i, q in enumerate(tp):
        nodes.append(dict(name=f'corner{i}', X=q, w=10 ** 6))
    uu, vv, zz = project(np.stack([n['X'] for n in nodes]), K, T)
    keep = []
    for n, a, b, c in zip(nodes, uu, vv, zz):
        n['uv'] = np.array([a, b])
        # an image-observable landmark: projects inside the frame
        if c > 0.3 and 0 <= a < W and 0 <= b < H:
            keep.append(n)
    nodes = []
    for n in keep:                       # dedupe: 20 cm
        if all(np.linalg.norm(n['X'] - m['X']) > 0.20 for m in nodes):
            nodes.append(n)
    print('nodes:', [(n['name'], np.round(n['uv'], 1).tolist()) for n in nodes])

    # --- yaw sweep for increasing n: instances first, then corners ---
    order = ([i for i, nd in enumerate(nodes) if nd['name'].startswith('bin')] +
             [i for i, nd in enumerate(nodes) if not nd['name'].startswith('bin')])
    results = []
    for n in range(2, min(len(nodes), 6) + 1):
        idx = order[:n]
        X = np.stack([nodes[i]['X'] for i in idx])
        uv = np.stack([nodes[i]['uv'] for i in idx])
        yaws = np.arange(0, 360, 0.5)
        scores = []
        for deg in yaws:
            R = rot_about(up, np.deg2rad(deg)) @ T[:3, :3]
            s, _ = score_at(X, uv, K, R, T[:3, 3])
            scores.append(s)
        scores = np.array(scores)
        # local minima on the circular curve
        sm = np.roll(scores, 1); sp = np.roll(scores, -1)
        is_min = (scores <= sm) & (scores <= sp)
        min_idx = np.nonzero(is_min)[0]
        order_m = min_idx[np.argsort(scores[min_idx])]
        # keep distinct minima (>5 deg apart), report best and runner-up
        distinct = []
        for i in order_m:
            if all(min(abs(yaws[i] - yaws[j] + 180) % 360 - 180, 360 -
                       abs(yaws[i] - yaws[j] + 180) % 360 - 180) > 5
                   for j in distinct):
                distinct.append(i)
        top = [dict(yaw=float(yaws[i]), score=float(scores[i]))
               for i in distinct[:3]]
        results.append(dict(n=int(n), names=[nodes[i]['name'] for i in idx],
                            score_at_true=float(scores[0]),
                            minima=top,
                            second_gap=float(top[1]['score'] - top[0]['score'])
                            if len(top) > 1 else None))
        print(results[-1])

    # --- plot the score curves ---
    fig, ax = plt.subplots(figsize=(8, 4))
    for r in results:
        idx = [i for i, nd in enumerate(nodes) if nd['name'] in r['names']]
        X = np.stack([nodes[i]['X'] for i in idx])
        uv = np.stack([nodes[i]['uv'] for i in idx])
        yaws = np.arange(0, 360, 1.0)
        sc = []
        for deg in yaws:
            R = rot_about(up, np.deg2rad(deg)) @ T[:3, :3]
            s, _ = score_at(X, uv, K, R, T[:3, 3])
            sc.append(s)
        ax.plot(yaws, sc, label=(f"n={r['n']} "
                                 f"(gap2={r['second_gap']:.0f}px)"
                                 if r['second_gap'] is not None
                                 else f"n={r['n']} (unique)"))
    ax.set_yscale('log'); ax.set_xlabel('yaw (deg)'); ax.set_ylabel('mean reproj err (px)')
    ax.set_title('mit_76: yaw ambiguity vs number of constellation nodes')
    ax.legend(fontsize=7); ax.grid(alpha=.3)
    plt.tight_layout()
    plt.savefig('idea-stage/pilots/primitives_filtered/mit76_d1_yaw.png', dpi=160)
    plt.close(fig)
    json.dump(results, open('idea-stage/pilots/d1_yaw.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
