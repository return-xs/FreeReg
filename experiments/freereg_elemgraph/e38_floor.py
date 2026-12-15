"""E38: mutual help through the SHARED FLOOR (fixed: everything in the camera frame).

E37's same-model size ratio is not a valid depth ratio: apparent size also
depends on the VIEWING GEOMETRY (foreshortening), and the two bins sit at
different positions, so even identical objects project to non-proportional
quads.  (Measured: normalized sides LB 0.22 vs RB 0.32; r=1.335 vs true 1.18.)

What the two bins really share is the FLOOR, and the floor is measurable on the
left bin's side with no appearance assumption:
  * ground plane  <- cloud RANSAC near the LEFT bin's base (no T)
  * right base    <- image base corners (RW) x ground plane  (ray-plane)
  * right top     <- image top corners (RB) x plane at height h
                     h = left bin height above the ground (same-model height)
GT poses are used ONLY to score.
"""
import itertools
import json
import sys

import numpy as np
import cv2

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
import experiments.freereg_elemgraph.e14_nodes as N  # noqa: E402
import experiments.freereg_elemgraph.e31_lines as L  # noqa: E402

rng = np.random.default_rng(0)


def fit_plane(P, thr=0.02, iters=800):
    best, best_n = None, -1
    for _ in range(iters):
        S = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(S[1] - S[0], S[2] - S[0]); nn = np.linalg.norm(n)
        if nn < 1e-9: continue
        n = n / nn
        k = int((np.abs((P - S[0]) @ n) < thr).sum())
        if k > best_n: best_n, best = k, (n, float(n @ S[0]))
    n, p0 = best
    I = P[np.abs(P @ n - p0) < thr]
    c = I.mean(0); _, _, vt = np.linalg.svd(I - c, full_matrices=False)
    n = vt[2] / np.linalg.norm(vt[2]); p0 = float(n @ c)
    if p0 < 0: n, p0 = -n, -p0          # orient toward the camera side
    return n, p0, int((np.abs(P @ n - p0) < thr).sum())


def best_assign(P, C):
    """mean error after the best corner assignment P(k x 3) -> C(m x 3)."""
    k, m = len(P), len(C)
    best = None
    for sub in itertools.permutations(range(m), k):
        e = float(np.mean(np.linalg.norm(P - C[list(sub)], axis=1)))
        if best is None or e < best: best = e
    return best


def main():
    img, cloud, K, T = N.load_pair(0)
    R, t = T[:3, :3], T[:3, 3]
    P2, A = N.ann_image(), N.ann_cloud()
    out = {}

    # ---------- ground plane from the cloud near the LEFT base (no T) ----------
    Lw = A[N.ELEMENTS['LW']['cld']]
    near = cloud[np.linalg.norm(cloud - Lw.mean(0), axis=1) < 0.9]
    n, p0, nin = fit_plane(near)
    n, p0, nin_all = fit_plane(cloud[np.abs(cloud @ n - p0) < 0.10])
    hL = float(np.mean(n @ A[N.ELEMENTS['LB']['cld']].T) - p0)   # left bin height
    n_cam = R @ n
    p0_cam = p0 + float(n_cam @ t)
    out['ground'] = dict(inliers_near=int(nin), inliers_all=int(nin_all),
                         left_height=round(hL, 3),
                         base_plane_rms=round(float(np.sqrt(np.mean((Lw @ n - p0) ** 2))), 4))

    def rays(uv):
        return np.stack([(uv[:, 0] - K[0, 2]) / K[0, 0],
                         (uv[:, 1] - K[1, 2]) / K[1, 1], np.ones(len(uv))], 1)

    def hit(dirs, nc, pc):
        return dirs * (pc / (dirs @ nc))[:, None]

    def score(name, Xest, ref_ids):
        Yr = A[ref_ids] @ R.T + t
        e = best_assign(Xest, Yr)
        c_est, c_ref = Xest.mean(0), Yr.mean(0)
        out[name] = dict(n=int(len(Xest)), est=np.round(Xest, 3).tolist(),
                         cen_err=round(float(np.linalg.norm(c_est - c_ref)), 3),
                         corner_err=round(float(e), 3),
                         depth_est=round(float(c_est[2]), 3), depth_ref=round(float(c_ref[2]), 3))

    # ---------- right base: RW image corners x ground plane ----------
    _, Qb, nb = L.fit_lines(P2, N.ELEMENTS['RW']['img'], img)
    Xb = hit(rays(Qb[:nb]), n_cam, p0_cam)
    score('right_base', Xb, N.ELEMENTS['RW']['cld'])

    # ---------- right top: RB image corners x plane at height h ----------
    _, Qt, nt = L.fit_lines(P2, N.ELEMENTS['RB']['img'], img)
    Xt = hit(rays(Qt[:nt]), n_cam, p0_cam + hL)
    score('right_top', Xt, N.ELEMENTS['RB']['cld'])

    # ---------- left base, same mechanism (sanity: should be very good) ----------
    _, Ql, nl = L.fit_lines(P2, N.ELEMENTS['LW']['img'], img)
    Xl = hit(rays(Ql[:nl]), n_cam, p0_cam)
    score('left_base', Xl, N.ELEMENTS['LW']['cld'])

    print(json.dumps(out, indent=1))
    json.dump(out, open('experiments/freereg_elemgraph/e38_floor.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
