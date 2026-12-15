"""Fair sensitivity test of the edge-support score around the GT pose.

Codex critique of the first version: orbit candidates and translations are not
comparable (different families, different induced image displacement, orbit does
not even contain the GT orientation).  Here every perturbation is applied to
the GT pose itself and difficulty is matched by the induced median reprojection
displacement of the crease points:

  rotation  : rotate the camera in place about its own x / y axis by +-d deg
              (camera centre fixed: t' = R_cam @ t)
  translation: shift the camera along its own x / y / z axis by s metres
              (t' = t + s_cam), with s = d_med * tan(d) for the matched sweep

Support is computed exactly as in e7_candidate_rank_v3: visible crease points
only, distance to the object-only image edge map, <=5 px.
"""
import json
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, 'idea-stage/pilots')
import cn_crossmodal_pilot as P  # noqa: E402


def rot_axis(axis, deg):
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    th = np.deg2rad(deg)
    Kx = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * (Kx @ Kx)


def support(cloud, edge_pts, K, T, e_img, H, W, tree):
    Y = edge_pts @ T[:3, :3].T + T[:3, 3]
    z = Y[:, 2]
    u = K[0, 0] * Y[:, 0] / np.maximum(z, 1e-6) + K[0, 2]
    v = K[1, 1] * Y[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
    ok = (z > 0.1) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    if ok.sum() < 20:
        return np.nan, np.nan
    ui = np.clip(np.round(u).astype(int), 0, W - 1)
    vi = np.clip(np.round(v).astype(int), 0, H - 1)
    dr = P.render_depth(cloud, K, T, H, W, splat=2)
    vis = ~(np.isfinite(dr[vi, ui]) & (z > dr[vi, ui] + 0.05))
    sel = ok & vis
    if sel.sum() < 20:
        return np.nan, np.nan
    d, _ = tree.query(np.stack([u[sel], v[sel]], 1), k=1)
    return float(np.mean(d <= 5)), float(sel.sum())


def main():
    pairs = json.load(open('idea-stage/pilots/hard7_pairs.json'))
    rows = []
    for pi, p in enumerate(pairs):
        d = np.load(f'idea-stage/pilots/e5v3/{pi}.npz', allow_pickle=True)
        cloud = d['cloud']; K = d['K']; T = d['T']; H, W = d['image'].shape[:2]
        E = cloud[d['cloud_edge']]
        ep = np.stack(np.nonzero(d['edge_img'])[::-1], 1)
        if len(E) < 20 or len(ep) < 50:
            continue
        tree = cKDTree(ep)
        base, nvis = support(cloud, E, K, T, e_img=d['edge_img'], H=H, W=W, tree=tree)
        if not np.isfinite(base):
            continue
        Y = E @ T[:3, :3].T + T[:3, 3]
        z = Y[:, 2]
        u0 = K[0, 0] * Y[:, 0] / z + K[0, 2]
        v0 = K[1, 1] * Y[:, 1] / z + K[1, 2]
        d_med = float(np.median(z[(z > 0.1)]))
        out = dict(pair=pi, base=base, n_vis=int(nvis), d_med=d_med, rot=[], trans=[])
        # rotation in place (+- deg about camera x and y)
        for deg in (1, 2, 5, 10, 20):
            vals = []
            for axis in ((1, 0, 0), (0, 1, 0)):
                for sgn in (-1, 1):
                    Rc = rot_axis(axis, sgn * deg)
                    Tc = np.eye(4); Tc[:3, :3] = Rc @ T[:3, :3]; Tc[:3, 3] = Rc @ T[:3, 3]
                    s, nv = support(cloud, E, K, Tc, d['edge_img'], H, W, tree)
                    Yc = E @ Tc[:3, :3].T + Tc[:3, 3]
                    zc = Yc[:, 2]
                    uc = K[0, 0] * Yc[:, 0] / zc + K[0, 2]
                    vc = K[1, 1] * Yc[:, 1] / zc + K[1, 2]
                    both = (zc > 0.1) & (z > 0.1)
                    disp = float(np.median(np.hypot(uc[both] - u0[both], vc[both] - v0[both])))
                    vals.append((s, disp))
            out['rot'].append(dict(deg=deg, support=float(np.nanmean([x[0] for x in vals])),
                                   disp=float(np.nanmean([x[1] for x in vals]))))
        # translation along camera axes, displacement-matched to rotation
        for deg in (1, 2, 5, 10, 20):
            s_m = d_med * np.tan(np.deg2rad(deg))
            vals = []
            for ax in range(3):
                for sgn in (-1, 1):
                    sc = np.zeros(3); sc[ax] = sgn * s_m
                    Tc = T.copy(); Tc[:3, 3] = T[:3, 3] + sc
                    s, nv = support(cloud, E, K, Tc, d['edge_img'], H, W, tree)
                    Yc = E @ Tc[:3, :3].T + Tc[:3, 3]
                    zc = Yc[:, 2]
                    uc = K[0, 0] * Yc[:, 0] / zc + K[0, 2]
                    vc = K[1, 1] * Yc[:, 1] / zc + K[1, 2]
                    both = (zc > 0.1) & (z > 0.1)
                    disp = float(np.median(np.hypot(uc[both] - u0[both], vc[both] - v0[both])))
                    vals.append((s, disp))
            out['trans'].append(dict(deg=deg, shift=s_m,
                                     support=float(np.nanmean([x[0] for x in vals])),
                                     disp=float(np.nanmean([x[1] for x in vals]))))
        rows.append(out)
        print(json.dumps(out), flush=True)
    json.dump(rows, open('idea-stage/pilots/e7_sensitivity_fair.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
