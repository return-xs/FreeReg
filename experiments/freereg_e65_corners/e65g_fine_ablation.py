"""E65g: 3x2x2 fine-pose ablation (patch size x matcher x weighting).

Patch sizes 32/48/64 px, matchers ZNCC (per-patch 2-D shift on depth) and
point-to-plane ICP, weights uniform vs inverse-uncertainty.  Scale is FROZEN
from an independent log-depth-ratio statistic (E65f); only SE(3) is optimised.

Baselines: no refinement, scale-only.
"""
import sys

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
sys.path.insert(0, '/home/data/return/paper_exam/MatchAnything')

from experiments.freereg_elemgraph import e14_mit76 as E14, e14_match as M  # noqa: E402
from experiments.freereg_multiedge.common import load_pair, backproject  # noqa: E402

CODES = ['LB', 'RB', 'LW', 'RW', 'WC']
H, W = 480, 640


def pose_err(T_gt, R, t, s=1.0):
    return M.pose_err(R, t, T_gt, s)[:2]


def render(cloud, s, R, t, K):
    Y = s * (cloud @ R.T) + t
    z = Y[:, 2]
    u = np.round(K[0, 0] * Y[:, 0] / np.maximum(z, 1e-6) + K[0, 2]).astype(int)
    v = np.round(K[1, 1] * Y[:, 1] / np.maximum(z, 1e-6) + K[1, 2]).astype(int)
    ok = (z > 0.2) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    d = np.full((H, W), np.inf, np.float32)
    np.minimum.at(d, (v[ok], u[ok]), z[ok])
    d[~np.isfinite(d)] = 0
    # small holes: dense render for patch matching (3 px inpaint)
    msg = (d <= 0).astype(np.uint8)
    filled = cv2.inpaint(d.astype(np.float32), msg, 3, cv2.INPAINT_NS)
    small = cv2.morphologyEx(msg, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    out = np.where(small > 0, 0.0, filled).astype(np.float32)
    return out


def zncc(a, b):
    a = a - a.mean(); b = b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum()) + 1e-9
    return float((a * b).sum() / den)


def zncc_shift(patch_c, patch_d, max_shift=6):
    best = (-2, 0, 0)
    P = patch_c.shape[0]
    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            ys0 = max(0, dy); xs0 = max(0, dx)
            ys1 = P + min(0, dy); xs1 = P + min(0, dx)
            a = patch_c[ys0:ys1, xs0:xs1]
            b = patch_d[ys0 - dy:ys1 - dy, xs0 - dx:xs1 - dx]
            if a.shape[0] < 8 or a.shape[1] < 8:
                continue
            v = zncc(a, b)
            if v > best[0]:
                best = (v, dy, dx)
    return best


def apply_shift(T, R0, t0, dxs, dys, zs, w, fx, fy):
    """Weighted camera-frame translation correction from 2-D patch shifts."""
    dx = float(np.sum(w * np.array(dxs)) / (np.sum(w) + 1e-9))
    dy = float(np.sum(w * np.array(dys)) / (np.sum(w) + 1e-9))
    z = float(np.median(zs))
    dt = np.array([-dx * z / fx, -dy * z / fy, 0.0])
    return t0 + dt


def icp_point_plane(cloud, s0, R0, t0, Dm, Nm, K, iters=5, weights=None, mask_pts=None):
    """A few linearised point-to-plane iterations against the DA3 surface."""
    R, t = R0.copy(), t0.copy()
    Xall = cloud if mask_pts is None else cloud[mask_pts]
    tree = cKDTree(backproject(Dm, K)[Dm > 0])
    P3 = backproject(Dm, K)[Dm > 0]
    N3 = Nm[Dm > 0]
    for _ in range(iters):
        Y = s0 * (Xall @ R.T) + t
        z = Y[:, 2]
        u = np.round(K[0, 0] * Y[:, 0] / np.maximum(z, 1e-6) + K[0, 2]).astype(int)
        v = np.round(K[1, 1] * Y[:, 1] / np.maximum(z, 1e-6) + K[1, 2]).astype(int)
        ok = (z > 0.2) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        idx = np.nonzero(ok)[0]
        # nearest DA3 3-D point
        tree3 = cKDTree(P3)
        d, j = tree3.query(Y[idx])
        good = d < 0.10
        idx = idx[good]; j = j[good]
        if len(idx) < 20:
            break
        p = Y[idx]; n = N3[j]
        r = np.sum((p - P3[j]) * n, axis=1)
        # linearised point-to-plane: r + n.(dR x p + dt) = 0
        A = np.hstack([np.cross(p, n), n])
        if weights is not None:
            w = weights[idx]
        else:
            w = np.ones(len(idx))
        Aw = A * w[:, None]; rw = r * w
        x, *_ = np.linalg.lstsq(Aw, -rw, rcond=None)
        dR = x[:3]; dt = x[3:]
        ang = np.linalg.norm(dR)
        if ang > 1e-6:
            Rn = cv2.Rodrigues(dR)[0]
        else:
            Rn = np.eye(3)
        R = Rn @ R
        t = (Rn @ t.reshape(3, 1)).ravel() + dt
    return R, t


def main():
    P = load_pair(0); cloud = P['cloud']; K = P['K']; D = P['da3']; T_gt = P['T']
    ni, nc, _, _, _ = E14.build('render', 0)
    asg = M.match(ni, nc, CODES)
    s0, R0, t0 = E14.fit_nodes(ni, nc, asg, CODES)
    rre0, rte0 = pose_err(T_gt, R0, t0, s0)
    print('baseline centroid: RRE %.2f  RTE %.3f' % (rre0, rte0))

    # frozen scale: log-depth ratio at the coarse pose
    Dc0 = render(cloud, s0, R0, t0, K)
    common = (Dc0 > 0) & (D > 0)
    jump = ndi.maximum_filter(D, 5) - ndi.minimum_filter(np.where(D > 0, D, np.inf), 5)
    sel = common & (jump <= 0.10)
    s_fr = float(np.exp(np.median(np.log(D[sel]) - np.log(Dc0[sel]))))
    print('frozen s = %.3f (n=%d)' % (s_fr, int(sel.sum())))
    Dm = D / s_fr          # DA3 in metric units
    Nm = P['da3'] * 0  # placeholder
    from experiments.freereg_multiedge.structedge import da3_normals
    Nm, plan, _ = da3_normals(Dm, K, win=13)

    Dc = render(cloud, s0, R0, t0, K)
    ok = (Dc > 0) & (Dm > 0)
    ys, xs = np.nonzero(ok)
    # patch centres on a grid
    centres = [(u, v) for v in range(20, H - 20, 24) for u in range(20, W - 20, 24) if ok[v, u]]

    rows = []
    for Psz in (32, 48, 64):
        r = Psz // 2
        g = ndi.gaussian_filter(Dc, 1.5)
        gd = ndi.gaussian_filter(Dm, 1.5)
        # ZNCC shifts per patch
        peaks, dxs, dys, zs, uvs = [], [], [], [], []
        for (u, v) in centres:
            if not ok[v, u]:
                continue
            if v - r - 6 < 0 or v + r + 6 >= H or u - r - 6 < 0 or u + r + 6 >= W:
                continue
            a = g[v - r:v + r, u - r:u + r]
            b = gd[v - r - 6:v + r + 6, u - r - 6:u + r + 6]
            if a.std() < 0.01 or b.std() < 0.01:
                continue
            vv, dy, dx = zncc_shift(a, b)
            if vv < 0.15:
                continue
            peaks.append(vv); dxs.append(dx); dys.append(dy)
            zs.append(Dm[v, u]); uvs.append((u, v))
        if not peaks:
            continue
        peaks = np.array(peaks); dxs = np.array(dxs); dys = np.array(dys); zs = np.array(zs)
        for wname, w in (('uniform', np.ones_like(peaks)),
                         ('inv_unc', (1.0 / np.maximum(1.01 - peaks, 0.02)))):
            t1 = apply_shift(None, R0, t0, dxs, dys, zs, w, K[0, 0], K[1, 1])
            rre, rte = pose_err(T_gt, R0, t1, s0)
            rows.append(('P%d ZNCC %s' % (Psz, wname), len(peaks), rre, rte))
        # ICP arm (weights: uniform / inverse depth noise ~ 1/z^2)
        for wname in ('uniform', 'inv_unc'):
            wts = None if wname == 'uniform' else 1.0 / np.maximum(cloud[:, 2], 0.3) ** 2
            R1, t1 = icp_point_plane(cloud, s0, R0, t0, Dm, Nm, K, iters=5, weights=wts)
            rre, rte = pose_err(T_gt, R1, t1, s0)
            rows.append(('P%d ICP  %s' % (Psz, wname), -1, rre, rte))

    rows.append(('no refinement', 0, rre0, rte0))
    print('\n%-22s %5s %8s %8s' % ('group', 'n', 'RRE', 'RTE'))
    for r in rows:
        print('%-22s %5d %8.2f %8.3f' % r)
    import json
    json.dump([dict(group=r[0], n=int(r[1]), rre=float(r[2]), rte=float(r[3])) for r in rows],
              open('experiments/freereg_e65_corners/e65g_fine_ablation.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
