"""E64-G0: is rotation-observe worth it?  Four arms on one object ROI.

A  raw 3-D        : RANSAC planes on the ROI points themselves
B  native render  : keep only points visible in the cloud's native camera
C  8 views        : keep points visible in ANY of 8 azimuths (deduplicated by
                    original point index, NOT weighted by view count)
D  repeat native  : the native view rendered 8 times (negative control; must
                    equal B -- it checks that view count alone buys nothing)

For every arm we report the plane set, the corners from plane intersections,
and how many annotated corners are recovered (<=3 cm) vs false positives.
Extension-only corners (no supporting point within 3 cm) are reported apart.
"""
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')

from experiments.freereg_elemgraph import e14_nodes as N  # noqa: E402
from experiments.freereg_elemgraph.detect_elements import floor_plane  # noqa: E402
from experiments.freereg_multiedge.common import load_pair  # noqa: E402
from experiments.freereg_multiedge.cloudview import look_at, render_depth  # noqa: E402
from experiments.freereg_multiedge.structedge import plane_labels  # noqa: E402

H, W = 480, 640


def room_up(cloud):
    nf, df, _ = floor_plane(cloud)
    up = nf / (np.linalg.norm(nf) + 1e-9)
    if up @ (cloud.mean(0) - up * df) < 0:
        up = -up
    d = df if up @ nf > 0 else -df
    return up, d


def visible_points(pts, T, K, H=H, W=W, splat=1):
    """Boolean mask of points that are the front-most in their pixel."""
    Y = pts @ T[:3, :3].T + T[:3, 3]
    z = Y[:, 2]
    u = np.round(K[0, 0] * Y[:, 0] / np.maximum(z, 1e-6) + K[0, 2]).astype(int)
    v = np.round(K[1, 1] * Y[:, 1] / np.maximum(z, 1e-6) + K[1, 2]).astype(int)
    ok = (z > 0.1) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    zbuf = np.full((H, W), np.inf)
    np.minimum.at(zbuf, (v[ok], u[ok]), z[ok])
    vis = np.zeros(len(pts), bool)
    vis[ok] = np.abs(z[ok] - zbuf[v[ok], u[ok]]) < 1e-6
    return vis


def planes_from_view(roi, T, K, min_px=80, min_pts=50):
    """Render the ROI, segment planes in 2-D, map back to ORIGINAL point ids."""
    d = render_depth(roi, T, K, H, W, splat=2)
    L, planes2d, _ = plane_labels(d, K)
    tree = cKDTree(roi)
    out = []
    for j, p2 in enumerate(planes2d):
        ys, xs = np.nonzero(L == j)
        if len(xs) < min_px:
            continue
        z = d[ys, xs]
        Xc = np.stack([(xs - K[0, 2]) / K[0, 0] * z,
                       (ys - K[1, 2]) / K[1, 1] * z, z], 1)
        Xw = (Xc - T[:3, 3]) @ T[:3, :3]
        idx = np.unique(tree.query(Xw)[1])
        if len(idx) < min_pts:
            continue
        pts = roi[idx]
        m = pts.mean(0)
        _, _, vt = np.linalg.svd(pts - m, full_matrices=False)
        n = vt[-1]
        if n @ p2['n'] < 0:
            n = -n
        d0 = float(n @ m)
        rms = float(np.sqrt(np.mean((pts @ n - d0) ** 2)))
        out.append(dict(n=n, d=d0, inl=idx, rms=rms, n_inl=len(idx)))
    return out


def merge_planes(planes, roi, ang_deg=12.0, off=0.03, min_inl=40):
    """Cluster by normal AND offset, then REFIT on the union of original ids."""
    clusters = []
    for p in planes:
        placed = False
        for cl in clusters:
            q = cl[0]
            if abs(p['n'] @ q['n']) < np.cos(np.radians(ang_deg)):
                continue
            n2, d2 = (p['n'], p['d']) if p['n'] @ q['n'] > 0 else (-p['n'], -p['d'])
            if abs(d2 - q['d']) < off:
                cl.append(p)
                placed = True
                break
        if not placed:
            clusters.append([p])
    out = []
    for cl in clusters:
        idx = np.array(sorted(set().union(*[set(p['inl']) for p in cl])))
        if len(idx) < min_inl:
            continue
        pts = roi[idx]
        m = pts.mean(0)
        _, _, vt = np.linalg.svd(pts - m, full_matrices=False)
        n = vt[-1]
        d = float(n @ m)
        rms = float(np.sqrt(np.mean((pts @ n - d) ** 2)))
        out.append(dict(n=n, d=d, inl=idx, rms=rms, n_inl=len(idx)))
    return out


def ransac_planes(pts, thr=0.015, iters=600, min_inl=60, seed=0, max_planes=6):
    rng = np.random.default_rng(seed)
    left = np.ones(len(pts), bool)
    planes = []
    for _ in range(max_planes):
        idx = np.nonzero(left)[0]
        if len(idx) < min_inl:
            break
        best = None
        for _ in range(iters):
            s = rng.choice(idx, 3, replace=False)
            n = np.cross(pts[s[1]] - pts[s[0]], pts[s[2]] - pts[s[0]])
            nl = np.linalg.norm(n)
            if nl < 1e-9:
                continue
            n /= nl
            d = float(n @ pts[s[0]])
            inl = np.abs(pts[idx] @ n - d) < thr
            if best is None or inl.sum() > best[0]:
                best = (int(inl.sum()), n, d, inl)
        if best is None or best[0] < min_inl:
            break
        cnt, n, d, inl = best
        sel = idx[inl]
        m = pts[sel].mean(0)
        _, _, vt = np.linalg.svd(pts[sel] - m, full_matrices=False)
        n = vt[-1]
        if n @ (m - pts.mean(0)) < 0:
            n = -n
        d = float(n @ m)
        inl2 = np.abs(pts[sel] @ n - d) < thr
        sel = sel[inl2]
        rms = float(np.sqrt(np.mean((pts[sel] @ n - d) ** 2)))
        planes.append(dict(n=n, d=d, inl=sel, rms=rms, n_inl=len(sel)))
        left[sel] = False
        if left.sum() < min_inl:
            break
    return planes


def corner_supported(p, planes, roi, r=0.15, min_pts=8, pad=0.05):
    """Three-plane support: each plane must own original points near p, and p
    must lie inside that plane's inlier bbox (expanded by pad).  The corner
    itself need not be observed -- only the three patches must reach it."""
    for pl in planes:
        pts = roi[pl['inl']]
        if len(pts) < min_pts:
            return False
        if np.sum(np.linalg.norm(pts - p, axis=1) < r) < min_pts:
            return False
        n = pl['n']
        e1 = np.cross(n, np.array([1.0, 0, 0]))
        if np.linalg.norm(e1) < 1e-6:
            e1 = np.cross(n, np.array([0, 1.0, 0]))
        e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1)
        xy = np.stack([pts @ e1, pts @ e2], 1)
        q = np.array([p @ e1, p @ e2])
        if np.any(q < xy.min(0) - pad) or np.any(q > xy.max(0) + pad):
            return False
    return True


def plane_corners(planes, bbox_min, bbox_max, min_angle=40.0, dedup=0.02,
                  roi=None, support=True):
    """Intersections of 3 planes that fall inside the object bbox."""
    out = []
    ang = np.radians(min_angle)
    for i in range(len(planes)):
        for j in range(i + 1, len(planes)):
            n1, d1 = planes[i]['n'], planes[i]['d']
            n2, d2 = planes[j]['n'], planes[j]['d']
            if abs(n1 @ n2) > np.cos(ang):
                continue
            A = np.stack([n1, n2])
            b = np.array([d1, d2])
            p0, *_ = np.linalg.lstsq(A, b, rcond=None)
            l = np.cross(n1, n2)
            l /= np.linalg.norm(l) + 1e-9
            for k in range(len(planes)):
                if k in (i, j):
                    continue
                n3, d3 = planes[k]['n'], planes[k]['d']
                if abs(l @ n3) < 0.2:
                    continue
                M = np.stack([n1, n2, n3])
                if abs(np.linalg.det(M)) < 1e-6:
                    continue
                p = np.linalg.solve(M, np.array([d1, d2, d3]))
                if np.all(p >= bbox_min - 0.10) and np.all(p <= bbox_max + 0.10):
                    if support and roi is not None and not corner_supported(
                            p, [planes[i], planes[j], planes[k]], roi):
                        continue
                    out.append(p)
    if not out:
        return np.zeros((0, 3))
    out = np.array(out)
    keep = []
    for p in out:
        if all(np.linalg.norm(p - q) > dedup for q in keep):
            keep.append(p)
    return np.array(keep)


def main():
    P = load_pair(0)
    cloud, K = P['cloud'], P['K']
    A = N.ann_cloud()
    E = N.ELEMENTS
    up, dfloor = room_up(cloud)

    rows = []
    for code, base_code in (('LB', 'LW'), ('RB', 'RW')):
        C = A[E[code]['cld']]
        c = C.mean(0)
        roi_mask = np.linalg.norm(cloud - c, axis=1) < 0.30
        roi_idx = np.nonzero(roi_mask)[0]
        roi = cloud[roi_idx]
        bmin, bmax = roi.min(0), roi.max(0)

        # arms: which ROI points are used
        T_id = np.eye(4)
        visB = visible_points(roi, T_id, K)
        e1 = np.cross(up, np.array([1.0, 0, 0])); e1 /= np.linalg.norm(e1)
        e2 = np.cross(up, e1)
        visC = np.zeros(len(roi), bool)
        for az in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            eye = c + 1.0 * (np.cos(az) * e1 + np.sin(az) * e2)
            T = look_at(eye, c, up)
            visC |= visible_points(roi, T, K)
        gt = np.vstack([C, A[E[base_code]['cld']]])   # 4 top + 4 base (annotation)

        # --- plane discovery arms -------------------------------------------
        arm_planes = {}
        arm_planes['A_raw'] = ransac_planes(roi)
        Tn = np.eye(4)
        arm_planes['B_native'] = merge_planes(planes_from_view(roi, Tn, K), roi)
        allp = []
        for az in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            eye = c + 1.0 * (np.cos(az) * e1 + np.sin(az) * e2)
            allp += planes_from_view(roi, look_at(eye, c, up), K)
        arm_planes['C_rotate'] = merge_planes(allp, roi)
        rep = []
        for _ in range(8):
            rep += planes_from_view(roi, Tn, K)
        arm_planes['D_repeat'] = merge_planes(rep, roi)

        for name, planes in arm_planes.items():
            planes = [dict(n=p['n'], d=p['d'], inl=np.array(sorted(p['inl'])),
                           rms=p['rms'], n_inl=p['n_inl']) for p in planes]
            sel = np.ones(len(roi), bool)
            corners = plane_corners(planes, bmin, bmax, roi=roi, support=True)
            if len(corners):
                dd, _ = cKDTree(gt).query(corners)
                good = int((dd <= 0.03).sum())
                med = float(np.median(dd))
            else:
                good, med = 0, float('nan')
            # extension-only corners: no cloud point within 3 cm
            if len(corners):
                dp, _ = cKDTree(cloud).query(corners)
                ext = int((dp > 0.03).sum())
            else:
                ext = 0
            rows.append(dict(obj=code, arm=name, n_pts=int(sel.sum()),
                             n_planes=len(planes), n_corners=len(corners),
                             correct=good, fp=int(len(corners) - good),
                             median_err=med, extension_only=ext,
                             plane_inl=[int(p['n_inl']) for p in planes],
                             plane_rms=[round(p['rms'], 4) for p in planes]))
            print(f"{code} {name:9s} pts {sel.sum():4d} planes {len(planes)} "
                  f"corners {len(corners):2d} correct {good} fp {len(corners)-good} "
                  f"med_err {med*100 if med==med else float('nan'):.1f} cm ext {ext}")

    import json
    json.dump(rows, open('experiments/freereg_e64_rotatecorners/e64_g0.json', 'w'), indent=1)
    print('saved e64_g0.json')


if __name__ == '__main__':
    main()
