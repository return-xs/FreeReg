"""Minimal diagnostics A1/A2/A3/B1 (v2, after review fixes).

Fixes over v1:
  * plane association is one-to-one and sign-unified (n' and d' flipped together);
  * A1 uses the matched DA3 normals, not R*GT n;
  * A3 estimates R from *matched* normals with the correct column convention
    (scipy Rotation.align_vectors), then recomputes m=R n for [t,s]; reports
    both "GT R + t,s" and "estimated R + t,s", plus H's condition number;
  * A2 reports residuals e - s d' rather than the std of raw ratios;
  * B1 uses a continuous de-scaled log residual (p50/p90) and coverage, and a
    21-pose candidate set with negative rotations, corrected orbit geometry,
    and an explicit label that tx±0.2 is an extrinsic translation.
GT is used only for association and scoring.
"""
import json
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, 'idea-stage/pilots')
sys.path.insert(0, 'experiments')
from cn_crossmodal_pilot import render_depth  # noqa: E402

RNG = np.random.default_rng(0)


def ransac_planes(P, thr, min_pts, iters=600, max_planes=6):
    planes = []
    rem = np.ones(len(P), bool)
    for _ in range(max_planes):
        idx = np.nonzero(rem)[0]
        if len(idx) < min_pts:
            break
        X = P[idx]
        best = (-1, None, None, None)
        for _ in range(iters):
            s = RNG.choice(len(X), 3, replace=False)
            n = np.cross(X[s[1]] - X[s[0]], X[s[2]] - X[s[0]])
            ln = np.linalg.norm(n)
            if ln < 1e-9:
                continue
            n /= ln; d = -n @ X[s[0]]
            inl = np.abs(X @ n + d) < thr
            c = int(inl.sum())
            if c > best[0]:
                best = (c, n, d, inl)
        if best[0] < min_pts:
            break
        c, n, d, inl = best
        Xi = X[inl]
        Ci = Xi - Xi.mean(0)
        w, v = np.linalg.eigh(Ci.T @ Ci)
        n = v[:, 0] / np.linalg.norm(v[:, 0])
        d = -n @ Xi.mean(0)
        planes.append((n, d, int(c)))
        rem[idx[inl]] = False
    return planes


def depth_planes(depth, K, thr, min_pts=800, iters=800, max_planes=6, stride=3):
    H, W = depth.shape
    vv, uu = np.mgrid[0:H:stride, 0:W:stride]
    z = depth[vv, uu]
    ok = np.isfinite(z) & (z > 0)
    uu, vv, z = uu[ok], vv[ok], z[ok]
    X = np.stack([(uu - K[0, 2]) / K[0, 0] * z,
                  (vv - K[1, 2]) / K[1, 1] * z, z], 1)
    zm = np.median(z)
    return ransac_planes(X / zm, thr, min_pts, iters, max_planes)


def match_one_to_one(cloud_planes, img_planes, R, t, max_ang=15.0):
    """greedy one-to-one association, sign-unified."""
    pairs = []
    for i, (n, d, c) in enumerate(cloud_planes):
        m = R @ n
        dc = d - m @ t
        for j, (n2, d2, c2) in enumerate(img_planes):
            sgn = 1.0 if m @ n2 >= 0 else -1.0
            ang = np.degrees(np.arccos(np.clip((m @ (sgn * n2)), -1, 1)))
            if ang <= max_ang:
                pairs.append((ang, i, j, sgn, m, dc, d2, c))
    pairs.sort(key=lambda x: x[0])
    used_c, used_i, out = set(), set(), []
    for ang, i, j, sgn, m, dc, d2, c in pairs:
        if i in used_c or j in used_i:
            continue
        used_c.add(i); used_i.add(j)
        out.append(dict(i=i, j=j, ang=float(ang), m=m, e=float(dc),
                        dp=float(sgn * d2), cn=c, sgn=sgn))
    return out


def broad_views(T):
    out = [('gt', T)]
    for ax, a in (('x', (1, 0, 0)), ('y', (0, 1, 0)), ('z', (0, 0, 1))):
        for deg in (-20, -10, 10, 20):
            Rc = cv2.Rodrigues(np.array(a, float) * np.deg2rad(deg))[0]
            Tc = np.eye(4); Tc[:3, :3] = Rc @ T[:3, :3]; Tc[:3, 3] = Rc @ T[:3, 3]
            out.append((f'rot{ax}{deg:+d}', Tc))       # centre-preserving
    for ax, i in (('x', 0), ('y', 1), ('z', 2)):
        for dv in (-0.2, 0.2):
            Tc = T.copy(); Tc[i, 3] += dv              # extrinsic translation
            out.append((f't{ax}{dv:+.1f}', Tc))
    C = -T[:3, :3].T @ T[:3, 3]
    fwd = T[:3, :3].T @ np.array([0.0, 0.0, 1.0])
    P = C + fwd                                      # orbit point 1 m ahead
    for name, axis, deg in (('orbY20', (0, 1, 0), 20), ('orbX20', (1, 0, 0), 20)):
        Q = cv2.Rodrigues(np.array(axis, float) * np.deg2rad(deg))[0]
        Cp = P + Q @ (C - P)
        Rp = T[:3, :3] @ Q.T
        Tc = np.eye(4); Tc[:3, :3] = Rp; Tc[:3, 3] = -Rp @ Cp
        out.append((name, Tc))
    return out


def solve_ts(rows):
    Hm = np.array([np.r_[r['m'], r['dp']] for r in rows])
    rhs = np.array([r['d'] for r in rows])
    sv = np.linalg.svd(Hm, compute_uv=False)
    rank = int((sv > sv[0] * 1e-6).sum()) if len(sv) else 0
    cond = float(sv[0] / max(sv[-1], 1e-12)) if len(sv) else None
    if len(rows) < 4 or rank < 4:
        return None, dict(rank=rank, cond=cond, n=len(rows), sv=sv.tolist())
    x, *_ = np.linalg.lstsq(Hm, rhs, rcond=None)
    return x, dict(rank=rank, cond=cond, n=len(rows), sv=sv.tolist())


def run(pi):
    d = np.load(f'idea-stage/pilots/e5v4/{pi}.npz', allow_pickle=True)
    img = d['image']; cloud = d['cloud']; K = d['K']; T = d['T']
    H, W = img.shape[:2]
    da3 = np.load(f'idea-stage/pilots/da3_depth/{pi}.npy').astype(np.float32)
    cloud_planes = ransac_planes(cloud, 0.02, 400, 600, 6)
    img_planes = depth_planes(da3, K, 0.02, 800, 600, 6)
    rows = match_one_to_one(cloud_planes, img_planes, T[:3, :3], T[:3, 3])
    for r in rows:
        n, d0, _ = cloud_planes[r['i']]
        r['n'] = n; r['d'] = d0
    out = dict(pair=pi, n_cloud=len(cloud_planes), n_img=len(img_planes),
               n_match=len(rows), A1_angles=[round(r['ang'], 2) for r in rows],
               A2_pairs=[(round(r['e'], 3), round(r['dp'], 3)) for r in rows])
    # A2: e = s*dp + b, report residual and s
    if rows:
        E = np.array([r['e'] for r in rows]); Dp = np.array([r['dp'] for r in rows])
        A = np.stack([Dp, np.ones_like(Dp)], 1)
        coef, *_ = np.linalg.lstsq(A, E, rcond=None)
        res = E - A @ coef
        out['A2'] = dict(s=float(coef[0]), b=float(coef[1]),
                         rms=float(np.sqrt(np.mean(res ** 2))),
                         ratios=[round(float(e / dp), 3) for e, dp in zip(E, Dp)
                                 if abs(dp) > 1e-6])
    # A3: R from matched normals (world -> camera): scipy aligns A to B.
    A = np.stack([r['n'] for r in rows])
    B = np.stack([img_planes[r['j']][0] * r['sgn'] for r in rows])
    Rr, _ = Rot.align_vectors(B, A)
    R_est = Rr.as_matrix()           # maps A (world normals) to B (camera)
    # GT-R variant
    for tag, R in (('gtR', T[:3, :3]), ('estR', R_est)):
        for r in rows:
            r['m'] = R @ r['n']
        ts, info = solve_ts(rows)
        if ts is None:
            out['A3_' + tag] = dict(fail='rank', **info); continue
        t, s = ts[:3], float(ts[3])
        rre = float(np.degrees(np.arccos(np.clip((np.trace(R @ T[:3, :3].T) - 1) / 2, -1, 1))))
        out['A3_' + tag] = dict(rre=round(rre, 2),
                                rte=round(float(np.linalg.norm(t - T[:3, 3])), 3),
                                s=round(s, 3), rank=info['rank'],
                                cond=round(info['cond'], 2), n=info['n'])
    # B1: continuous de-scaled log residual over broad candidates
    cand = []
    for name, Tc in broad_views(T):
        zr = render_depth(cloud, K, Tc, H, W, splat=2)
        ok = np.isfinite(zr) & np.isfinite(da3) & (da3 > 0)
        if ok.sum() < 500:
            cand.append((name, 9.9, 0.0, 0.0)); continue
        lr = np.log(zr[ok]); ld = np.log(da3[ok])
        a = np.median(lr - ld)
        r = np.abs(lr - ld - a)
        cand.append((name, float(np.mean(r)), float(np.median(r)),
                     float(np.percentile(r, 90)), float(ok.mean())))
    cand_sorted = sorted(cand, key=lambda x: x[1])
    names = [c[0] for c in cand_sorted]
    gt = [c for c in cand if c[0] == 'gt'][0]
    out['B1'] = dict(rank_gt=int(names.index('gt')) + 1, n=len(cand),
                     gt=dict(mean=round(gt[1], 4), p50=round(gt[2], 4),
                             p90=round(gt[3], 4), cov=round(gt[4], 3)),
                     top=[(n, round(m, 4), round(p50, 4), round(cov, 3))
                          for n, m, p50, p90, cov in cand_sorted[:6]])
    print(json.dumps(out, ensure_ascii=False, indent=1))
    json.dump(out, open(f'experiments/freereg_sparse_match/planes_pair{pi}.json', 'w'),
              indent=2)


if __name__ == '__main__':
    for pi in (int(x) for x in sys.argv[1:]) if len(sys.argv) > 1 else (5, 6, 0):
        run(pi)
