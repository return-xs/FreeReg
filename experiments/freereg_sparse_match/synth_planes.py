"""Synthetic plane validation with known association.

Question: is the plane geometry itself identifiable, or do the real-data
failures come from association / offset noise?

Scene: an axis-aligned room (floor, ceiling, four walls), true camera pose T,
DA3 scale s*.  Observed DA3 planes are n' = R n, d' = (d - (R n).t) / s*.
We sweep normal noise and offset noise, solve R from known-associated normals
(Wahba) and (t,s) from m^T t + s d' = d, and report RRE / centre RTE / s error
plus the conditioning of H.  A degenerate case (only 3 planes / all planes
through one point) is reported separately, and an automatic-association run
shows how association errors add on top.
"""
import json
import sys
import itertools

import numpy as np
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, 'idea-stage/pilots')


def room_planes(asym=False):
    xr = 5.0 if asym else 3.0
    zr = 6.0 if asym else 4.0
    return [
        (np.array([0.0, 1.0, 0.0]), 0.0),        # floor y=0
        (np.array([0.0, -1.0, 0.0]), 2.6),       # ceiling y=2.6
        (np.array([0.0, 0.0, 1.0]), zr),         # z=-zr
        (np.array([0.0, 0.0, -1.0]), zr),        # z=+zr
        (np.array([1.0, 0.0, 0.0]), 3.0),        # x=-3
        (np.array([-1.0, 0.0, 0.0]), xr),        # x=+xr
    ]


def true_pose():
    C = np.array([0.5, 1.5, 0.8])
    A = np.array([0.0, 1.2, -1.0])
    fwd = A - C; fwd /= np.linalg.norm(fwd)
    up0 = np.array([0.0, 1.0, 0.0])
    right = np.cross(up0, fwd); right /= np.linalg.norm(right)
    up = np.cross(fwd, right)
    R = np.stack([right, up, fwd], 0)           # world -> camera, det=+1
    t = -R @ C
    return R, t, C


def observe(planes, R, t, s):
    out = []
    for n, d in planes:
        m = R @ n
        e = d - m @ t
        out.append((m, e / s))
    return out


def perturb(planes, ang_deg, off_m, s, rng):
    out = []
    for n, d in planes:
        if ang_deg > 0:
            ax = rng.normal(size=3); ax /= np.linalg.norm(ax)
            Rn = Rot.from_rotvec(ax * np.deg2rad(ang_deg)).as_matrix()
            n2 = Rn @ n
        else:
            n2 = n.copy()
        d2 = d + (rng.normal(0, off_m / s) if off_m > 0 else 0.0)
        out.append((n2 / np.linalg.norm(n2), d2))
    return out


def solve(cloud, obs):
    """known association: obs[i] <-> cloud[i]"""
    A = np.stack([n for n, d in cloud])          # world normals
    B = np.stack([n for n, d in obs])            # camera normals
    R, _ = Rot.align_vectors(B, A)
    R = R.as_matrix()
    Hm, rhs = [], []
    for (n, d), (_, dp) in zip(cloud, obs):
        m = R @ n
        Hm.append(np.r_[m, dp]); rhs.append(d)
    Hm = np.array(Hm); rhs = np.array(rhs)
    sv = np.linalg.svd(Hm, compute_uv=False)
    rank = int((sv > sv[0] * 1e-6).sum())
    cond = float(sv[0] / max(sv[-1], 1e-12))
    if rank < 4 or len(cloud) < 4:
        return None, dict(rank=rank, cond=cond)
    x, *_ = np.linalg.lstsq(Hm, rhs, rcond=None)
    return dict(R=R, t=x[:3], s=float(x[3])), dict(rank=rank, cond=cond)


def errors(R, t, C, Rh, th):
    rre = float(np.degrees(np.arccos(np.clip((np.trace(Rh @ R.T) - 1) / 2, -1, 1))))
    Ch = -Rh.T @ th
    return rre, float(np.linalg.norm(Ch - C))


def mc(n, cloud, R, t, C, s, ang, off, rng):
    rows = []
    for _ in range(n):
        obs = perturb(observe(cloud, R, t, s), ang, off, s, rng)
        sol, info = solve(cloud, obs)
        if sol is None:
            rows.append((np.nan, np.nan, np.nan, info['rank'], info['cond']))
            continue
        rre, rte = errors(R, t, C, sol['R'], sol['t'])
        rows.append((rre, rte, abs(sol['s'] - s) / s, info['rank'], info['cond']))
    a = np.array(rows, float)
    return dict(n=n,
                rre_p50=float(np.nanmedian(a[:, 0])),
                rre_p90=float(np.nanpercentile(a[:, 0], 90)),
                rte_p50=float(np.nanmedian(a[:, 1])),
                rte_p90=float(np.nanpercentile(a[:, 1], 90)),
                s_rel_p50=float(np.nanmedian(a[:, 2])),
                cond_p50=float(np.nanmedian(a[:, 4])),
                fail=int(np.isnan(a[:, 0]).sum()))


def degenerate_case():
    # only 3 planes (rank(H)<=3) and 4 planes through one point
    cloud = [(np.array([0., 1, 0]), 0.), (np.array([0., 0, 1]), 4.),
             (np.array([1., 0, 0]), 3.)]
    R, t, C = true_pose(); s = 2.5
    sol, info = solve(cloud, observe(cloud, R, t, s))
    return dict(n_planes=3, rank=info['rank'], cond=info['cond'],
                solved=sol is not None)


def auto_assoc(cloud, obs, max_ang=10.0):
    """enumerate normal pairs + signs; return best by (matches, offset rms)."""
    best = None
    for (i1, i2) in itertools.combinations(range(len(cloud)), 2):
        a1, a2 = cloud[i1][0], cloud[i2][0]
        if np.degrees(np.arccos(np.clip(abs(a1 @ a2), -1, 1))) < 15:
            continue
        for (j1, j2) in itertools.permutations(range(len(obs)), 2):
            b1, b2 = obs[j1][0], obs[j2][0]
            for s1, s2 in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                # frame from two normals
                def frame(x, y):
                    e1 = x / np.linalg.norm(x)
                    v = y - (y @ e1) * e1
                    if np.linalg.norm(v) < 1e-9:
                        return None
                    e2 = v / np.linalg.norm(v)
                    return np.stack([e1, e2, np.cross(e1, e2)], 1)
                A = frame(a1, a2); B = frame(s1 * b1, s2 * b2)
                if A is None or B is None:
                    continue
                R = B @ A.T
                if np.linalg.det(R) < 0:
                    continue
                # associate
                rows = []
                used = set()
                for i, (n, d) in enumerate(cloud):
                    m = R @ n
                    cands = []
                    for j, (n2, d2) in enumerate(obs):
                        if j in used:
                            continue
                        sgn = 1.0 if m @ n2 >= 0 else -1.0
                        ang = np.degrees(np.arccos(np.clip(m @ (sgn * n2), -1, 1)))
                        if ang <= max_ang:
                            cands.append((ang, j, sgn, d2))
                    if not cands:
                        continue
                    cands.sort()
                    ang, j, sgn, d2 = cands[0]
                    used.add(j)
                    rows.append((n, d, R @ n, sgn * d2))
                if len(rows) < 4:
                    continue
                Hm = np.array([np.r_[m, dp] for n, d, m, dp in rows])
                rhs = np.array([d for n, d, m, dp in rows])
                sv = np.linalg.svd(Hm, compute_uv=False)
                if (sv > sv[0] * 1e-6).sum() < 4:
                    continue
                x, *_ = np.linalg.lstsq(Hm, rhs, rcond=None)
                if x[3] <= 0:
                    continue
                res = np.array([d - m @ x[:3] - x[3] * dp for n, d, m, dp in rows])
                rms = float(np.sqrt(np.mean(res ** 2)))
                key = (len(rows), -rms)
                if best is None or key > best[0]:
                    best = (key, R, x[:3], x[3], len(rows), rms)
    return best


def auto_assoc_loo(cloud, obs, max_ang=10.0, tol=0.05):
    """same enumeration, but validate on held-out planes (no refit)."""
    best = None
    for (i1, i2) in itertools.combinations(range(len(cloud)), 2):
        a1, a2 = cloud[i1][0], cloud[i2][0]
        if np.degrees(np.arccos(np.clip(abs(a1 @ a2), -1, 1))) < 15:
            continue
        for (j1, j2) in itertools.permutations(range(len(obs)), 2):
            b1, b2 = obs[j1][0], obs[j2][0]
            for s1, s2 in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                def frame(x, y):
                    e1 = x / np.linalg.norm(x)
                    v = y - (y @ e1) * e1
                    if np.linalg.norm(v) < 1e-9:
                        return None
                    e2 = v / np.linalg.norm(v)
                    return np.stack([e1, e2, np.cross(e1, e2)], 1)
                A = frame(a1, a2); B = frame(s1 * b1, s2 * b2)
                if A is None or B is None:
                    continue
                R = B @ A.T
                if np.linalg.det(R) < 0:
                    continue
                rows = []
                used = set()
                for i, (n, d) in enumerate(cloud):
                    m = R @ n
                    cands = []
                    for j, (n2, d2) in enumerate(obs):
                        if j in used:
                            continue
                        sgn = 1.0 if m @ n2 >= 0 else -1.0
                        ang = np.degrees(np.arccos(np.clip(m @ (sgn * n2), -1, 1)))
                        if ang <= max_ang:
                            cands.append((ang, j, sgn, d2))
                    if not cands:
                        continue
                    cands.sort()
                    ang, j, sgn, d2 = cands[0]
                    used.add(j)
                    rows.append((n, d, R @ n, sgn * d2))
                if len(rows) < 5:
                    continue
                # leave-one-out over 4-subsets
                best_local = -1
                for sub in itertools.combinations(range(len(rows)), 4):
                    Hm = np.array([np.r_[rows[k][2], rows[k][3]] for k in sub])
                    rhs = np.array([rows[k][1] for k in sub])
                    sv = np.linalg.svd(Hm, compute_uv=False)
                    if (sv > sv[0] * 1e-6).sum() < 4:
                        continue
                    x, *_ = np.linalg.lstsq(Hm, rhs, rcond=None)
                    if x[3] <= 0:
                        continue
                    inl = 0
                    for k in range(len(rows)):
                        if k in sub:
                            continue
                        res = abs(rows[k][1] - rows[k][2] @ x[:3] - x[3] * rows[k][3])
                        inl += res <= tol
                    best_local = max(best_local, inl)
                key = (len(rows), best_local)
                if best is None or key > best[0]:
                    # solve with the full inlier set of the winning subset
                    Hm = np.array([np.r_[rows[k][2], rows[k][3]] for k in range(len(rows))])
                    rhs = np.array([rows[k][1] for k in range(len(rows))])
                    x, *_ = np.linalg.lstsq(Hm, rhs, rcond=None)
                    best = (key, R, x[:3], x[3], len(rows), 0.0)
    return best


def main():
    rng = np.random.default_rng(0)
    cloud = room_planes()
    R, t, C = true_pose(); s = 2.5
    out = {'true': dict(s=s), 'known_assoc': [], 'auto_assoc': []}
    for ang in (0.0, 0.5, 1.0, 2.0, 5.0):
        for off in (0.0, 0.01, 0.03):
            out['known_assoc'].append(dict(ang=ang, off=off,
                                           **mc(200, cloud, R, t, C, s, ang, off, rng)))
    # automatic association at a few noise levels
    cloud_asym = room_planes(asym=True)
    for scene, cl in (('symmetric', cloud), ('asymmetric', cloud_asym)):
      for ang, off in ((0.0, 0.0), (0.5, 0.01), (2.0, 0.03)):
        stats = []
        for _ in range(100):
            obs = perturb(observe(cl, R, t, s), ang, off, s, rng)
            best = auto_assoc(cl, obs)
            if best is None:
                stats.append((np.nan, np.nan, 0)); continue
            _, Rh, th, sh, m, rms = best
            rre, rte = errors(R, t, C, Rh, th)
            stats.append((rre, rte, m))
        a = np.array(stats, float)
        out['auto_assoc'].append(dict(scene=scene, ang=ang, off=off,
                                      rre_p50=float(np.nanmedian(a[:, 0])),
                                      rte_p50=float(np.nanmedian(a[:, 1])),
                                      matches_p50=float(np.nanmedian(a[:, 2])),
                                      fail=int(np.isnan(a[:, 0]).sum())))
    for ang, off in ((0.5, 0.01), (2.0, 0.03)):
        stats = []
        for _ in range(100):
            obs = perturb(observe(cloud_asym, R, t, s), ang, off, s, rng)
            best = auto_assoc_loo(cloud_asym, obs)
            if best is None:
                stats.append((np.nan, np.nan, 0)); continue
            _, Rh, th, sh, m, rms = best
            rre, rte = errors(R, t, C, Rh, th)
            stats.append((rre, rte, m))
        a = np.array(stats, float)
        out.setdefault('auto_assoc_loo', []).append(dict(
            ang=ang, off=off,
            rre_p50=float(np.nanmedian(a[:, 0])),
            rte_p50=float(np.nanmedian(a[:, 1])),
            matches_p50=float(np.nanmedian(a[:, 2])),
            fail=int(np.isnan(a[:, 0]).sum())))
    out['degenerate'] = degenerate_case()
    print(json.dumps(out, indent=1))
    json.dump(out, open('experiments/freereg_sparse_match/synth_planes.json', 'w'),
              indent=2)


if __name__ == '__main__':
    main()
