"""A3 with automatic plane association + B1 verification (data-only scoring).

No GT enters the method: associations are enumerated from plane-pair geometry,
signs are enumerated, and candidate poses are scored by rendered-cloud vs DA3
depth residual (per-candidate scale) and plane support.  GT is used only
afterwards to report RRE/RTE and the rank of the true pose.

A3-auto: for every pair of cloud planes and pair of DA3 planes with compatible
included angle, build frames from the two normals, form R, associate all planes
one-to-one by normal angle, solve [t,s] from m^T t + s d' = d, keep hypotheses
with rank(H)=4, s>0; rank hypotheses by (matches, offset RMS).

B1: candidate pool = 21 controlled perturbations + the A3-auto hypotheses
(including wrong ones).  Score = mean de-scaled |log z_render - log z_DA3|;
select the minimum; report the selection's GT error, the true pose's rank, and
the depth coverage.
"""
import json
import sys
import itertools

import cv2
import numpy as np

sys.path.insert(0, 'idea-stage/pilots')
sys.path.insert(0, 'experiments')
from experiments.freereg_sparse_match.diag_planes_depth import (  # noqa: E402
    ransac_planes, depth_planes, match_one_to_one, solve_ts, broad_views)
from cn_crossmodal_pilot import render_depth  # noqa: E402
from e8_pnp_probe import pose_err  # noqa: E402


def frame_from_two(a1, a2):
    e1 = a1 / (np.linalg.norm(a1) + 1e-12)
    v = a2 - (a2 @ e1) * e1
    if np.linalg.norm(v) < 1e-9:
        return None
    e2 = v / np.linalg.norm(v)
    e3 = np.cross(e1, e2)
    return np.stack([e1, e2, e3], 1)          # columns


def rot_from_pair(na, nb):
    A = frame_from_two(na[0], na[1])
    B = frame_from_two(nb[0], nb[1])
    if A is None or B is None:
        return None
    return B @ A.T                              # maps a -> b


def angle(a, b):
    return np.degrees(np.arccos(np.clip(abs(a @ b), -1, 1)))


def solve_rows(R, t, cloud_planes, img_planes, max_ang=10.0):
    cand = []
    for i, (n, d, c) in enumerate(cloud_planes):
        m = R @ n
        e = d - m @ t
        for j, (n2, d2, c2) in enumerate(img_planes):
            sgn = 1.0 if m @ n2 >= 0 else -1.0      # sign from normal direction
            ang = np.degrees(np.arccos(np.clip(m @ (sgn * n2), -1, 1)))
            if ang <= max_ang:
                cand.append((ang, i, j, sgn))
    cand.sort()
    used_c, used_i, rows = set(), set(), []
    for ang, i, j, sgn in cand:
        if i in used_c or j in used_i:
            continue
        used_c.add(i); used_i.add(j)
        n, d, _ = cloud_planes[i]
        n2, d2, _ = img_planes[j]
        m = R @ n
        rows.append(dict(i=i, j=j, n=n, d=d, m=m, dp=sgn * d2, sgn=sgn,
                         e=d - m @ t))
    return rows


def a3_auto(cloud_planes, img_planes, max_hyp=200):
    hyps = []
    nC, nI = len(cloud_planes), len(img_planes)
    for (i1, i2) in itertools.combinations(range(nC), 2):
        a1, a2 = cloud_planes[i1][0], cloud_planes[i2][0]
        ang_c = angle(a1, a2)
        if ang_c < 15:
            continue
        for (j1, j2) in itertools.permutations(range(nI), 2):
            b1, b2 = img_planes[j1][0], img_planes[j2][0]
            ang_i = angle(b1, b2)
            if abs(ang_c - ang_i) > 10:
                continue
            for s1, s2 in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                nb = [s1 * b1, s2 * b2]
                R = rot_from_pair([a1, a2], nb)
                if R is None or np.linalg.det(R) < 0:
                    continue
                # quick check: all planes associate
                rows0 = solve_rows(R, np.zeros(3), cloud_planes, img_planes)
                if len(rows0) < 3:
                    continue
                # solve t,s with these rows (m/dp already set)
                ts, info = solve_ts(rows0)
                if ts is None:
                    continue
                t, s = ts[:3], float(ts[3])
                if s <= 0:
                    continue
                # re-associate with the solved t (offset sign now meaningful)
                rows = solve_rows(R, t, cloud_planes, img_planes)
                ts2, info2 = solve_ts(rows)
                if ts2 is None:
                    continue
                t, s = ts2[:3], float(ts2[3])
                if s <= 0:
                    continue
                res = np.array([r['d'] - r['m'] @ t - s * r['dp']
                                for r in rows])
                rms = float(np.sqrt(np.mean(res ** 2)))
                hyps.append(dict(R=R, t=t, s=s, n=len(rows), rms=rms,
                                 cond=info2['cond'], rows=rows))
    # dedupe by (R,t) closeness, rank by matches then rms
    hyps.sort(key=lambda h: (-h['n'], h['rms']))
    out = []
    for h in hyps:
        dup = False
        for g in out:
            dr = np.degrees(np.arccos(np.clip((np.trace(h['R'] @ g['R'].T) - 1) / 2, -1, 1)))
            if dr < 2 and np.linalg.norm(h['t'] - g['t']) < 0.1:
                dup = True; break
        if not dup:
            out.append(h)
        if len(out) >= max_hyp:
            break
    return out


def depth_score(cloud, K, Tc, da3, H, W):
    zr = render_depth(cloud, K, Tc, H, W, splat=2)
    ok = np.isfinite(zr) & np.isfinite(da3) & (da3 > 0)
    if ok.sum() < 500:
        return 9.9, 0.0
    lr = np.log(zr[ok]); ld = np.log(da3[ok])
    a = np.median(lr - ld)
    cov = float(ok.mean())
    if cov < 0.25:                     # hard reject: cloud mostly out of view
        return float('inf'), cov
    return float(np.mean(np.abs(lr - ld - a))), cov


def run(pi):
    d = np.load(f'idea-stage/pilots/e5v4/{pi}.npz', allow_pickle=True)
    img = d['image']; cloud = d['cloud']; K = d['K']; T = d['T']
    H, W = img.shape[:2]
    da3 = np.load(f'idea-stage/pilots/da3_depth/{pi}.npy').astype(np.float32)
    cp = ransac_planes(cloud, 0.02, 400, 600, 6)
    ip = depth_planes(da3, K, 0.02, 800, 600, 6)
    hyps = a3_auto(cp, ip)
    best = hyps[0] if hyps else None
    out = dict(pair=pi, n_cloud=len(cp), n_img=len(ip), n_hyp=len(hyps))
    if best is not None:
        rre, rte = pose_err(T, np.block([[best['R'], best['t'][:, None]],
                                         [np.zeros((1, 3)), 1]]))
        out['A3_auto_best'] = dict(rre=round(float(rre), 2),
                                   rte=round(float(rte), 3),
                                   s=round(float(best['s']), 3),
                                   n=best['n'], rms=round(best['rms'], 3),
                                   cond=round(float(best['cond']), 2))
        # rank of the best hypothesis by GT error (diagnostic only)
        errs = []
        for h in hyps:
            Th = np.block([[h['R'], h['t'][:, None]], [np.zeros((1, 3)), 1]])
            errs.append(pose_err(T, Th)[0])
        out['A3_auto_best_by_gt'] = dict(
            rre=round(float(min(errs)), 2), n_hyp=len(errs),
            rank_of_min=int(np.argmin(errs)) + 1)
    # A3-auto selection by the data-only depth score (not offset RMS)
    hyp_scores = []
    for k, h in enumerate(hyps):
        Th = np.block([[h['R'], h['t'][:, None]], [np.zeros((1, 3)), 1]])
        sc, cov = depth_score(cloud, K, Th, da3, H, W)
        hyp_scores.append((sc, cov, k, Th))
    hyp_scores.sort(key=lambda x: x[0])
    if hyp_scores:
        sc, cov, k, Th = hyp_scores[0]
        rre, rte_c = pose_err(T, Th)
        rte_t = float(np.linalg.norm(Th[:3, 3] - T[:3, 3]))
        out['A3_auto_depth'] = dict(
            hyp=k, score=round(sc, 4), cov=round(cov, 3),
            rre=round(float(rre), 2), rte_center=round(float(rte_c), 3),
            rte_t=round(rte_t, 3),
            ok=bool(rre <= 5 and rte_t <= 0.1))
    # B1 (no GT in the pool): candidates are the A3 hypotheses only.
    cand = []
    for sc, cov, k, Th in hyp_scores[:10]:
        cand.append(dict(name=f'hyp{k}', T=Th, score=sc, cov=cov))
    cand = [c for c in cand if np.isfinite(c['score'])]
    cand.sort(key=lambda c: c['score'])
    if cand:
        sel = cand[0]
        rre, rte_c = pose_err(T, sel['T'])
        rte_t = float(np.linalg.norm(sel['T'][:3, 3] - T[:3, 3]))
        recall = [pose_err(T, c['T'])[0] <= 5
                  and np.linalg.norm(c['T'][:3, 3] - T[:3, 3]) <= 0.1 for c in cand]
        out['B1_nogt'] = dict(n=len(cand), selected=sel['name'],
                              sel_rre=round(float(rre), 2),
                              sel_rte_center=round(float(rte_c), 3),
                              sel_rte_t=round(rte_t, 3),
                              sel_ok=bool(rre <= 5 and rte_t <= 0.1),
                              pool_has_pass=bool(any(recall)),
                              top=[(c['name'], round(c['score'], 4),
                                    round(c['cov'], 3)) for c in cand[:5]])
        # oracle diagnostic only: where would GT rank in this pool?
        sc_gt, cov_gt = depth_score(cloud, K, T, da3, H, W)
        rank_gt = 1 + sum(1 for c in cand if c['score'] < sc_gt)
        out['B1_nogt']['diag_gt_rank'] = int(rank_gt)
        out['B1_nogt']['diag_gt_score'] = round(float(sc_gt), 4)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    json.dump(out, open(f'experiments/freereg_sparse_match/planes_auto_pair{pi}.json', 'w'),
              indent=2)


if __name__ == '__main__':
    for pi in (int(x) for x in sys.argv[1:]) if len(sys.argv) > 1 else (5, 6, 0):
        run(pi)
