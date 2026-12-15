"""E57c: floor-anchor audit + direct (t, alpha) solve, one-to-one validation.

Reviewer 01a26abc found the earlier run's failure mode: `floor` was assigned to
EVERY plane parallel to the gravity normal and then the first one was taken, so
on pairs 2-5 the anchor was a lid/table, not the floor -- the correct rotation
never entered the candidate set.

Fixes here:
  * enumerate every horizontal plane on each side as the floor anchor;
  * solve t and alpha = 1/s in ONE linear system [n_c, -d_c][t; alpha] = -d_w
    (the old code alternated t and s);
  * validation matches cloud planes to image planes ONE-TO-ONE (greedy by
    normal angle, each image plane used at most once), so a wrong pose cannot
    score high by re-using the same image label many times;
  * a GT-based diagnostic reports the best RRE present in the candidate set
    (audit only, not used for selection).
"""
import itertools
import json
import sys
import time

import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')

from experiments.freereg_elemgraph.detect_elements import floor_plane  # noqa: E402
from experiments.freereg_elemgraph.e50_detect_pipeline import pose_err  # noqa: E402
from experiments.freereg_multiedge.common import load_pair, project  # noqa: E402
from experiments.freereg_multiedge.planeworld import cloud_planes, image_planes  # noqa: E402

TOPK = 60
MAX_ANCHOR = 6


def solve_R(Nw, Nc):
    H = Nc.T @ Nw
    U, S, Vt = np.linalg.svd(H)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R, float(np.sqrt(np.mean(np.sum((Nw @ R.T - Nc) ** 2, 1))))


def solve_t_alpha(Nc, dc, dw):
    """[n_c, -d_c] [t; alpha] = -d_w, alpha = 1/s > 0."""
    A = np.hstack([Nc, -dc[:, None]])
    b = -dw
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    t, alpha = x[:3], float(x[3])
    if alpha <= 0:
        return None, None
    s = 1.0 / alpha
    resid = float(np.sqrt(np.mean((A @ x - b) ** 2)))
    sv = np.linalg.svd(A, compute_uv=False)
    return t, dict(s=s, alpha=alpha, resid=resid, cond=float(sv[-1] / max(sv[0], 1e-9)))


def one_to_one_agree(R, T, CP, IP, Limg, K, W, H):
    """Greedy one-to-one plane matching; returns weighted label agreement."""
    Nimg = np.stack([p['n_c'] for p in IP])
    pairs = []
    for ci, p in enumerate(CP):
        ncam = R @ p['n_w']
        ang = np.degrees(np.arccos(np.clip(np.abs(Nimg @ ncam), -1, 1)))
        for ii in range(len(IP)):
            pairs.append((ang[ii], ci, ii))
    pairs.sort(key=lambda x: x[0])
    used_c, used_i = set(), set()
    tot, wsum = 0.0, 0.0
    for a, ci, ii in pairs:
        if a > 25 or ci in used_c or ii in used_i:
            continue
        used_c.add(ci); used_i.add(ii)
        p = CP[ci]
        uv, ok, z = project(p['pts'][::4], K, T, W, H)
        if ok.sum() < 30:
            continue
        ui = np.clip(np.round(uv[ok, 0]).astype(int), 0, W - 1)
        vi = np.clip(np.round(uv[ok, 1]).astype(int), 0, H - 1)
        frac = float(np.mean(Limg[vi, ui] == ii))
        w = np.sqrt(p['npx'])
        tot += w * frac; wsum += w
    return tot / max(wsum, 1e-9), len(used_c)


def main(pairs=None):
    pairs = pairs or list(range(7))
    rows = []
    for pi in pairs:
        P = load_pair(pi)
        H, W = P['image'].shape[:2]
        t0 = time.time()
        IP, Limg = image_planes(P)
        CP = cloud_planes(P['cloud'])
        nfl, dfl, _ = floor_plane(P['cloud'])
        # horizontal anchors on both sides
        ianch = [j for j, p in enumerate(IP) if abs(float(p['n_c'] @ IP[0]['n_c'])) > 0.85]
        canch = [j for j, p in enumerate(CP) if p.get('horiz')]
        ianch = ianch[:MAX_ANCHOR]; canch = canch[:MAX_ANCHOR]
        if not ianch or not canch:
            rows.append(dict(pair=pi, ok=False, why='no anchor', n_img=len(IP), n_cld=len(CP)))
            print(rows[-1], flush=True); continue
        cands = []
        for i0 in ianch:
            for c0 in canch:
                # keep the 4 largest non-anchor planes on each side: the audit
                # only needs the structurally dominant planes, and the full
                # cross product explodes on scenes with 10+ planes
                i_rest = sorted([j for j in range(len(IP)) if j != i0],
                                key=lambda j: -IP[j]['npx'])[:4]
                c_rest = sorted([j for j in range(len(CP)) if j != c0],
                                key=lambda j: -CP[j]['npx'])[:4]
                for itrip in itertools.combinations(i_rest, 3):
                    for ctrip in itertools.combinations(c_rest, 3):
                        for perm in itertools.permutations(range(3)):
                            sel_i = [i0] + [itrip[k] for k in perm]
                            sel_c = [c0] + list(ctrip)
                            Nw = np.stack([CP[j]['n_w'] for j in sel_c])
                            Nc0 = np.stack([IP[j]['n_c'] for j in sel_i])
                            if (np.linalg.svd(Nc0, compute_uv=False)[-1] < 0.15 or
                                    np.linalg.svd(Nw, compute_uv=False)[-1] < 0.15):
                                continue
                            for flips in itertools.product((1, -1), repeat=4):
                                Nc = Nc0 * np.array(flips)[:, None]
                                dc = np.array([IP[j]['d_c'] for j in sel_i]) * np.array(flips)
                                dw = np.array([CP[j]['d_w'] for j in sel_c])
                                R, nres = solve_R(Nw, Nc)
                                if nres > 0.30:
                                    continue
                                t, info = solve_t_alpha(Nc, dc, dw)
                                if t is None or not (0.2 < info['s'] < 5.0):
                                    continue
                                if info['cond'] < 1e-4:
                                    continue
                                T = np.eye(4); T[:3, :3] = R; T[:3, 3] = t
                                # camera must be ABOVE the floor (signed height)
                                Rm, tm = T[:3, :3], T[:3, 3]
                                C = -Rm.T @ tm
                                h = float(nfl @ C - dfl)
                                if not (0.4 < abs(h) < 2.3):
                                    continue
                                cands.append((nres + info['resid'], T, info['s'], sel_i, sel_c))
        cands.sort(key=lambda x: x[0])
        best = None
        best_rre_in_set = 1e9
        for score0, T, s, sel_i, sel_c in cands[:TOPK]:
            rre, rte, rce = pose_err(P['T'], T)
            best_rre_in_set = min(best_rre_in_set, rre)
            agree, nmatch = one_to_one_agree(T[:3, :3], T, CP, IP, Limg, P['K'], W, H)
            if best is None or agree > best[0]:
                best = (agree, T, s, agree, nmatch, rre, rte, sel_i, sel_c, score0)
        if best is None:
            rows.append(dict(pair=pi, ok=False, why='no candidate', ncand=len(cands),
                             best_rre=round(best_rre_in_set, 1)))
            print(rows[-1], flush=True); continue
        agree, T, s, ag, nm, rre, rte, sel_i, sel_c, sc0 = best
        row = dict(pair=pi, ok=True, ncand=len(cands), s=round(s, 3),
                   agree=round(ag, 3), nmatch=nm,
                   rre=round(rre, 2), rte=round(rte, 3),
                   best_rre_in_set=round(best_rre_in_set, 2),
                   pass_=bool(rre <= 5 and rte <= 0.2),
                   anchors=[int(sel_i[0]), int(sel_c[0])],
                   t=round(time.time() - t0, 1))
        rows.append(row)
        print(row, flush=True)
    ok = [r for r in rows if r.get('ok')]
    npass = sum(bool(r.get('pass_')) for r in ok)
    print('\ncoverage %d/%d  success %d/%d' % (len(ok), len(rows), npass, len(ok)))
    if ok:
        print('RRE med %.2f  RTE med %.3f' % (np.median([r['rre'] for r in ok]),
                                              np.median([r['rte'] for r in ok])))
        print('best RRE inside candidate set (audit):',
              ' '.join('%d:%.1f' % (r['pair'], r['best_rre_in_set']) for r in ok))
    json.dump(rows, open('experiments/freereg_multiedge/e57c_plane_pose.json', 'w'), indent=1)


if __name__ == '__main__':
    main([int(x) for x in sys.argv[1:]] or None)
