"""E57b: plane-based pose from the two structural segmentations.

Both sides produce planes:
  image : proto_planes.segment_planes(DA3 depth) -> (n, d) in DA3 (scale-unknown)
  cloud : RANSAC on the cloud                     -> (n, d) in metres (world)

DA3 depth is monocular: metric only up to a scale s, so the image plane offset
is d_DA3 = s * d_true.  The pose therefore has 7 unknowns (R, t, s):

    n_c = R n_w ,      n_c . t + d_w = d_c / s

We enumerate correspondences of FOUR planes (floor + 3 others; three planes
leave a one-parameter family for (t, s)), solve R by Kabsch, then alternate t
(linear) and s (scalar LS), and validate on data not fitted: cloud plane points
projected into the image label map (MATCHED label, not 'any label'), and cloud
plane-intersection points against the image edge skeleton.
"""
import itertools
import json
import sys
import time

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')

from experiments.freereg_elemgraph.detect_elements import floor_plane  # noqa: E402
from experiments.freereg_elemgraph.e50_detect_pipeline import pose_err  # noqa: E402
from experiments.freereg_multiedge.common import load_pair, project  # noqa: E402
from experiments.freereg_multiedge.planeworld import (  # noqa: E402
    cloud_planes, image_planes, plane_lines)
from experiments.freereg_multiedge.structedge import structural_edges  # noqa: E402

TOPK = 60


def solve_R(Nw, Nc):
    H = Nc.T @ Nw
    U, S, Vt = np.linalg.svd(H)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R, float(np.sqrt(np.mean(np.sum((Nw @ R.T - Nc) ** 2, 1))))


def solve_t_s(Nc, dc, Nw, dw, iters=8):
    s = 1.0
    t = np.zeros(3)
    for _ in range(iters):
        t = np.linalg.lstsq(Nc, dc / s - dw, rcond=None)[0]
        d_true = Nc @ t + dw
        den = float(np.sum(d_true ** 2))
        if den < 1e-9:
            return None, None, None
        s = float(np.sum(dc * d_true) / den)
        if not (0.2 < s < 2.5):
            return None, None, None
    resid = float(np.sqrt(np.mean((Nc @ t + dw - dc / s) ** 2)))
    return t, s, resid


def match_and_refine(R, IP, CP, min_ang=25.0):
    """Re-match ALL cloud planes to image planes by normal (scale-free) and
    re-solve (t, s) with the full set -- 4 planes leave the scale poorly
    conditioned, the full set does not."""
    Nimg = np.stack([p['n_c'] for p in IP])
    rows = []
    for p in CP:
        ncam = R @ p['n_w']
        ang = np.degrees(np.arccos(np.clip(np.abs(Nimg @ ncam), -1, 1)))
        j = int(np.argmin(ang))
        if ang[j] > min_ang:
            continue
        sig = 1.0 if (Nimg[j] @ ncam) >= 0 else -1.0
        rows.append((ncam, sig * IP[j]['d_c'], p['d_w'], np.sqrt(p['npx'])))
    if len(rows) < 4:
        return None, None, None
    Nc = np.stack([r[0] for r in rows])
    dc = np.array([r[1] for r in rows])
    dw = np.array([r[2] for r in rows])
    w = np.array([r[3] for r in rows])
    w = w / w.sum()
    s = 1.0
    t = np.zeros(3)
    for _ in range(20):
        A = Nc * w[:, None]
        b = (dc / s - dw) * w
        t = np.linalg.lstsq(A, b, rcond=None)[0]
        d_true = Nc @ t + dw
        den = float(np.sum(w * d_true ** 2))
        if den < 1e-9:
            return None, None, None
        s = float(np.sum(w * dc * d_true) / den)
        if not (0.2 < s < 2.5):
            return None, None, None
    resid = float(np.sqrt(np.mean((Nc @ t + dw - dc / s) ** 2)))
    return t, s, resid


def main(pairs=None):
    pairs = pairs or list(range(7))
    rows = []
    for pi in pairs:
        P = load_pair(pi)
        H, W = P['image'].shape[:2]
        t0 = time.time()
        IP, Limg = image_planes(P)
        CP = cloud_planes(P['cloud'])
        E = structural_edges(P, L=Limg, planes=[dict(n=p['n_c']) for p in IP])
        dt_skel = ndi.distance_transform_edt(~E['skeleton'])
        lines = plane_lines(P['cloud'], CP)
        nfloor, df, _ = floor_plane(P['cloud'])
        ifl = [j for j, p in enumerate(IP) if p['floor']]
        cfl = [j for j, p in enumerate(CP) if p['floor']]
        if not ifl or not cfl:
            rows.append(dict(pair=pi, ok=False, why='no floor', n_img=len(IP), n_cld=len(CP)))
            print(rows[-1], flush=True); continue
        i0, c0 = ifl[0], cfl[0]
        i_rest = [j for j in range(len(IP)) if j != i0]
        c_rest = [j for j in range(len(CP)) if j != c0]
        cands = []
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
                        t, s, resid = solve_t_s(Nc, dc, Nw, dw)
                        if t is None:
                            continue
                        T = np.eye(4); T[:3, :3] = R; T[:3, 3] = t
                        cands.append((nres + resid, T, s, sel_i, sel_c))
        cands.sort(key=lambda x: x[0])
        best = None
        for score0, T, s, sel_i, sel_c in cands[:TOPK]:
            variants = [(T, s)]
            t2, s2, r2 = match_and_refine(T[:3, :3], IP, CP)
            if t2 is not None:
                T2 = np.eye(4); T2[:3, :3] = T[:3, :3]; T2[:3, 3] = t2
                variants.append((T2, s2))
            for Tv, sv in variants:
                v = validate(P, Tv, CP, lines, IP, Limg, dt_skel, H, W, nfloor, df)
                if v is None:
                    continue
                if best is None or v['score'] > best[0]:
                    best = (v['score'], Tv, sv, v, sel_i, sel_c, score0)
        if best is None:
            rows.append(dict(pair=pi, ok=False, why='no candidate', n_img=len(IP),
                             n_cld=len(CP), ncand=len(cands)))
            print(rows[-1], flush=True); continue
        sc, T, s, v, sel_i, sel_c, score0 = best
        rre, rte, rce = pose_err(P['T'], T)
        row = dict(pair=pi, ok=True, n_img=len(IP), n_cld=len(CP), cands=len(cands),
                   s=round(s, 3), agree=round(v['agree'], 3), edge=round(v['edge'], 2),
                   h=round(v['h'], 2), rre=round(rre, 2), rte=round(rte, 3),
                   pass_=bool(rre <= 5 and rte <= 0.2),
                   sel=[[int(x) for x in sel_i], [int(x) for x in sel_c]],
                   t=round(time.time() - t0, 1))
        rows.append(row)
        print(row, flush=True)
    ok = [r for r in rows if r.get('ok')]
    npass = sum(bool(r.get('pass_')) for r in ok)
    print('\ncoverage %d/%d  success %d/%d (of solved)' % (len(ok), len(rows), npass, len(ok)))
    if ok:
        print('RRE med %.2f  RTE med %.3f' % (np.median([r['rre'] for r in ok]),
                                              np.median([r['rte'] for r in ok])))
    json.dump(rows, open('experiments/freereg_multiedge/e57_plane_pose.json', 'w'), indent=1)


def validate(P, T, CP, lines, IP, Limg, dt_skel, H, W, nfloor, df):
    R, t = T[:3, :3], T[:3, 3]
    C = -R.T @ t
    h = abs(float(nfloor @ C - df))
    if not (0.5 < h < 2.2):
        return None
    Nimg = np.stack([p['n_c'] for p in IP])
    tot, wsum = 0.0, 0.0
    for p in CP:
        ncam = R @ p['n_w']
        ang = np.degrees(np.arccos(np.clip(np.abs(Nimg @ ncam), -1, 1)))
        j = int(np.argmin(ang))
        if ang[j] > 25:
            continue
        uv, ok, z = project(p['pts'][::4], P['K'], T, W, H)
        if ok.sum() < 30:
            continue
        ui = np.clip(np.round(uv[ok, 0]).astype(int), 0, W - 1)
        vi = np.clip(np.round(uv[ok, 1]).astype(int), 0, H - 1)
        frac = float(np.mean(Limg[vi, ui] == j))
        w = np.sqrt(p['npx'])
        tot += w * frac; wsum += w
    agree = tot / max(wsum, 1e-9)
    edge = validate_edges(T, lines, P['K'], W, H, dt_skel)
    return dict(agree=agree, edge=edge, h=h,
                score=agree - 0.01 * min(edge, 30.0))


def validate_edges(T, lines, K, W, H, dt_skel):
    if not lines:
        return 30.0
    pts = np.vstack([l['pts'][::3] for l in lines])
    uv, ok, z = project(pts, K, T, W, H)
    if ok.sum() < 20:
        return 30.0
    ui = np.clip(np.round(uv[ok, 0]).astype(int), 0, W - 1)
    vi = np.clip(np.round(uv[ok, 1]).astype(int), 0, H - 1)
    return float(np.median(dt_skel[vi, ui]))


if __name__ == '__main__':
    main([int(x) for x in sys.argv[1:]] or None)
