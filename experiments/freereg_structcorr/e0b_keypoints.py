"""E0b: plane arrangement + keypoint graph (triple corners, crease endpoints).

Keypoints are metric 3D points on both sides (DA3 / measured depth).  They are
matched by type + geometric signature (no learned descriptor), then a 3-point
RANSAC/Kabsch gives a pose; planes refine it.  GT is evaluation only.

Run: python experiments/freereg_structcorr/e0b_keypoints.py --indices 1,2,3,4,5,6,7,8
"""
import argparse
import json
import pickle
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_creasepnp import common as C  # noqa: E402
from experiments.freereg_structcorr.e0_plane_pose import (  # noqa: E402
    fit_planes, match_planes, solve_t, kabsch, estimate_up,
    CACHE, DA3, EDGE, OUT, run_pair as plane_run)


def norm_plane(pr):
    if not pr.get('ok'):
        return pr
    pr = dict(pr)
    pr['nS'] = pr.get('n_src', pr.get('nS', 0))
    pr['nT'] = pr.get('n_tgt', pr.get('nT', 0))
    pr['n_plane'] = pr.get('n_match', pr.get('n_plane', 0))
    base = max(pr['nS'], 1)
    pr.setdefault('IR', pr['n_plane'] / base)
    return pr


def extract_keypoints(planes, ang_min=20.0, support_tol=0.15,
                      max_triples=300):
    trees = [cKDTree(p['pts']) for p in planes]
    btr = [cKDTree(p['bpts']) if len(p.get('bpts', [])) else None for p in planes]
    kps = []
    n = len(planes)
    for i, j, k in combinations(range(n), 3):
        ns = [planes[i]['n'], planes[j]['n'], planes[k]['n']]
        angs = []
        ok = True
        for a, b in combinations(range(3), 2):
            ca = abs(ns[a] @ ns[b])
            ang = np.degrees(np.arccos(np.clip(ca, -1, 1)))
            if ang < ang_min or ang > 160.0:
                ok = False
                break
            angs.append(ang)
        if not ok:
            continue
        A = np.stack(ns)
        if np.linalg.matrix_rank(A, tol=1e-6) < 3:
            continue
        b = np.array([planes[i]['d'], planes[j]['d'], planes[k]['d']])
        x = np.linalg.solve(A, b)
        if x[2] < 0.15 or np.linalg.norm(x) > 30.0:
            continue
        ds = [trees[q].query(x)[0] for q in (i, j, k)]
        if max(ds) > support_tol:
            continue
        # true corner: near the *boundary* of all three patches
        if any(btr[q] is None or btr[q].query(x)[0] > 0.12 for q in (i, j, k)):
            continue
        kps.append(dict(type='triple', x=x, planes=(i, j, k),
                        angles=tuple(sorted(angs)),
                        hand=float(np.sign(np.linalg.det(A))),
                        support=float(min(planes[q]['support'] for q in (i, j, k))),
                        resid=float(max(ds))))
        if len(kps) >= max_triples:
            break
    # crease endpoints
    for i, j in combinations(range(n), 2):
        ni, nj = planes[i]['n'], planes[j]['n']
        u = np.cross(ni, nj)
        lu = np.linalg.norm(u)
        if lu < np.sin(np.radians(ang_min)):
            continue
        u /= lu
        A = np.stack([ni, nj, u])
        if np.linalg.matrix_rank(A, tol=1e-6) < 3:
            continue
        p0 = np.linalg.solve(A, np.array([planes[i]['d'], planes[j]['d'], 0.0]))
        Pi = planes[i]['pts']
        sel = np.abs(Pi @ nj - planes[j]['d']) < 0.05
        if sel.sum() < 50:
            continue
        t = (Pi[sel] - p0) @ u
        lo, hi = np.percentile(t, 1), np.percentile(t, 99)
        length = float(hi - lo)
        if length < 0.25:
            continue
        dihedral = float(np.degrees(np.arccos(np.clip(ni @ nj, -1, 1))))
        for te in (lo, hi):
            x = p0 + te * u
            if x[2] < 0.15 or np.linalg.norm(x) > 30.0:
                continue
            if trees[j].query(x)[0] > support_tol:
                continue
            # keep only physical junctions: a third plane boundary meets here
            third = [q for q in range(n) if q not in (i, j) and
                     btr[q] is not None and btr[q].query(x)[0] < 0.12]
            if not third:
                continue
            kps.append(dict(type='crease', x=x, planes=(i, j),
                            dihedral=dihedral, length=length,
                            support=float(min(planes[i]['support'],
                                              planes[j]['support'])),
                            resid=float(trees[j].query(x)[0])))
    # dedup: triple wins over crease at the same physical corner
    triples = [k for k in kps if k['type'] == 'triple']
    creases = [k for k in kps if k['type'] == 'crease']
    out = list(triples)
    for c in creases:
        if all(np.linalg.norm(c['x'] - t['x']) > 0.06 for t in triples):
            out.append(c)
    return out


def kp_pairs(KS, KT, ang_tol=12.0, len_lo=0.6, len_hi=1.6, max_per_src=30):
    pairs = []
    for si, s in enumerate(KS):
        cand = []
        for ti, t in enumerate(KT):
            if s['type'] != t['type']:
                continue
            if s['type'] == 'triple':
                if s['hand'] != t['hand']:
                    continue
                d = max(abs(a - b) for a, b in zip(s['angles'], t['angles']))
                if d > ang_tol:
                    continue
                score = d
            else:
                d = abs(s['dihedral'] - t['dihedral'])
                if d > ang_tol:
                    continue
                r = s['length'] / max(t['length'], 1e-6)
                if not (len_lo <= r <= len_hi):
                    continue
                score = d + 10.0 * abs(np.log(r))
            cand.append((score, ti))
        cand.sort()
        for score, ti in cand[:max_per_src]:
            pairs.append((si, ti, score))
    return pairs


def ransac_kp(KS, KT, pairs, iters=3000, thr=0.15, seed=0):
    if len(pairs) < 3:
        return None
    rng = np.random.RandomState(seed)
    Aall = np.stack([k['x'] for k in KS])
    Ball = np.stack([k['x'] for k in KT])
    best = None
    for _ in range(iters):
        idx = rng.choice(len(pairs), 3, replace=False)
        sel = [pairs[q] for q in idx]
        if len({s for s, _, _ in sel}) < 3 or len({t for _, t, _ in sel}) < 3:
            continue
        A = np.stack([KS[s]['x'] for s, _, _ in sel])
        B = np.stack([KT[t]['x'] for _, t, _ in sel])
        if np.linalg.matrix_rank(A - A.mean(0), tol=1e-6) < 2:
            continue
        R = kabsch(A, B)
        t = B.mean(0) - R @ A.mean(0)
        pred = Aall @ R.T + t
        d = np.linalg.norm(Ball[None, :, :] - pred[:, None, :], axis=2)
        # type-compatible nearest target
        for i in range(len(KS)):
            row = d[i].copy()
            bad = [j for j, q in enumerate(KT) if q['type'] != KS[i]['type']]
            row[bad] = 1e9
            j = int(np.argmin(row))
            if row[j] >= thr:
                d[i, :] = 1e9
        inl_s = np.where(d.min(1) < thr)[0]
        inl_t = d.argmin(1)[inl_s]
        if len(set(inl_t.tolist())) != len(inl_t):
            # greedy one-to-one by distance
            order = np.argsort(d[inl_s, inl_t])
            used, keep = set(), []
            for q in order:
                if inl_t[q] in used:
                    continue
                used.add(inl_t[q])
                keep.append(q)
            inl_s, inl_t = inl_s[keep], inl_t[keep]
        score = len(inl_s)
        if best is None or score > best[0]:
            best = (score, R, t, inl_s, inl_t)
    if best is None or best[0] < 4:
        return None
    _, R, t, inl_s, inl_t = best
    for _ in range(4):
        A = np.stack([KS[i]['x'] for i in inl_s])
        B = np.stack([KT[j]['x'] for j in inl_t])
        R = kabsch(A, B)
        t = B.mean(0) - R @ A.mean(0)
        pred = np.stack([k['x'] for k in KS]) @ R.T + t
        d = np.linalg.norm(np.stack([k['x'] for k in KT])[None] - pred[:, None], axis=2)
        # re-assign one-to-one type-compatible
        used, ns, nt = set(), [], []
        order = np.dstack(np.unravel_index(np.argsort(d, axis=None), d.shape))[0]
        for i, j in order:
            if i in ns or j in used or KS[i]['type'] != KT[j]['type']:
                continue
            if d[i, j] >= 0.12:
                break
            ns.append(int(i)); used.add(int(j)); nt.append(int(j))
        if len(ns) < 4:
            break
        inl_s, inl_t = np.array(ns), np.array(nt)
    return dict(R=R, t=t, inl_s=inl_s, inl_t=inl_t, n=len(inl_s))


def run_pair(idx):
    data = pickle.load(open(CACHE, 'rb'))['scannet']
    e = data[idx]
    scene, src, tgt = e['pair']
    Ds = np.load(DA3 / scene / 'zoe' / f'{src}.depth.gen.npy').astype(np.float32)
    Ds[~np.isfinite(Ds) | (Ds <= 0)] = 0
    Dt = np.array(Image.open(ROOT / 'data/scannet' / scene / 'query' /
                             f'{tgt}.dense.depth.png')).astype(np.float32) / 1000.0
    Dt[Dt < 0.05] = 0
    Ls = np.load(EDGE / f'src_edges_{scene}_{src}.npz')['L']
    Lt = np.load(EDGE / f'tgt_labels_{scene}_{tgt}.npz')['L']
    S = fit_planes(Ls, Ds, C.K_S, max_planes=14)
    T = fit_planes(Lt, Dt, C.K_T, max_planes=14)
    t0 = time.time()
    KS = extract_keypoints(S)
    KT = extract_keypoints(T)
    pairs = kp_pairs(KS, KT)
    kp = ransac_kp(KS, KT, pairs)
    pr = None
    if kp is None or kp['n'] < 4:
        pr = plane_run(idx)
        if pr.get('ok'):
            pr = norm_plane(pr)
            pr.update(route='plane_fallback', kS=len(KS), kT=len(KT),
                      pairs=len(pairs), kp_inlier=0,
                      time=time.time() - t0)
            return pr
        return dict(pair=idx, scene=scene, src=src, tgt=tgt, ok=False,
                    reason='kp_and_plane_failed', nS=len(S), nT=len(T),
                    kS=len(KS), kT=len(KT), pairs=len(pairs),
                    time=time.time() - t0)
    R, t = kp['R'], kp['t']
    # plane refinement under the keypoint pose
    ms = match_planes(R, t, S, T, ang_thr=15.0, off_thr=0.12)
    if len(ms) == 0:
        pr = plane_run(idx)
        if pr.get('ok'):
            pr = norm_plane(pr)
            pr.update(route='plane_fallback', kS=len(KS), kT=len(KT),
                      pairs=len(pairs), kp_inlier=int(kp['n']),
                      time=time.time() - t0)
            return pr
        return dict(pair=idx, scene=scene, src=src, tgt=tgt, ok=False,
                    reason='kp_zero_plane_match', nS=len(S), nT=len(T),
                    kS=len(KS), kT=len(KT), pairs=len(pairs),
                    time=time.time() - t0)
    if len(ms) >= 3:
        t2 = solve_t(ms, S, T)
        if t2 is not None:
            R2 = kabsch(np.stack([S[i]['n'] for _, i, _, _, _ in ms]),
                        np.stack([T[j]['n'] for _, _, j, _, _ in ms]))
            # keep keypoint translation if plane t is ill-conditioned
            R, t = R2, t2
            ms = match_planes(R, t, S, T, ang_thr=12.0, off_thr=0.08)
    T_st = np.eye(4)
    T_st[:3, :3] = R
    T_st[:3, 3] = t
    rre, rte = C.pose_err(e['gt'], T_st)
    IR = (len(ms) + kp['n']) / max(len(S) + len(KS), 1)
    return dict(pair=idx, scene=scene, src=src, tgt=tgt, ok=True,
                rre=float(rre), rte=float(rte), n_plane=len(ms),
                kp_inlier=int(kp['n']), nS=len(S), nT=len(T),
                kS=len(KS), kT=len(KT), pairs=len(pairs), IR=float(IR),
                time=time.time() - t0, T=T_st.tolist(), route='keypoint',
                plane_matches=[(int(i), int(j)) for _, i, j, _, _ in ms],
                kp_matches=[(int(i), int(j)) for i, j in
                            zip(kp['inl_s'], kp['inl_t'])])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--indices', default='1,2,3,4,5,6,7,8')
    ap.add_argument('--out', default='e0b_keypoints.json')
    args = ap.parse_args()
    inds = [int(x) for x in args.indices.split(',') if x.strip()]
    rows = []
    for idx in inds:
        r = run_pair(idx)
        rows.append(r)
        if r.get('ok'):
            print(f"pair {idx:2d} {r['scene']} planes {r['nS']}/{r['nT']} "
                  f"kp {r['kS']}/{r['kT']} pairs {r['pairs']:4d} "
                  f"inl {r['kp_inlier']:2d} plane {r['n_plane']:2d} "
                  f"IR {r['IR']:.2f} RRE {r['rre']:.2f} RTE {r['rte']:.3f} "
                  f"{r['time']:.1f}s", flush=True)
        else:
            print(f"pair {idx:2d} {r['scene']} planes {r['nS']}/{r['nT']} "
                  f"kp {r['kS']}/{r['kT']} pairs {r['pairs']:4d} FAIL "
                  f"{r['reason']} {r['time']:.1f}s", flush=True)
    json.dump(rows, open(OUT / args.out, 'w'), indent=1)
    print('saved', OUT / args.out)


if __name__ == '__main__':
    main()
