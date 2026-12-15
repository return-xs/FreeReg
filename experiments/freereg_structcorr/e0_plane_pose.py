"""E0: end-to-end structural correspondence -> pose, plane-arrangement v0.

Inputs per pair: source DA3 metric depth + source plane labels; target dense
depth + target plane labels.  Plane parameters are re-fitted from the labels.
Correspondence is training-free: two non-parallel plane pairs generate R
(normal-sign enumeration), matched normals give t, then capacity/free matching
and robust refinement.  GT is used only for evaluation.

Run:  python experiments/freereg_structcorr/e0_plane_pose.py --indices 1,2,3,4,5,6,7,8
"""
import argparse
import json
import pickle
import sys
import time
from itertools import combinations, permutations
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_creasepnp import common as C  # noqa: E402

CACHE = ROOT / 'output/matchanything/strict_holdout_cache_roma.pkl'
EDGE = ROOT / 'output/freereg_creasepnp/edgeviz'
DA3 = ROOT / 'output/freereg_da3/strict-full-scannet'
OUT = ROOT / 'output/freereg_structcorr'
OUT.mkdir(parents=True, exist_ok=True)


def backproject(D, K):
    H, W = D.shape
    v, u = np.meshgrid(np.arange(H, dtype=np.float32),
                       np.arange(W, dtype=np.float32), indexing='ij')
    return np.stack([(u - K[0, 2]) / K[0, 0] * D,
                     (v - K[1, 2]) / K[1, 1] * D, D], -1)


def fit_planes(L, D, K, min_support=250, max_planes=14, max_rms=0.08):
    """Fit (n,d,c,support,rms) per label from depth; no RANSAC."""
    X = backproject(D, K)
    valid = (D > 0) & np.isfinite(D) & (L >= 0)
    out = []
    for j in np.unique(L[valid]):
        sel = valid & (L == j)
        pts = X[sel]
        if len(pts) < min_support:
            continue
        c = pts.mean(0)
        Q = pts - c
        _, s, vt = np.linalg.svd(Q, full_matrices=False)
        n = vt[2] / (np.linalg.norm(vt[2]) + 1e-9)
        d = float(n @ c)
        # orient the visible side toward the camera at the origin: n.c < 0
        if d > 0:
            n, d = -n, -d
        rms = float(np.sqrt(np.mean((Q @ n) ** 2)))
        if rms > max_rms:
            continue
        step = max(1, len(pts) // 4000)
        mask = (L == j)
        b = mask.copy()
        b[1:, :] &= mask[:-1, :]; b[:-1, :] &= mask[1:, :]
        b[:, 1:] &= mask[:, :-1]; b[:, :-1] &= mask[:, 1:]
        b = mask & ~b
        bpts = X[b]
        bstep = max(1, len(bpts) // 2000)
        out.append(dict(label=int(j), n=n.astype(np.float64), d=d,
                        c=c.astype(np.float64), support=int(len(pts)),
                        rms=rms, pts=pts[::step].astype(np.float64),
                        bpts=bpts[::bstep].astype(np.float64)))
    out.sort(key=lambda p: -p['support'])
    return merge_planes(out)[:max_planes]


def merge_planes(planes, ang_tol=8.0, d_tol=0.06):
    keep = []
    for p in planes:
        dup = False
        for q in keep:
            ang = np.degrees(np.arccos(np.clip(p['n'] @ q['n'], -1, 1)))
            if ang < ang_tol and abs(p['d'] - q['d']) < d_tol:
                q['support'] += p['support']
                dup = True
                break
        if not dup:
            keep.append(p)
    return keep


def estimate_up(planes, ang_tol=10.0, min_vert=0.5):
    """Dominant near-horizontal normal group; camera y is down -> up has n_y<0."""
    if not planes:
        return None
    best = None
    for i, p in enumerate(planes):
        if abs(p['n'][1]) < min_vert:
            continue
        grp = [q for q in planes
               if abs(q['n'][1]) >= min_vert and
               np.degrees(np.arccos(np.clip(p['n'] @ q['n'], -1, 1))) < ang_tol]
        w = sum(q['support'] for q in grp)
        if best is None or w > best[0]:
            best = (w, p['n'])
    if best is None:
        return None
    up = best[1].copy()
    if up[1] > 0:
        up = -up
    return up / (np.linalg.norm(up) + 1e-9)


def kabsch(a, b, w=None):
    """R with R a_i ~= b_i (both 3xN), det=+1."""
    if w is None:
        w = np.ones(len(a))
    H = (a * w[:, None]).T @ b
    U, _, Vt = np.linalg.svd(H)
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(Vt.T @ U.T))
    return Vt.T @ D @ U.T


def match_planes(R, t, S, T, ang_thr=15.0, off_thr=0.12, use_t=True):
    """Match each source plane to the best target plane under (R,t)."""
    ms = []
    for i, p in enumerate(S):
        pred = R @ p['n']
        dots = np.array([pred @ q['n'] for q in T])
        j = int(np.argmax(dots))
        ang = np.degrees(np.arccos(np.clip(dots[j], -1, 1)))
        if ang > ang_thr:
            continue
        sign = 1.0
        res = abs(T[j]['n'] @ t + p['d'] - T[j]['d']) if use_t else 0.0
        if res > off_thr:
            continue
        ms.append((res, i, j, sign, ang))
    # greedy one-to-one target (source is already unique)
    ms.sort()
    used, keep = set(), []
    for m in ms:
        _, i, j, sign, ang = m
        if j in used:
            continue
        used.add(j)
        keep.append(m)
    return keep


def solve_t(matches, S, T):
    rows, rhs = [], []
    for _, i, j, sign, _ in matches:
        rows.append(T[j]['n'])
        rhs.append(T[j]['d'] - S[i]['d'])
    A = np.asarray(rows)
    b = np.asarray(rhs)
    M = A.T @ A
    w, _ = np.linalg.eigh(M)
    if w[-1] <= 1e-12 or np.sqrt(max(w[0], 0.0) / w[-1]) < 0.03:
        return None
    return np.linalg.lstsq(A, b, rcond=None)[0]


def refine(R, t, S, T, iters=4):
    for _ in range(iters):
        ms = match_planes(R, t, S, T, ang_thr=12.0, off_thr=0.08)
        if len(ms) < 3:
            break
        a = np.stack([S[i]['n'] for _, i, _, _, _ in ms])
        b = np.stack([T[j]['n'] for _, _, j, sign, _ in ms])
        w = np.array([S[i]['support'] for _, i, _, _, _ in ms], float)
        R2 = kabsch(a, b, w)
        t2 = solve_t(ms, S, T)
        if t2 is None:
            break
        if np.linalg.norm(t2 - t) < 1e-4 and np.linalg.norm(R2 - R) < 1e-4:
            R, t = R2, t2
            break
        R, t = R2, t2
    return R, t


def hypothesis_R(n1, n2, m1, m2):
    """R with R n1 ~ m1, R n2 ~ m2 (signs already in m)."""
    a = np.stack([n1, n2])
    b = np.stack([m1, m2])
    return kabsch(a, b)


def run_pair(idx, max_planes=14, pair_ang_tol=12.0):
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
    S = fit_planes(Ls, Ds, C.K_S, max_planes=max_planes)
    T = fit_planes(Lt, Dt, C.K_T, max_planes=max_planes)
    up_s, up_t = estimate_up(S), estimate_up(T)
    t0 = time.time()

    # target pair angles for pruning
    tgt_pairs = []
    for j, k in combinations(range(len(T)), 2):
        ca = abs(T[j]['n'] @ T[k]['n'])
        ang = np.degrees(np.arccos(np.clip(ca, -1, 1)))
        if 20.0 <= ang <= 160.0:
            tgt_pairs.append((j, k, ang))

    best = None
    n_hyp = 0
    for i, k in combinations(range(len(S)), 2):
        ca = abs(S[i]['n'] @ S[k]['n'])
        ang_s = np.degrees(np.arccos(np.clip(ca, -1, 1)))
        if not (20.0 <= ang_s <= 160.0):
            continue
        for j, l, ang_t in tgt_pairs:
            if abs(ang_s - ang_t) > pair_ang_tol:
                continue
            for (jj, ll) in ((j, l), (l, j)):
                    m1 = T[jj]['n']
                    m2 = T[ll]['n']
                    R = hypothesis_R(S[i]['n'], S[k]['n'], m1, m2)
                    # quick check on seed pair
                    err = np.degrees(np.arccos(np.clip(
                        (R @ S[i]['n']) @ m1, -1, 1)))
                    err2 = np.degrees(np.arccos(np.clip(
                        (R @ S[k]['n']) @ m2, -1, 1)))
                    if err > 20 or err2 > 20:
                        continue
                    if up_s is not None and up_t is not None:
                        cos_up = float((R @ up_s) @ up_t)
                        if cos_up < np.cos(np.radians(30.0)):
                            continue
                    n_hyp += 1
                    ms0 = match_planes(R, np.zeros(3), S, T,
                                       ang_thr=20.0, off_thr=1e9, use_t=False)
                    if len(ms0) < 3:
                        continue
                    t = solve_t(ms0, S, T)
                    if t is None:
                        continue
                    ms = match_planes(R, t, S, T, ang_thr=15.0, off_thr=0.12)
                    if len(ms) < 3:
                        continue
                    score = len(ms) - 0.1 * sum(m[0] for m in ms)
                    if best is None or score > best['score']:
                        best = dict(R=R.copy(), t=t.copy(), score=score,
                                    matches=ms)
    if best is None:
        return dict(pair=idx, scene=scene, src=src, tgt=tgt, ok=False,
                    reason='no_hypothesis', n_src=len(S), n_tgt=len(T),
                    n_hyp=n_hyp, time=time.time() - t0)
    R, t = refine(best['R'], best['t'], S, T)
    if up_s is not None and up_t is not None:
        if float((R @ up_s) @ up_t) < np.cos(np.radians(30.0)):
            return dict(pair=idx, scene=scene, src=src, tgt=tgt, ok=False,
                        reason='up_flip', n_src=len(S), n_tgt=len(T),
                        n_hyp=n_hyp, time=time.time() - t0)
    ms = match_planes(R, t, S, T, ang_thr=12.0, off_thr=0.08)
    if len(ms) < 3:
        return dict(pair=idx, scene=scene, src=src, tgt=tgt, ok=False,
                    reason='too_few_final_matches', n_src=len(S), n_tgt=len(T),
                    n_hyp=n_hyp, time=time.time() - t0)
    T_st = np.eye(4)
    T_st[:3, :3] = R
    T_st[:3, 3] = t
    rre, rte = C.pose_err(e['gt'], T_st)
    return dict(pair=idx, scene=scene, src=src, tgt=tgt, ok=True,
                rre=float(rre), rte=float(rte), n_match=len(ms),
                n_src=len(S), n_tgt=len(T), n_hyp=n_hyp,
                time=time.time() - t0,
                T=T_st.tolist(),
                matches=[(int(i), int(j), float(sign)) for _, i, j, sign, _ in ms])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--indices', default='1,2,3,4,5,6,7,8')
    ap.add_argument('--out', default='e0_plane_pose.json')
    args = ap.parse_args()
    inds = [int(x) for x in args.indices.split(',') if x.strip()]
    rows = []
    for idx in inds:
        r = run_pair(idx)
        rows.append(r)
        if r.get('ok'):
            print(f"pair {idx:2d} {r['scene']} S/T {r['n_src']}/{r['n_tgt']} "
                  f"hyp {r['n_hyp']:5d} match {r['n_match']:2d} "
                  f"RRE {r['rre']:.2f} RTE {r['rte']:.3f} "
                  f"{r['time']:.1f}s", flush=True)
        else:
            print(f"pair {idx:2d} {r['scene']} S/T {r['n_src']}/{r['n_tgt']} "
                  f"hyp {r['n_hyp']:5d} FAIL {r['reason']} "
                  f"{r['time']:.1f}s", flush=True)
    json.dump(rows, open(OUT / args.out, 'w'), indent=1)
    print('saved', OUT / args.out)


if __name__ == '__main__':
    main()
