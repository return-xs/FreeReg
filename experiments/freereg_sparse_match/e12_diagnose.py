"""E12a: offline three-rung diagnosis (R1 oracle / R2 recall@K / R3 top-1).

For each of 7 pairs x 4 views:
  R1: solve with the TRUE matches only (GT projection < 8 px) -> is a correct pose reachable?
  R2: generate K<=8 data-only candidates (multi-seed SQPNP + refit, plus 3D-3D Umeyama
      RANSAC on DA3-lifted source points) and ask whether any candidate passes 5 deg/0.1 m.
  R3: score every candidate with re-rendered cloud depth vs DA3 (per-candidate scale,
      coverage gate) and ask whether the best-scoring candidate passes, where the best
      correct candidate ranks, and the score margin over the runner-up.
No training, no GT inside the score; GT is used only to label a match/candidate correct.
"""
import json
import sys

import cv2
import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
from experiments.freereg_sparse_match.common import anchors, views  # noqa: E402
from experiments.freereg_sparse_match.diag_depth_desc import fill_depth  # noqa: E402
from experiments.freereg_sparse_match.run_e11 import desc  # noqa: E402
from e9_pointline import fit_pose  # noqa: E402
from cn_crossmodal_pilot import render_depth  # noqa: E402


def pose_err(T1, T2):
    R1, t1 = T1[:3, :3], T1[:3, 3]
    R2, t2 = T2[:3, :3], T2[:3, 3]
    re = np.degrees(np.arccos(np.clip((np.trace(R1.T @ R2) - 1) / 2, -1, 1)))
    C1 = -R1.T @ t1; C2 = -R2.T @ t2
    return float(re), float(np.linalg.norm(C1 - C2))


def rte_t(T, Th):
    return float(np.linalg.norm(Th[:3, 3] - T[:3, 3]))


def pnp_seed(K, X, uv, seed):
    cv2.setRNGSeed(seed)
    ok, rvec, tvec, _ = cv2.solvePnPRansac(
        X.astype(np.float64), uv.astype(np.float64), K, None,
        reprojectionError=8.0, iterationsCount=20000, confidence=0.9999,
        flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        return None
    R, _ = cv2.Rodrigues(rvec)
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = tvec.ravel()
    return T


def umeyama(X, Y):
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    C = Yc.T @ Xc / len(X)
    U, D, Vt = np.linalg.svd(C)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    var_x = (Xc ** 2).sum() / len(X)
    s = float(np.trace(np.diag(D) @ S) / max(var_x, 1e-12))
    t = my - s * R @ mx
    return s, R, t


def umeyama_ransac(Xc, Yw, seed, thr=0.15, iters=1500):
    if len(Xc) < 4:
        return None
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(iters):
        idx = rng.choice(len(Xc), 3, replace=False)
        s, R, t = umeyama(Xc[idx], Yw[idx])
        if not np.isfinite(s) or s <= 0:
            continue
        res = np.linalg.norm(s * Xc @ R.T + t - Yw, axis=1)
        inl = res < thr
        if inl.sum() < 4:
            continue
        if best is None or inl.sum() > best[0]:
            s2, R2, t2 = umeyama(Xc[inl], Yw[inl])
            if s2 > 0:
                best = (int(inl.sum()), float(s2), R2, t2)
    if best is None:
        return None
    n, s, R, t = best
    Rc = R.T
    tc = -R.T @ t / s
    T = np.eye(4); T[:3, :3] = Rc; T[:3, 3] = tc
    return T


def dedupe(Ts, rre_tol=2.0, cen_tol=0.1):
    out = []
    for T in Ts:
        keep = True
        for G in out:
            re, ce = pose_err(G, T)
            if re < rre_tol and ce < cen_tol:
                keep = False; break
        if keep:
            out.append(T)
    return out


def depth_score(cloud, K, T, da3, H, W):
    zr = render_depth(cloud, K, T, H, W, splat=2)
    ok = np.isfinite(zr) & np.isfinite(da3) & (da3 > 0)
    if ok.sum() < 500:
        return 9.9, 0.0
    lr = np.log(zr[ok]); ld = np.log(da3[ok])
    a = np.median(lr - ld)
    cov = float(ok.mean())
    if cov < 0.25:
        return float('inf'), cov
    return float(np.mean(np.abs(lr - ld - a))), cov


def run_pair(pi, topns=(20, 50, 100)):
    d = np.load(f'idea-stage/pilots/e5v4/{pi}.npz', allow_pickle=True)
    img = d['image']; cloud = d['cloud']; K = d['K']; T = d['T']
    H, W = img.shape[:2]
    R, t = T[:3, :3], T[:3, 3]
    da3 = np.load(f'idea-stage/pilots/da3_depth/{pi}.npy').astype(np.float64)
    if da3.shape != (H, W):
        da3 = cv2.resize(da3, (W, H), interpolation=cv2.INTER_NEAREST)
    di = fill_depth(np.where(np.isfinite(da3), da3, np.nan))
    src = np.stack(np.nonzero(d['edge_img'])[::-1], 1).astype(float)
    Fi = desc(di, src)

    rows = []
    for name, Tc in views(T):
        dr, tg, tgt, Xw = anchors(cloud, d['cloud_edge'], K, Tc, H, W)
        Ft = desc(fill_depth(dr), tgt)
        sim = Fi @ Ft.T
        order = np.argsort(-sim, 0)
        i = order[0]; j = np.arange(sim.shape[1]); sc = sim[i, j]
        best = np.full(len(src), -1); bs = np.full(len(src), -1.0)
        for t_, s_ in zip(j, sc):
            si = i[t_]
            if s_ > bs[si]:
                bs[si] = s_; best[si] = t_
        srcu = np.nonzero(best >= 0)[0]; tgtu = best[srcu]; su = bs[srcu]
        o = np.argsort(-su)

        # source 3D from DA3 (for the 3D-3D generator)
        zs = di[src[:, 1].astype(int), src[:, 0].astype(int)]
        Xs = np.stack([(src[:, 0] - K[0, 2]) / K[0, 0] * zs,
                       (src[:, 1] - K[1, 2]) / K[1, 1] * zs, zs], 1)

        for n in topns:
            sel = o[:n]
            uv = src[srcu[sel]]; X = Xw[tgtu[sel]]; sims = su[sel]
            # correctness by GT projection
            Y = X @ R.T + t
            uv_gt = np.stack([K[0, 0] * Y[:, 0] / Y[:, 2] + K[0, 2],
                              K[1, 1] * Y[:, 1] / Y[:, 2] + K[1, 2]], 1)
            err = np.linalg.norm(uv_gt - uv, axis=1)
            correct = err <= 8.0
            row = dict(view=name, topn=n, n=len(sel), n_correct=int(correct.sum()),
                       correct_frac=round(float(correct.mean()), 3))
            # R1 oracle: solve on correct matches only
            if correct.sum() >= 6:
                T1 = fit_pose(K, X[correct], uv[correct])
                if T1 is not None:
                    T1 = T1[0]
                    r1, c1 = pose_err(T, T1)
                    row['R1'] = dict(rre=round(r1, 2), rte_t=round(rte_t(T, T1), 3),
                                     pass_=bool(r1 <= 5 and rte_t(T, T1) <= 0.1))
                else:
                    row['R1'] = dict(fail='fit')
            else:
                row['R1'] = dict(fail='few_correct')
            # R2: data-only candidate generation
            cands = []
            for seed in range(5):
                Tp = pnp_seed(K, X, uv, seed)
                if Tp is not None:
                    cands.append(Tp)
            Xs_sel = Xs[srcu[sel]]
            for seed in range(2):
                Tu = umeyama_ransac(Xs_sel, X, seed)
                if Tu is not None:
                    cands.append(Tu)
            cands = dedupe(cands)
            if len(cands) > 8:
                # keep the 8 with most PnP inliers is unavailable here; keep first 8
                cands = cands[:8]
            info = []
            for Th in cands:
                rre, cen = pose_err(T, Th)
                info.append(dict(rre=float(rre), rte_t=rte_t(T, Th),
                                 cen=float(cen), ok=bool(rre <= 5 and rte_t(T, Th) <= 0.1)))
            row['R2'] = dict(n_cand=len(cands),
                             any_ok=bool(any(v['ok'] for v in info)),
                             best_rre=round(min((v['rre'] for v in info), default=99), 2),
                             best_rte=round(min((v['rte_t'] for v in info), default=9), 3))
            # R3: score candidates
            scored = []
            for Th, v in zip(cands, info):
                s_, cov = depth_score(cloud, K, Th, da3, H, W)
                scored.append(dict(s=s_, cov=cov, ok=v['ok'], rre=v['rre'],
                                   rte_t=v['rte_t']))
            scored.sort(key=lambda x: x['s'])
            row['R3'] = dict(n=len(scored),
                             top=scored[0] if scored else None,
                             top_ok=bool(scored[0]['ok']) if scored else False,
                             margin=round(float(scored[1]['s'] - scored[0]['s']), 4) if len(scored) > 1 else None,
                             rank_best_ok=(next((k + 1 for k, v in enumerate(scored) if v['ok']), None)),
                             scores=[round(v['s'], 4) for v in scored],
                             oks=[v['ok'] for v in scored])
            rows.append(row)
        print(f'pair {pi} {name}: ' + ' | '.join(
            f"n{r['topn']} c{r['n_correct']} R1{r['R1'].get('rre', 'X')} "
            f"R2{int(r['R2']['any_ok'])} R3{int(r['R3']['top_ok'])}" for r in rows[-len(topns):]), flush=True)
    json.dump(rows, open(f'experiments/freereg_sparse_match/e12_pair{pi}.json', 'w'), indent=2)
    return rows


if __name__ == '__main__':
    args = sys.argv[1:]
    for pi in (int(x) for x in args) if args else range(7):
        run_pair(pi)
