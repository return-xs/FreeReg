"""Baseline arms on a cached candidate set: FreeReg-only and matcher-only.

Uses the same hierarchical 20->10->5 solver as the fusion arms, so the only
difference is which edges enter the solve.
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from freereg_da3.pose_fix import enable as enable_pose_fix, valid_pose
from freereg_fuse2match.fuse import pose_matrix, weighted_ransac
from freereg_pnp_hier.solve import refine_stages
from utils.r_eval import compute_T_err


def select_ma(u0, u1, Xma, conf, cap, conf_th):
    m = conf >= conf_th
    u0, u1, Xma, conf = u0[m], u1[m], Xma[m], conf[m]
    if len(conf) > cap:
        keep = np.argsort(-conf)[:cap]
        u0, u1, Xma = u0[keep], u1[keep], Xma[keep]
    return u0, u1, Xma


def score(T, gt, rr):
    if T is None or not valid_pose(T):
        return dict(rr=False, rre=float('nan'), rte=float('nan'))
    rre, rte = compute_T_err(gt, T)
    return dict(rr=bool(rre < rr[0] and rte < rr[1]), rre=float(rre), rte=float(rte))


def same_solver(uv, X, K, gt, rr, iters, seed):
    """Uniform-weight run of the fusion's own weighted RANSAC + refinement."""
    uv = np.asarray(uv, np.float64)
    X = np.asarray(X, np.float64)
    if len(uv) < 6:
        return dict(rr=False, rre=float('nan'), rte=float('nan'))
    w = np.ones(len(uv), np.float64)
    raw, info = weighted_ransac(uv, X, K, w, thresh=20.0, iters=iters, seed=seed)
    if raw is None:
        return dict(rr=False, rre=float('nan'), rte=float('nan'))
    rv, tv, _ = refine_stages(uv, X, K, raw[0], raw[1], stages=(10.0, 5.0))
    return score(pose_matrix(rv, tv), gt, rr)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cache', type=Path, required=True)
    ap.add_argument('--conf', type=float, default=0.05)
    ap.add_argument('--cap', type=int, default=500)
    ap.add_argument('--iters', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--params', type=Path, default=None,
                    help='tuned params JSON; use its conf/cap')
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    enable_pose_fix()
    if args.params is not None:
        best = json.loads(args.params.read_text())[0]['params']
        args.conf = best['conf']
        args.cap = best['cap']
    with args.cache.open('rb') as f:
        data = pickle.load(f)
    rows = []
    for ds, pairs in data.items():
        for r in pairs:
            fr = same_solver(r['su'], r['tx'], r['K'], r['gt'], r['rr'],
                             args.iters, args.seed)
            u0, u1, Xma = select_ma(r['u0'], r['u1'], r['Xma'], r['conf'],
                                    args.cap, args.conf)
            ma = same_solver(u0, Xma, r['K'], r['gt'], r['rr'],
                             args.iters, args.seed)
            rows.append(dict(dataset=ds, pair=list(r['pair']), fr=fr, ma=ma,
                             n_fr=len(r['su']), n_ma=len(u0)))
    out = {}
    for arm in ('fr', 'ma'):
        sub = [x[arm] for x in rows]
        ok = [x for x in sub if x['rr']]
        out[arm] = dict(rr=int(sum(x['rr'] for x in sub)), n=len(sub),
                        rre=float(np.mean([x['rre'] for x in ok])) if ok else 0.0,
                        rte=float(np.mean([x['rte'] for x in ok])) if ok else 0.0,
                        rre_success_only=True)
    out['rows'] = rows
    args.out.write_text(json.dumps(out, indent=1) + '\n')
    for arm in ('fr', 'ma'):
        print(arm, out[arm])


if __name__ == '__main__':
    main()
