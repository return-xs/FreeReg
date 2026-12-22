"""P5 candidate pose solver + verification energies on fixed 90 pairs.

For each pair:
- load B/C fixed-budget raw-readout correspondences with deterministic fit/verif folds
  (fold split already saved before any pose proposal; verification sealed here too for eval)
- solve threshold-free multi-hypothesis robust poses from fit_B, fit_C, fit_fused (equal branch mass)
- load saved A (TF_GLOBAL_CONF_ADAP_V2) pose as baseline candidate
- evaluate all candidate poses with v2 metrics (GT offline) and continuous common
  verification energy on the fixed sealed verification correspondences (same set for all candidates)
Saves results per pair JSON; no thresholds/training/GT inference.
"""
from __future__ import annotations
import argparse, json, os, sys, time, multiprocessing as mp, traceback
from pathlib import Path
import numpy as np, cv2, torch
ROOT = Path('/home/data/return/paper_exam/FreeReg'); sys.path.insert(0, str(ROOT))
from experiments.freereg_dualpose.p5_common import (get_pairs90, get_K, paths, eval_pose_est, eval_pose_ours,
    robust_pose_solver_multi, pose_energy, ir_fmr_from_corr, PRED, OUT)
try:
    from experiments.freereg_dualpose.p5_common import valid_T
except Exception:
    pass

def load_preds():
    out = {}
    for ds in ('7scenes', 'scannet'):
        d = json.load(open(PRED[ds]))
        for r in d['records']:
            out[(ds, r['pair_id'])] = r
    return out

def combine_fit(arrays, fold, pcd, equal_mass=True):
    parts = []
    for br in ('B', 'C'):
        f = arrays[f'fold_{br}']; m = (f == fold)
        if m.any():
            u = arrays[f'u0_{br}'][m].astype(np.float64)
            X = pcd[arrays[f'tid_{br}'][m]].astype(np.float64)
            parts.append((u, X))
    if not parts:
        return np.zeros((0, 2)), np.zeros((0, 3)), np.zeros(0)
    if len(parts) == 1:
        u, X = parts[0]
        return u, X, np.ones(len(u), np.float64)
    if equal_mass:
        us = []; Xs = []; ws = []
        for u, X in parts:
            us.append(u); Xs.append(X); ws.append(np.full(len(u), 0.5 / len(u)))
        return np.concatenate(us, 0), np.concatenate(Xs, 0), np.concatenate(ws, 0)
    u = np.concatenate([p[0] for p in parts], 0); X = np.concatenate([p[1] for p in parts], 0)
    return u, X, np.ones(len(u), np.float64)

def one(args):
    idx, pair, predrec, outdir = args
    torch.set_num_threads(1)
    ds = pair['dataset']; pid = pair['pair_id']
    t_start = time.time()
    try:
        pp = paths(ds, pair); K = get_K(ds, pair)
        pcd = np.load(pp['target_cloud']).astype(np.float64)
        z = np.load(Path(outdir) / f'{ds}__{pid}.npz')
        arrays = {k: z[k] for k in z.files}
        uB, XB, wB = combine_fit(arrays, 0, pcd)  # pooled fit only for single branch needs per branch masks below
        # per-branch fit
        fits = {}
        for br in ('B', 'C'):
            m = arrays[f'fold_{br}'] == 0
            fits[br] = (arrays[f'u0_{br}'][m].astype(np.float64), pcd[arrays[f'tid_{br}'][m]].astype(np.float64),
                        np.ones(int(m.sum()), np.float64))
        # fused fit equal branch mass
        uF, XF, wF = combine_fit(arrays, 0, pcd, equal_mass=True)
        # sealed verification fixed combined
        uV, XV, wV = combine_fit(arrays, 1, pcd, equal_mass=True)
        cands = []
        # A
        T_A = np.asarray(predrec['T'], np.float64) if predrec.get('T') is not None else None
        metA = eval_pose_ours(T_A, pair, pcd)
        T_A_est = np.linalg.inv(T_A) if (T_A is not None and valid_T(T_A)) else None
        cands.append(dict(branch='A', rank=0, T_est=(T_A_est.tolist() if T_A_est is not None else None),
                          solver_loss=None, verify_energy=(pose_energy(T_A_est, uV, XV, wV, K) if T_A_est is not None and len(uV) else None),
                          metrics=metA))
        solver_meta = {}
        for br, (u, X, w) in [('B', fits['B']), ('C', fits['C']), ('F', (uF, XF, wF))]:
            t0 = time.perf_counter()
            top = robust_pose_solver_multi(u, X, w, K, top_out=3, seed=0)
            dt = time.perf_counter() - t0
            solver_meta[br] = dict(n_fit=int(len(u)), n_ret=len(top), sec=dt)
            for rank, (s_loss, T_est) in enumerate(top):
                met = eval_pose_est(T_est, pair, pcd)
                ve = pose_energy(T_est, uV, XV, wV, K) if len(uV) else None
                cands.append(dict(branch=br, rank=rank, T_est=T_est.tolist(), solver_loss=float(s_loss),
                                  verify_energy=ve, metrics=met))
        # output correspondence diagnostics on all valid output correspondences (fit+verif)
        corr_diag = {}
        for br in ('B', 'C'):
            m = arrays[f'fold_{br}'] >= 0
            if m.any():
                corr_diag[br] = ir_fmr_from_corr(arrays[f'u0_{br}'][m].astype(np.float64),
                                                 pcd[arrays[f'tid_{br}'][m]].astype(np.float64), pair, K, pcd)
            else:
                corr_diag[br] = ir_fmr_from_corr(np.zeros((0, 2)), np.zeros((0, 3)), pair, K, pcd)
        return dict(dataset=ds, pair_id=pid, scene=pair['scene'], block=pair['block'], error=None,
                    n_fit_B=int(len(fits['B'][0])), n_fit_C=int(len(fits['C'][0])), n_fit_F=int(len(uF)),
                    n_ver=int(len(uV)), n_ver_B=int((arrays['fold_B'] == 1).sum()),
                    n_ver_C=int((arrays['fold_C'] == 1).sum()),
                    solver_meta=solver_meta, candidates=cands, corr_diag=corr_diag,
                    sec=float(time.time() - t_start))
    except Exception:
        return dict(dataset=ds, pair_id=pid, scene=pair.get('scene'), block=pair.get('block'), error=traceback.format_exc(), candidates=[])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--jobs', type=int, default=12)
    ap.add_argument('--corrdir', default=str(OUT / 'p5_corr'))
    ap.add_argument('--out', default=str(OUT / 'p5_candidates.json'))
    a = ap.parse_args()
    pairs = get_pairs90()
    if a.limit: pairs = pairs[:a.limit]
    preds = load_preds()
    jobs = [(i, p, preds[(p['dataset'], p['pair_id'])], a.corrdir) for i, p in enumerate(pairs)]
    res = []
    t0 = time.time()
    with mp.get_context('spawn').Pool(a.jobs) as pool:
        for r in pool.imap_unordered(one, jobs, chunksize=1):
            res.append(r)
            if r.get('error'):
                print('ERR', r['dataset'], r['pair_id'][:10], r['error'][:500], flush=True)
            else:
                rr = {c['branch'] + str(c['rank']): c['metrics']['RR'] for c in r['candidates']}
                print(len(res), '/', len(jobs), r['dataset'], r['pair_id'][:10], r['scene'],
                      'ver', r['n_ver'], 'RR', rr, f"t={r.get('sec',0):.1f}", flush=True)
    res = sorted(res, key=lambda r: (r['dataset'], r['pair_id']))
    json.dump(dict(n=len(res), wall_s=time.time() - t0, rows=res), open(a.out, 'w'), indent=1)
    print('saved', a.out, 'wall', round(time.time() - t0, 1), 'errs', sum(x.get('error') is not None for x in res))

if __name__ == '__main__':
    main()
