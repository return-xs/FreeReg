"""Offline trajectory attribution for global fixed-field proposal.

Uses GT exclusively offline to classify each pair's search trajectory:
  unvisited (no evaluated pose RR=1), visited_but_not_retained,
  retained_but_not_selected, selected_RR1.
No thresholds are used for selection; near/basin 10deg/0.2m is diagnostic only.
RMSE over target cloud for every evaluated pose is computed exactly via the
cloud second-moment matrix.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rot
ROOT = Path('/home/data/return/paper_exam/FreeReg'); sys.path.insert(0, str(ROOT))
from experiments.freereg_swapview.swapview_common import load_manifest, paths, get_K, T_gt_s2t
from experiments.freereg_coarsepose.eval_agreement_v2 import rre_rte, rmse_points


def _S4(Q):
    P = np.concatenate([Q, np.ones((len(Q), 1))], axis=1)
    return (P.T @ P) / len(P)


def _rmse_moment(S, T_gt, T_est):
    D = np.concatenate([T_gt[:3, :3] - T_est[:3, :3],
                        (T_gt[:3, 3] - T_est[:3, 3])[:, None]], axis=1)
    ms = np.einsum('ij,jk,ik->i', np.stack([D[:, 0], D[:, 1], D[:, 2]], 0), S,
                   np.stack([D[:, 0], D[:, 1], D[:, 2]], 0)) if False else None
    # simple loop over 3 rows of D for batch
    ms = np.zeros(len(T_est), np.float64)
    for a in range(4):
        for b in range(4):
            ms += S[a, b] * np.sum(D[:, :, a] * D[:, :, b], axis=1)
    return np.sqrt(np.maximum(ms, 0.0))


def _batch_metrics(X, Tgt_c2i, Tgt_s2t, S):
    """X: (M,6) T_s2t parameterization -> rr/re/rte/rmse exact v2-like."""
    X = np.asarray(X, np.float64)
    R = Rot.from_rotvec(X[:, :3]).as_matrix()
    t = X[:, 3:6]
    M = len(X)
    T = np.tile(np.eye(4), (M, 1, 1)); T[:, :3, :3] = R; T[:, :3, 3] = t
    # T_est = inv(T_s2t): R_est=R^T, t_est=-R^T t
    Rest = np.transpose(R, (0, 2, 1))
    test = -np.einsum('mij,mj->mi', Rest, t)
    T_est = np.tile(np.eye(4), (M, 1, 1)); T_est[:, :3, :3] = Rest; T_est[:, :3, 3] = test
    Rg = Tgt_c2i[:3, :3]; tg = Tgt_c2i[:3, 3]
    x = 0.5 * (np.einsum('mij,ij->m', Rest, Rg) - 1.0)
    rre = np.degrees(np.arccos(np.clip(x, -1.0, 1.0)))
    rte = np.linalg.norm(test - tg, axis=1)
    D = np.concatenate([(Rg[None] - Rest), (tg[None] - test)[..., None]], axis=2)  # (M,3,4)
    ms = np.zeros(M)
    for a in range(4):
        for b in range(4):
            ms += S[a, b] * np.sum(D[:, :, a] * D[:, :, b], axis=1)
    rmse = np.sqrt(np.maximum(ms, 0.0))
    return dict(RRE=rre, RTE=rte, rmse=rmse, RR=(rmse < 0.1).astype(int))


def _cand_metrics(Ts, Tgt_c2i, S):
    Ts = np.asarray(Ts, float)
    if len(Ts) == 0:
        return dict(RRE=np.zeros(0), RTE=np.zeros(0), rmse=np.zeros(0), RR=np.zeros(0, int))
    R = Ts[:, :3, :3]; t = Ts[:, :3, 3]
    Rest = np.transpose(R, (0, 2, 1)); test = -np.einsum('mij,mj->mi', Rest, t)
    Rg = Tgt_c2i[:3, :3]; tg = Tgt_c2i[:3, 3]
    x = 0.5 * (np.einsum('mij,ij->m', Rest, Rg) - 1.0)
    rre = np.degrees(np.arccos(np.clip(x, -1.0, 1.0)))
    rte = np.linalg.norm(test - tg, axis=1)
    Dv = np.concatenate([(Rg[None] - Rest), (tg[None] - test)[..., None]], axis=2)
    ms = np.zeros(len(Ts))
    for a in range(4):
        for b in range(4):
            ms += S[a, b] * np.sum(Dv[:, :, a] * Dv[:, :, b], axis=1)
    return dict(RRE=rre, RTE=rte, rmse=np.sqrt(np.maximum(ms, 0.0)),
                RR=(np.sqrt(np.maximum(ms, 0.0)) < 0.1).astype(int))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='7scenes')
    ap.add_argument('--pairs-file', required=True)
    ap.add_argument('--global-candidates', required=True)
    ap.add_argument('--eval', required=True)
    ap.add_argument('--trajectory-dir', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    man = load_manifest(a.dataset)
    ids = [r['pair_id'] for r in json.load(open(ROOT / a.pairs_file))['pairs']]
    g = {r['pair_id']: r for r in json.load(open(ROOT / a.global_candidates))['rows']}
    ev = {r['pair_id']: r for r in json.load(open(ROOT / a.eval))['rows']}
    rows = []
    for pid in ids:
        row = man[pid]; pp = paths(a.dataset, row); Q = np.load(pp['target_cloud']).astype(np.float64)
        S = _S4(Q); Tgt_s2t = T_gt_s2t(row); Tgt_c2i = np.linalg.inv(Tgt_s2t)
        # verify moment formula
        # load trajectory npz
        zp = ROOT / a.trajectory_dir / f"{pid}.npz"
        z = np.load(zp)
        xs = []; ss = []
        for k in z.files:
            if k.startswith('x_seed'):
                xs.append(z[k].reshape(-1, 6)); ss.append(z[k.replace('x_seed', 's_seed')].reshape(-1))
        if not xs:
            if 'init_x' in z.files:
                raise ValueError('structural trajectory schema in %s: use analyze_structural_trajectory.py' % zp)
            raise ValueError('unknown trajectory schema in %s: no x_seed arrays' % zp)
        X = np.concatenate(xs, 0)
        Ssc = np.concatenate(ss, 0) if ss else np.zeros(0)
        tm = _batch_metrics(X, Tgt_c2i, Tgt_s2t, S) if len(X) else dict(RR=np.zeros(0, int), RRE=np.zeros(0), RTE=np.zeros(0), rmse=np.zeros(0))
        # retained candidates
        ret_Ts = np.array([c['T'] for c in g[pid]['candidates']], float)
        rm = _cand_metrics(ret_Ts, Tgt_c2i, S)
        # selected RR for selectors from eval file
        e = ev.get(pid, {})
        sel = e.get('selections', {})
        def sel_rr(pool, selector):
            s = sel.get(pool, {}).get(selector)
            return int(s['metrics']['RR']) if s else None
        row_out = dict(
            pair_id=pid, scene=row['scene'], n_eval=int(len(X)),
            visited_RR1=int(tm['RR'].sum()) if len(X) else 0,
            visited_min_RRE=float(tm['RRE'].min()) if len(X) else None,
            visited_min_RTE=float(tm['RTE'].min()) if len(X) else None,
            visited_min_RMSE=float(tm['rmse'].min()) if len(X) else None,
            visited_has_RR1=bool(len(X) and tm['RR'].sum() > 0),
            visited_has_near_diag=bool(len(X) and np.any((tm['RRE'] < 10.0) & (tm['RTE'] < 0.2))),
            retained_has_RR1=bool(rm['RR'].sum() > 0),
            retained_best_RMSE=float(rm['rmse'].min()) if len(rm) else None,
            selected_global_d5=sel_rr('global', 'd5'),
            selected_global_f1=sel_rr('global', 'f1_fixed'),
            selected_global_fixedfield=sel_rr('global', 'fixed_field'),
            selected_plus_d5=sel_rr('d4_plus_global', 'd5'),
            selected_plus_f1=sel_rr('d4_plus_global', 'f1_fixed'),
            selected_d4_d5=sel_rr('d4', 'd5'),
            selected_d4_f1=sel_rr('d4', 'f1_fixed'),
        )
        selected_any = bool((row_out['selected_global_f1'] == 1) or (row_out['selected_plus_f1'] == 1))
        row_out['category'] = ('unvisited' if not row_out['visited_has_RR1'] else
                               'selected' if selected_any else
                               'visited_but_not_retained' if not row_out['retained_has_RR1'] else
                               'retained_but_not_selected')
        rows.append(row_out)
    summary = dict(n=len(rows),
                   visited_RR1_pairs=int(sum(r['visited_has_RR1'] for r in rows)),
                   retained_RR1_pairs=int(sum(r['retained_has_RR1'] for r in rows)),
                   categories={k: int(sum(r['category'] == k for r in rows))
                               for k in ['unvisited', 'visited_but_not_retained', 'retained_but_not_selected', 'selected']})
    json.dump(dict(meta=dict(dataset=a.dataset, pairs_file=a.pairs_file,
                             trajectory_dir=a.trajectory_dir,
                             note='GT offline only; near diag 10deg/0.2m not selection; exact RMSE via cloud second moment'),
                   summary=summary, rows=rows), open(ROOT / a.out, 'w'), indent=1)
    print(json.dumps(summary, indent=1)); print('saved', ROOT / a.out)


if __name__ == '__main__':
    main()
