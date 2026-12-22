"""Offline attribution for structural-prior proposal trajectories."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
ROOT = Path('/home/data/return/paper_exam/FreeReg'); sys.path.insert(0, str(ROOT))
from experiments.freereg_swapview.swapview_common import load_manifest, paths, get_K, T_gt_s2t
from experiments.freereg_swapview.analyze_global_trajectory import _S4, _batch_metrics, _cand_metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs-file', required=True)
    ap.add_argument('--structural-candidates', required=True)
    ap.add_argument('--eval', required=True)
    ap.add_argument('--trajectory-dir', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    man = load_manifest('7scenes')
    ids = [r['pair_id'] for r in json.load(open(ROOT / a.pairs_file))['pairs']]
    g = {r['pair_id']: r for r in json.load(open(ROOT / a.structural_candidates))['rows']}
    ev = {r['pair_id']: r for r in json.load(open(ROOT / a.eval))['rows']}
    rows = []
    for pid in ids:
        row = man[pid]; pp = paths('7scenes', row); Q = np.load(pp['target_cloud']).astype(float)
        S = _S4(Q); Tgt = T_gt_s2t(row); Tgt_c2i = np.linalg.inv(Tgt)
        z = np.load(ROOT / a.trajectory_dir / f'{pid}.npz')
        req = ['init_x', 'init_proxy', 'init_corr', 'init_rot', 'init_peak',
               'refine_start_indices', 'n_eval_total']
        miss = [k for k in req if k not in z.files]
        if miss:
            raise ValueError('unknown/old trajectory schema for %s: missing %s' % (pid, miss))
        init_x = z['init_x'].astype(float)
        init_rot = z['init_rot']; init_peak = z['init_peak']
        ref_idx = z['refine_start_indices'].astype(int)
        n_eval_npz = int(z['n_eval_total'][0])
        im = _batch_metrics(init_x, Tgt_c2i, Tgt, S) if len(init_x) else dict(RR=np.zeros(0, int), RRE=np.zeros(0), RTE=np.zeros(0), rmse=np.zeros(0))
        ref_keys = sorted([k for k in z.files if k.startswith('ref') and k.endswith('_x')],
                          key=lambda s: int(s[3:s.index('_x')]))
        if len(ref_keys) != len(ref_idx):
            raise ValueError('ref trajectory count %d != refine_start_indices %d for %s' %
                             (len(ref_keys), len(ref_idx), pid))
        all_ref = []; ref_rr = 0
        for rk in ref_keys:
            x = z[rk].astype(float)
            mm = _batch_metrics(x, Tgt_c2i, Tgt, S)
            ref_rr += int(mm['RR'].sum())
            all_ref.append(x)
        all_ref = np.concatenate(all_ref, 0) if all_ref else np.zeros((0, 6))
        n_eval_traj = int(len(init_x) + len(all_ref))
        n_eval_json = int(g[pid]['n_eval']['total'])
        if not (n_eval_traj == n_eval_npz == n_eval_json):
            raise ValueError('trajectory count mismatch %s: npz=%d file=%d json=%d' %
                             (pid, n_eval_npz, n_eval_traj, n_eval_json))
        rm = _batch_metrics(all_ref, Tgt_c2i, Tgt, S) if len(all_ref) else dict(RR=np.zeros(0, int), RRE=np.zeros(0), RTE=np.zeros(0), rmse=np.zeros(0))
        pool_Ts = np.array([c['T'] for c in g[pid]['candidates']], float)
        pm = _cand_metrics(pool_Ts, Tgt_c2i, S)
        e = ev.get(pid, {}); sel = e.get('selections', {})
        def sel_rr(pool, sel_name):
            s = sel.get(pool, {}).get(sel_name)
            return int(s['metrics']['RR']) if s else None
        def sel_group(pool, sel_name):
            s = sel.get(pool, {}).get(sel_name)
            return s.get('group') if s else None
        plus_d5_g = sel_group('d4_plus_global', 'd5')
        plus_f1_g = sel_group('d4_plus_global', 'f1_fixed')
        rec = dict(pair_id=pid, scene=row['scene'],
                   n_init=int(len(init_x)), n_ref_eval=int(len(all_ref)),
                   n_eval_total=int(n_eval_traj),
                   n_starts=int(len(ref_idx)),
                   init_has_RR1=bool(len(init_x) and im['RR'].sum() > 0),
                   init_best_RMSE=float(im['rmse'].min()) if len(init_x) else None,
                   refine_has_RR1=bool(len(all_ref) and rm['RR'].sum() > 0),
                   refine_best_RMSE=float(rm['rmse'].min()) if len(all_ref) else None,
                   pool_has_RR1=bool(len(pool_Ts) and pm['RR'].sum() > 0),
                   pool_best_RMSE=float(pm['rmse'].min()) if len(pool_Ts) else None,
                   selected_struct_d5=sel_rr('global', 'd5'),
                   selected_struct_f1=sel_rr('global', 'f1_fixed'),
                   selected_struct_fixed=sel_rr('global', 'fixed_field'),
                   selected_plus_d5=sel_rr('d4_plus_global', 'd5'),
                   selected_plus_d5_group=plus_d5_g,
                   selected_plus_f1=sel_rr('d4_plus_global', 'f1_fixed'),
                   selected_plus_f1_group=plus_f1_g,
                   selected_d4_d5=sel_rr('d4', 'd5'),
                   selected_d4_f1=sel_rr('d4', 'f1_fixed'),
                   pool_counts=g[pid].get('pool_counts'),
                   sec_prior=g[pid].get('sec_prior'),
                   timing=g[pid].get('timing'))
        struct_selected_f1 = bool((rec['selected_struct_f1'] == 1) or
                                  (plus_f1_g == 'global' and rec['selected_plus_f1'] == 1))
        struct_selected_d5 = bool((rec['selected_struct_d5'] == 1) or
                                  (plus_d5_g == 'global' and rec['selected_plus_d5'] == 1))
        rec['selected_structural_f1_any'] = struct_selected_f1
        rec['selected_structural_d5_any'] = struct_selected_d5
        rec['plus_f1_selected_d4'] = bool(plus_f1_g == 'd4')
        rec['plus_f1_selected_struct'] = bool(plus_f1_g == 'global')
        rec['plus_d5_selected_d4'] = bool(plus_d5_g == 'd4')
        rec['plus_d5_selected_struct'] = bool(plus_d5_g == 'global')
        rec['category'] = ('unvisited' if not (rec['init_has_RR1'] or rec['refine_has_RR1']) else
                           'visited_but_not_pooled' if not rec['pool_has_RR1'] else
                           'pooled_but_not_selected' if not struct_selected_f1 else
                           'structural_selected')
        rows.append(rec)
    def cnt(key, val=1):
        return int(sum(r.get(key) == val for r in rows))
    summary = dict(n=len(rows),
                   init_RR1_pairs=int(sum(r['init_has_RR1'] for r in rows)),
                   refine_RR1_pairs=int(sum(r['refine_has_RR1'] for r in rows)),
                   pool_RR1_pairs=int(sum(r['pool_has_RR1'] for r in rows)),
                   structural_only_d5_RR1_pairs=cnt('selected_struct_d5', 1),
                   structural_only_f1_RR1_pairs=cnt('selected_struct_f1', 1),
                   structural_only_fixed_RR1_pairs=cnt('selected_struct_fixed', 1),
                   structural_selected_f1_any_pairs=int(sum(r['selected_structural_f1_any'] for r in rows)),
                   structural_selected_d5_any_pairs=int(sum(r['selected_structural_d5_any'] for r in rows)),
                   plus_f1_selected_struct_RR1_pairs=int(sum(r['plus_f1_selected_struct'] and r['selected_plus_f1'] == 1 for r in rows)),
                   plus_f1_selected_d4_RR1_pairs=int(sum(r['plus_f1_selected_d4'] and r['selected_plus_f1'] == 1 for r in rows)),
                   plus_f1_selected_struct_pairs=int(sum(r['plus_f1_selected_struct'] for r in rows)),
                   plus_f1_selected_d4_pairs=int(sum(r['plus_f1_selected_d4'] for r in rows)),
                   plus_d5_selected_struct_RR1_pairs=int(sum(r['plus_d5_selected_struct'] and r['selected_plus_d5'] == 1 for r in rows)),
                   plus_d5_selected_d4_RR1_pairs=int(sum(r['plus_d5_selected_d4'] and r['selected_plus_d5'] == 1 for r in rows)),
                   categories={k: int(sum(r['category'] == k for r in rows)) for k in
                               ['unvisited', 'visited_but_not_pooled', 'pooled_but_not_selected', 'structural_selected']})
    json.dump(dict(meta=dict(ids=ids, note='offline GT attribution only; exact RMSE via cloud moment'),
                   summary=summary, rows=rows), open(ROOT / a.out, 'w'), indent=1)
    print(json.dumps(summary, indent=1)); print('saved', ROOT / a.out)


if __name__ == '__main__':
    main()
