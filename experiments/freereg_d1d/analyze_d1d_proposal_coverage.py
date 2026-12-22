"""Offline GT-only coverage audit for D1-D fixed-budget proposal bank (7S).

This script never participates in inference/selection and is not imported by
the selector. It compares oracle candidate-pool coverage of:
- old_bank_14: anchor + SP dense_grid+raw (existing frozen bank),
- new_bank_14: D1-D fixed-budget interleaved unique bank (anchor + <=13 slots),
- union27_pool: anchor + D4 13 + SP all (proposal-union reference).
Coverage metrics use unified AGENTS v2 per-candidate definitions (RR<0.1m,
RRE<5 deg, RTE<0.1m) and FreeReg raw RR from the approved compare JSON.
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_swapview.swapview_common import load_manifest, paths, T_gt_s2t
from experiments.freereg_swapview.analyze_global_trajectory import _S4, _cand_metrics
from experiments.freereg_d1d.d1d_multievidence_selector import (
    build_fixed_budget_bank, D1D_DEDUP_ATOL,
)


def _count_unique_poses(Ts, atol=D1D_DEDUP_ATOL):
    """Count unique poses with the frozen bank numeric duplicate predicate."""
    kept = []
    for T in np.asarray(Ts, float):
        if not any(np.allclose(T, K, rtol=0.0, atol=float(atol)) for K in kept):
            kept.append(T)
    return int(len(kept))


def _pool_cov(m):
    return dict(
        oracle_RR1=int(m['RR'].max()) if len(m['RR']) else 0,
        oracle_RRE_lt5=int((m['RRE'] < 5).any()) if len(m['RRE']) else 0,
        oracle_RTE_lt01=int((m['RTE'] < 0.1).any()) if len(m['RTE']) else 0,
        oracle_both5=int(((m['RRE'] < 5) & (m['RTE'] < 0.1)).any()) if len(m['RRE']) else 0,
    )


def _scene_macro(rows, pool, key):
    scenes = sorted(set(r['scene'] for r in rows))
    return float(np.mean([np.mean([r[pool][key] for r in rows if r['scene'] == s])
                          for s in scenes]))


def main():
    t0 = time.time()
    man = load_manifest('7scenes')
    ids = list(man)
    anc = {r['pair_id']: r for r in json.load(open(ROOT / 'output/freereg_coarsepose/7scenes/TF_GLOBAL_CONF_ADAP_V2.json'))['records']}
    d4 = {r['pair_id']: r for r in json.load(open(ROOT / 'output/freereg_swapview/tf_candidates_7s_full.json'))['rows']}
    spr = {r['pair_id']: r for r in json.load(open(ROOT / 'output/freereg_swapview/structural_full_7s_rep_dense_grid_raw.json'))['rows']}
    cmp = json.load(open(ROOT / 'output/freereg_coarsepose/7scenes/compare_7scenes_test_overlap50_agreement_v2_conf_adap_v2.json'))
    raw = {r['pair_id']: r['raw'] for r in cmp['pairs']}
    rows = []
    audit = dict(n_underfill_new=0, n_dup_skipped_total=0,
                 n_pairs_with_dup=0, n_generated_total=0,
                 n_retained_total=0, n_unretained_total=0,
                 score_used_in_bank_fusion=False)
    for k, pid in enumerate(ids):
        row = man[pid]
        Q = np.load(paths('7scenes', row)['target_cloud']).astype(np.float64)
        T_c2i = np.linalg.inv(T_gt_s2t(row))
        S = _S4(Q)
        a = np.asarray(anc[pid]['T'], float)
        d4_Ts = [np.asarray(c['T'], float) for c in d4[pid]['candidates']]
        sp_Ts = [np.asarray(c['T'], float) for c in spr[pid]['candidates']]
        bank = build_fixed_budget_bank(a, d4_Ts, sp_Ts)
        pools = {
            'old_bank_14': [a] + sp_Ts,
            'new_bank_14': bank['Ts'],
            'union27_pool': [a] + d4_Ts + sp_Ts,
        }
        out = dict(pair_id=pid, scene=row['scene'], raw_RR=int(raw[pid].get('RR', 0)))
        for name, Ts in pools.items():
            Ts = np.asarray(Ts, float)
            m = _cand_metrics(Ts, T_c2i, S)
            cov = _pool_cov(m)
            cov['raw_RR_covered'] = int(int(raw[pid].get('RR', 0)) == 1 and cov['oracle_RR1'] == 1)
            cov['pool_n'] = int(len(Ts))
            cov['pool_n_unique'] = _count_unique_poses(Ts)
            out[name] = cov
        audit['n_underfill_new'] += int(bank['underfill'])
        audit['n_dup_skipped_total'] += len(bank['duplicate_skipped'])
        audit['n_pairs_with_dup'] += int(len(bank['duplicate_skipped']) > 0)
        audit['n_generated_total'] += int(bank['n_generated_proposals'])
        audit['n_retained_total'] += int(bank['n_retained_proposals'])
        audit['n_unretained_total'] += len(bank['unretained']) + len(bank['duplicate_skipped'])
        out['new_bank_audit'] = dict(
            roles=bank['roles'], sources=bank['sources'],
            n_generated=bank['n_generated_proposals'],
            n_retained=bank['n_retained_proposals'],
            duplicate_skipped=[e['role'] for e in bank['duplicate_skipped']],
            underfill=bank['underfill'])
        rows.append(out)
        if (k + 1) % 500 == 0:
            print('coverage', k + 1, '/', len(ids), flush=True)

    summary = {}
    for pool in ('old_bank_14', 'new_bank_14', 'union27_pool'):
        d = {}
        for key in ('oracle_RR1', 'oracle_RRE_lt5', 'oracle_RTE_lt01',
                    'oracle_both5', 'raw_RR_covered'):
            d[key + '_scene_macro'] = _scene_macro(rows, pool, key)
            d[key + '_pooled'] = float(np.mean([r[pool][key] for r in rows]))
            d[key + '_count'] = int(sum(r[pool][key] for r in rows))
        d['pool_n_mean'] = float(np.mean([r[pool]['pool_n'] for r in rows]))
        d['pool_n_unique_mean'] = float(np.mean([r[pool]['pool_n_unique'] for r in rows]))
        d['raw_RR1_total'] = int(sum(r['raw_RR'] for r in rows))
        d['raw_RR1_uncovered'] = int(sum(1 for r in rows if r['raw_RR'] == 1 and r[pool]['raw_RR_covered'] == 0))
        summary[pool] = d
    delta = {}
    for key in ('oracle_RR1', 'oracle_RRE_lt5', 'oracle_RTE_lt01',
                'oracle_both5', 'raw_RR_covered'):
        delta[key + '_scene_macro'] = float(
            summary['new_bank_14'][key + '_scene_macro'] -
            summary['old_bank_14'][key + '_scene_macro'])
        delta[key + '_pooled'] = float(
            summary['new_bank_14'][key + '_pooled'] -
            summary['old_bank_14'][key + '_pooled'])
        delta[key + '_count'] = int(
            summary['new_bank_14'][key + '_count'] -
            summary['old_bank_14'][key + '_count'])
    delta['raw_RR1_uncovered_change'] = int(
        summary['new_bank_14']['raw_RR1_uncovered'] -
        summary['old_bank_14']['raw_RR1_uncovered'])
    gains_losses = {}
    for key in ('oracle_RR1', 'oracle_RRE_lt5', 'oracle_RTE_lt01',
                'oracle_both5', 'raw_RR_covered'):
        g = int(sum(1 for r in rows
                    if r['old_bank_14'][key] == 0 and r['new_bank_14'][key] == 1))
        l = int(sum(1 for r in rows
                    if r['old_bank_14'][key] == 1 and r['new_bank_14'][key] == 0))
        gains_losses[key] = dict(gain_0_to_1=g, loss_1_to_0=l, net=g - l)
    out = dict(
        meta=dict(n=len(rows), wall_sec=time.time() - t0,
                  raw_RR_scene_macro=float(np.mean([np.mean([r['raw_RR'] for r in rows if r['scene'] == s])
                                                     for s in sorted(set(r['scene'] for r in rows))])),
                  raw_RR_pooled=float(np.mean([r['raw_RR'] for r in rows])),
                  banks=summary, new_minus_old=delta, gains_losses=gains_losses,
                  bank_fusion_audit=audit,
                  note=('offline GT-only coverage audit; no GT or score in bank fusion; '
                        'D1-D fixed budget = <=13 retained proposals + anchor; all 23-26 '
                        'generated proposals counted in search budget')),
        rows=rows)
    outp = ROOT / 'output/freereg_swapview/d1d_proposal_coverage_7s.json'
    outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(outp, 'w'), indent=1)
    print(json.dumps(out['meta'], indent=1))
    print('SAVED', outp)


if __name__ == '__main__':
    main()
