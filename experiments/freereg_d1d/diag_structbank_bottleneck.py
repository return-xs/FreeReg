"""Offline architecture bottleneck diagnosis for StructBank-MEV (7S / ScanNet).

Frozen formal outputs + frozen proposal files + offline GT only for candidate
metric attribution. Does NOT run selection with GT, modify the frozen method or
default config, or tune any weight. Aborts if any frozen reproduction/integrity
check fails.
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np
from scipy.stats import rankdata

ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))

from experiments.freereg_swapview.swapview_common import paths, T_gt_s2t
from experiments.freereg_swapview.analyze_global_trajectory import _S4, _cand_metrics
from experiments.freereg_d1d.d1d_multievidence_selector import (
    D1D_WEIGHTS, D1D_CHANNEL_ORDER, D1D_ZSCORE_STD_EPS,
)

DATA = {
    '7scenes': dict(
        full='output/freereg_swapview/full_eval_d1d_7s.json',
        compare='output/freereg_coarsepose/7scenes/compare_7scenes_test_overlap50_agreement_v2_conf_adap_v2.json',
        manifest='output/freereg_coarsepose/manifests/7scenes_test_matchable_overlap50.json',
        metrics_src='7s_features',
    ),
    'scannet': dict(
        full='output/freereg_swapview/full_eval_d1d_scannet.json',
        compare='output/freereg_coarsepose/scannet_2d3d/compare_scannet_test_overlap50_agreement_v2_conf_adap_v2.json',
        manifest='output/freereg_coarsepose/manifests/scannet_test_matchable_overlap50.json',
        metrics_src='compute',
    ),
}


def zscore(x):
    x = np.asarray(x, float)
    sd = float(np.std(x, ddof=0))
    if sd <= D1D_ZSCORE_STD_EPS:
        return np.zeros_like(x)
    return (x - float(np.mean(x))) / sd


def load_manifest_map(path):
    return {r['pair_id']: r for r in json.load(open(ROOT / path))['pairs']}


def candidate_metrics_for_dataset(ds, cfg):
    """pid -> list of {RR,RRE,RTE} in channels_all order anchor+D4+SP."""
    if cfg['metrics_src'] == '7s_features':
        feats = json.load(open(ROOT / 'output/freereg_swapview/d1d_features_27bank_7s.json'))
        return {r['pair_id']: r['metrics'] for r in feats}
    if ds != 'scannet':
        raise ValueError(ds)
    man = load_manifest_map(cfg['manifest'])
    anc = {r['pair_id']: r for r in json.load(open(ROOT / 'output/freereg_coarsepose/scannet_2d3d/TF_GLOBAL_CONF_ADAP_V2.json'))['records']}
    d4 = {r['pair_id']: r for r in json.load(open(ROOT / 'output/freereg_swapview/tf_candidates_scannet551.json'))['rows']}
    sp = {r['pair_id']: r for r in json.load(open(ROOT / 'output/freereg_swapview/structural_full_scannet551_rep_dense_grid_raw.json'))['rows']}
    out = {}
    t0 = time.time()
    for k, pid in enumerate(man):
        row = man[pid]
        Q = np.load(paths(ds, row)['target_cloud']).astype(np.float64)
        T_c2i = np.linalg.inv(T_gt_s2t(row))
        S = _S4(Q)
        Ts = ([np.asarray(anc[pid]['T'], float)] +
              [np.asarray(c['T'], float) for c in d4[pid]['candidates']] +
              [np.asarray(c['T'], float) for c in sp[pid]['candidates']])
        m = _cand_metrics(np.asarray(Ts, float), T_c2i, S)
        out[pid] = [dict(RR=int(m['RR'][i]), RRE=float(m['RRE'][i]), RTE=float(m['RTE'][i]))
                    for i in range(len(Ts))]
        if (k + 1) % 200 == 0:
            print(f'{ds} candidate metrics {k+1}/{len(man)} elapsed={time.time()-t0:.1f}s', flush=True)
    return out


def auc_score(scores, labels):
    s = np.asarray(scores, float); y = np.asarray(labels, int)
    pos = s[y == 1]; neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0) + 0.5 * (diff == 0)))


def spearman_pair(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    if float(np.std(a)) <= 1e-12 or float(np.std(b)) <= 1e-12:
        return None
    ra = rankdata(a); rb = rankdata(b)
    if float(np.std(ra)) <= 1e-12 or float(np.std(rb)) <= 1e-12:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


def scene_macro_rate(pairs, scenes, fn):
    vals = []
    for sc in sorted(set(scenes.values())):
        sub = [p for p in pairs if p['scene'] == sc]
        vals.append(float(np.mean([1.0 if fn(p) else 0.0 for p in sub])))
    return float(np.mean(vals))


def scene_macro_value(pairs, scenes, value_fn):
    """value_fn returns None or float; per-scene mean of defined values then macro."""
    vals = []
    for sc in sorted(set(scenes.values())):
        sub = [p for p in pairs if p['scene'] == sc]
        vs = [value_fn(p) for p in sub]
        vs = [float(v) for v in vs if v is not None]
        if vs:
            vals.append(float(np.mean(vs)))
    return float(np.mean(vals)) if vals else None


def scene_macro_median(pairs, scenes, value_fn):
    vals = []
    for sc in sorted(set(scenes.values())):
        sub = [p for p in pairs if p['scene'] == sc]
        vs = [value_fn(p) for p in sub]
        vs = [float(v) for v in vs if v is not None]
        if vs:
            vals.append(float(np.median(vs)))
    return float(np.mean(vals)) if vals else None


def scene_macro_coverage(pairs, scenes, value_fn):
    vals = []
    valid_scenes = 0
    valid_samples = 0
    for sc in sorted(set(scenes.values())):
        sub = [p for p in pairs if p['scene'] == sc]
        vs = [value_fn(p) for p in sub]
        vs = [float(v) for v in vs if v is not None]
        if vs:
            valid_scenes += 1
            valid_samples += len(vs)
            vals.append(float(np.mean(vs)))
    return dict(value=(float(np.mean(vals)) if vals else None),
                valid_scenes=valid_scenes,
                total_scenes=len(set(scenes.values())),
                valid_samples=valid_samples,
                n_pairs=len(pairs))


def metric_summary(sel_metrics, ids, scenes):
    by_scene = {}
    for p in ids:
        by_scene.setdefault(scenes[p], []).append(sel_metrics[p])
    per = []
    for sc in sorted(by_scene):
        ms = by_scene[sc]
        rr = np.array([m['RR'] for m in ms], float)
        rre = np.array([m['RRE'] for m in ms], float)
        rte = np.array([m['RTE'] for m in ms], float)
        bad_vals = []
        for m in ms:
            if m.get('bad_pose') is not None:
                bad_vals.append(float(bool(m['bad_pose'])))
            else:
                bad_vals.append(float((m['RRE'] >= 5.0) or (m['RTE'] >= 0.1)))
        bad = np.asarray(bad_vals, float)
        per.append(dict(scene=sc, n=len(ms), RR=float(rr.mean()),
                        RRE_mean=float(rre.mean()), RRE_median=float(np.median(rre)),
                        RTE_mean=float(rte.mean()), RTE_median=float(np.median(rte)),
                        bad_rate=float(bad.mean()), bad_total=int(bad.sum())))
    def mac(k):
        return float(np.mean([x[k] for x in per]))
    return dict(n=len(ids), n_scenes=len(per),
                RR=mac('RR'), RRE_mean=mac('RRE_mean'), RRE_median=mac('RRE_median'),
                RTE_mean=mac('RTE_mean'), RTE_median=mac('RTE_median'),
                bad_rate=mac('bad_rate'), bad_total=int(sum(x['bad_total'] for x in per)),
                RR_pooled=float(np.mean([m['RR'] for m in sel_metrics.values()])),
                _per_scene=per)


def diagnose_dataset(ds):
    cfg = DATA[ds]
    d = json.load(open(ROOT / cfg['full']))
    cj = json.load(open(ROOT / cfg['compare']))
    man = load_manifest_map(cfg['manifest'])
    cps = {r['pair_id']: r for r in cj['pairs']}
    rows = d['rows']
    ids = [r['pair_id'] for r in rows]
    scenes = {r['pair_id']: r['scene'] for r in rows}
    cand = candidate_metrics_for_dataset(ds, cfg)
    weights = np.array([D1D_WEIGHTS[k] for k in D1D_CHANNEL_ORDER], float)

    pairs = []
    n_checked = 0
    for r in rows:
        pid = r['pair_id']
        inner = r['selection']['selection']
        ch = inner['channels_all']
        all_src = inner['all_sources']
        n_all = len(all_src)
        for k in D1D_CHANNEL_ORDER:
            if len(ch[k]) != n_all:
                raise ValueError(f'{ds}/{pid}: channel length mismatch {k}')
        cm = cand[pid]
        if len(cm) != n_all:
            raise ValueError(f'{ds}/{pid}: candidate metrics length {len(cm)} != {n_all}')
        bank = list(map(int, inner['bank_pool_indices']))
        if any(i < 0 or i >= n_all for i in bank):
            raise ValueError(f'{ds}/{pid}: bank index out of range')
        old_idx = [0] + [i for i, s in enumerate(all_src) if s == 'sp']
        # ---- integrity: reproduce frozen combined selection ----
        Z = np.stack([zscore(np.asarray(ch[k], float)[bank]) for k in D1D_CHANNEL_ORDER], 1)
        combined = Z @ weights
        bi = int(np.argmax(combined))
        sel_pool = int(inner['selected_pool_index'])
        if bank[bi] != sel_pool:
            raise ValueError(f'{ds}/{pid}: combined argmax {bank[bi]} != stored selected_pool_index {sel_pool}')
        branch_metric = r['branches']['new_multiev']['metric']
        cm_sel = cm[sel_pool]
        if int(cm_sel['RR']) != int(branch_metric['RR']):
            raise ValueError(f'{ds}/{pid}: selected candidate RR mismatch archived branch')
        if abs(float(cm_sel['RRE']) - float(branch_metric['RRE'])) > 1e-6 or abs(float(cm_sel['RTE']) - float(branch_metric['RTE'])) > 1e-6:
            raise ValueError(f'{ds}/{pid}: selected candidate RRE/RTE mismatch archived branch')
        # ---- integrity: oracle parity with archived coverage ----
        rr_bank = np.array([cm[i]['RR'] for i in bank], int)
        oracle_new = int(rr_bank.max() == 1) if len(rr_bank) else 0
        old_rr = np.array([cm[i]['RR'] for i in old_idx], int)
        oracle_old = int(old_rr.max() == 1) if len(old_rr) else 0
        all_rr = np.array([m['RR'] for m in cm], int)
        oracle_all27 = int(all_rr.max() == 1) if len(all_rr) else 0
        cov_new = r['proposal_coverage']['new_bank_14']
        cov_old = r['proposal_coverage']['old_bank_14']
        if int(cov_new['oracle_RR1']) != oracle_new or int(cov_old['oracle_RR1']) != oracle_old:
            raise ValueError(f'{ds}/{pid}: oracle parity mismatch with archived proposal_coverage')
        if oracle_new == 1 and oracle_all27 != 1:
            raise ValueError(f'{ds}/{pid}: retained oracle 1 but full pool oracle 0')
        n_checked += 1
        bank_metrics = [cm[i] for i in bank]
        pairs.append(dict(
            pid=pid, scene=r['scene'], bank=bank, old_idx=old_idx,
            Z=Z, combined=combined, bi=bi,
            ch_bank={k: np.asarray(ch[k], float)[bank] for k in D1D_CHANNEL_ORDER},
            bank_metrics=bank_metrics, cand=cm,
            rr_bank=rr_bank,
            rre_bank=np.array([m['RRE'] for m in bank_metrics], float),
            rte_bank=np.array([m['RTE'] for m in bank_metrics], float),
            oracle_new=oracle_new, oracle_old=oracle_old, oracle_all27=oracle_all27,
            selected_metric=branch_metric,
            da3_rr=int(cps[pid]['da3_prune']['RR']),
            raw_rr=int(cps[pid]['raw']['RR']),
            cov_new=cov_new, cov_old=cov_old,
            selected_T=r['branches']['new_multiev'].get('T'),
        ))
    if n_checked != len(rows):
        raise ValueError(f'{ds}: checked {n_checked} != rows {len(rows)}')

    sel_m = {p['pid']: p['selected_metric'] for p in pairs}
    selected_stats = metric_summary(sel_m, ids, scenes)
    da3_macro = scene_macro_rate(pairs, scenes, lambda p: p['da3_rr'] == 1)
    raw_macro = scene_macro_rate(pairs, scenes, lambda p: p['raw_rr'] == 1)
    oracle_new_macro = scene_macro_rate(pairs, scenes, lambda p: p['oracle_new'] == 1)
    oracle_old_macro = scene_macro_rate(pairs, scenes, lambda p: p['oracle_old'] == 1)
    oracle_all27_macro = scene_macro_rate(pairs, scenes, lambda p: p['oracle_all27'] == 1)
    selected_rr_macro = selected_stats['RR']

    # 1) disjoint failure partition: S selected, B retained-bank coverage, U full-pool coverage
    def is_S(p): return int(p['selected_metric']['RR']) == 1
    def is_B(p): return p['oracle_new'] == 1
    def is_U(p): return p['oracle_all27'] == 1
    partition_defs = {
        'selected_success': lambda p: is_S(p),
        'selection_failure_retained_bank_has_RR1': lambda p: (not is_S(p)) and is_B(p),
        'retention_failure_full_pool_has_RR1_not_retained': lambda p: (not is_S(p)) and (not is_B(p)) and is_U(p),
        'generation_coverage_failure_no_pool_RR1': lambda p: (not is_S(p)) and (not is_B(p)) and (not is_U(p)),
    }
    failure_partition = {}
    for name, fn in partition_defs.items():
        failure_partition[name] = dict(
            count=int(sum(1 for p in pairs if fn(p))),
            pooled_rate=float(np.mean([1.0 if fn(p) else 0.0 for p in pairs])),
            scene_macro_rate=scene_macro_rate(pairs, scenes, fn),
        )
    partition_count_sum = sum(v['count'] for v in failure_partition.values())
    if partition_count_sum != len(pairs):
        raise ValueError(f'{ds}: failure partition not disjoint/complete: {partition_count_sum} != {len(pairs)}')
    failure_partition['count_sum_equals_n'] = True

    # 2) DA3 deficit conditional decomposition (scene-macro identity)
    def is_D(p): return p['da3_rr'] == 1
    dec_defs = {
        'da3_success_selection_miss': lambda p: is_D(p) and (not is_S(p)) and is_B(p),
        'da3_success_outside_bank_retained_total': lambda p: is_D(p) and (not is_S(p)) and (not is_B(p)),
        'da3_success_outside_bank_full_pool_covers': lambda p: is_D(p) and (not is_S(p)) and (not is_B(p)) and is_U(p),
        'da3_success_outside_full_pool': lambda p: is_D(p) and (not is_S(p)) and (not is_B(p)) and (not is_U(p)),
        'selected_success_da3_fail': lambda p: is_S(p) and (not is_D(p)),
        'both_success': lambda p: is_S(p) and is_D(p),
        'both_fail': lambda p: (not is_S(p)) and (not is_D(p)),
    }
    da3_decomp = {}
    for name, fn in dec_defs.items():
        da3_decomp[name] = dict(
            count=int(sum(1 for p in pairs if fn(p))),
            pooled_rate=float(np.mean([1.0 if fn(p) else 0.0 for p in pairs])),
            scene_macro_rate=scene_macro_rate(pairs, scenes, fn),
        )
    da3_decomp['identity_scene_macro'] = dict(
        da3_minus_selected=da3_macro - selected_rr_macro,
        da3_success_selection_miss_plus_outside_bank_minus_selected_success_da3_fail=float(
            da3_decomp['da3_success_selection_miss']['scene_macro_rate'] +
            da3_decomp['da3_success_outside_bank_retained_total']['scene_macro_rate'] -
            da3_decomp['selected_success_da3_fail']['scene_macro_rate']),
    )
    ident_lhs = da3_decomp['identity_scene_macro']['da3_minus_selected']
    ident_rhs = da3_decomp['identity_scene_macro']['da3_success_selection_miss_plus_outside_bank_minus_selected_success_da3_fail']
    if abs(ident_lhs - ident_rhs) > 1e-12:
        raise ValueError(f'{ds}: DA3 decomposition identity failed {ident_lhs} vs {ident_rhs}')

    # 3) selection-miss error-axis + RMSE decomposition (rotation / translation / cross)
    sel_miss = [p for p in pairs if is_B(p) and not is_S(p)]
    miss_axis = dict(
        n_selection_misses=len(sel_miss),
        n_pairs_total=len(pairs),
        denominator_note='pooled counts among all pairs; rates also provided as fraction of selection misses and scene-macro all-pair rates',
    )
    axis_flags = {
        'selected_RRE_ge5': lambda p: p['selected_metric']['RRE'] >= 5.0,
        'selected_RTE_ge01': lambda p: p['selected_metric']['RTE'] >= 0.1,
        'selected_lowRRE_highRTE': lambda p: p['selected_metric']['RRE'] < 5.0 and p['selected_metric']['RTE'] >= 0.1,
        'selected_highRRE_lowRTE': lambda p: p['selected_metric']['RRE'] >= 5.0 and p['selected_metric']['RTE'] < 0.1,
        'selected_both_high': lambda p: p['selected_metric']['RRE'] >= 5.0 and p['selected_metric']['RTE'] >= 0.1,
        'selected_mid_band_RRElt5_RTElt01': lambda p: p['selected_metric']['RRE'] < 5.0 and p['selected_metric']['RTE'] < 0.1,
        'oracle_same_candidate_both5': lambda p: p['cov_new'].get('oracle_both5', 0) == 1,
        'oracle_RRE_lt5': lambda p: p['cov_new'].get('oracle_RRE_lt5', 0) == 1,
        'oracle_RTE_lt01': lambda p: p['cov_new'].get('oracle_RTE_lt01', 0) == 1,
    }
    for name, fn in axis_flags.items():
        cnt = int(sum(1 for p in sel_miss if fn(p)))
        miss_axis[name] = dict(
            count=cnt,
            pooled_rate_all_pairs=float(cnt / len(pairs)),
            pooled_rate_among_misses=float(cnt / len(sel_miss)) if sel_miss else None,
            scene_macro_all_pairs=scene_macro_rate(pairs, scenes, lambda p, fn=fn: is_B(p) and (not is_S(p)) and fn(p)),
        )
    miss_axis['selected_RRE_median'] = dict(
        pooled=float(np.median([p['selected_metric']['RRE'] for p in sel_miss])) if sel_miss else None,
        scene_macro=scene_macro_median(pairs, scenes, lambda p: p['selected_metric']['RRE'] if (is_B(p) and not is_S(p)) else None),
    )
    miss_axis['selected_RTE_median'] = dict(
        pooled=float(np.median([p['selected_metric']['RTE'] for p in sel_miss])) if sel_miss else None,
        scene_macro=scene_macro_median(pairs, scenes, lambda p: p['selected_metric']['RTE'] if (is_B(p) and not is_S(p)) else None),
    )
    miss_axis['oracle_RR1_min_RRE_median'] = dict(
        pooled=float(np.median([np.min(p['rre_bank'][p['rr_bank'] == 1]) for p in sel_miss])) if sel_miss else None,
        scene_macro=scene_macro_median(pairs, scenes, lambda p: np.min(p['rre_bank'][p['rr_bank'] == 1]) if (is_B(p) and not is_S(p)) else None),
    )
    miss_axis['oracle_RR1_min_RTE_median'] = dict(
        pooled=float(np.median([np.min(p['rte_bank'][p['rr_bank'] == 1]) for p in sel_miss])) if sel_miss else None,
        scene_macro=scene_macro_median(pairs, scenes, lambda p: np.min(p['rte_bank'][p['rr_bank'] == 1]) if (is_B(p) and not is_S(p)) else None),
    )

    # exact RMSE^2 decomposition: rot_term + trans_term + cross_term
    rmse_dec_rows = []
    rmse_dec_by_pid = {}
    for p in sel_miss:
        T_ours = p['selected_T']
        if T_ours is None:
            raise ValueError(f'{ds}/{p["pid"]}: missing selected T for rmse decomposition')
        row = man[p['pid']]
        Q = np.load(paths(ds, row)['target_cloud']).astype(np.float64)
        T_gt = np.linalg.inv(T_gt_s2t(row))
        T_est = np.linalg.inv(np.asarray(T_ours, float))
        Rg, tg = T_gt[:3, :3], T_gt[:3, 3]
        Re, te = T_est[:3, :3], T_est[:3, 3]
        Dp = (Q @ (Rg - Re).T)  # (N,3) (Rg-Re)p
        dt = tg - te
        rot_term = float(np.mean(np.sum(Dp * Dp, axis=1)))
        trans_term = float(np.sum(dt * dt))
        cross_term = float(2.0 * np.mean(Dp @ dt))
        total = rot_term + trans_term + cross_term
        rmse_branch = float(p['selected_metric']['rmse'])
        if abs(total - rmse_branch * rmse_branch) > 1e-6 * max(1.0, rmse_branch * rmse_branch):
            raise ValueError(f'{ds}/{p["pid"]}: RMSE decomposition total {total} != archived {rmse_branch**2}')
        denom = rot_term + trans_term
        rr_dec = dict(
            pid=p['pid'], scene=p['scene'], rot_term=rot_term, trans_term=trans_term,
            cross_term=cross_term, total=total,
            rot_share_no_cross=(rot_term / denom if denom > 0 else None),
            trans_share_no_cross=(trans_term / denom if denom > 0 else None),
            cross_share=(cross_term / total if total > 0 else None),
            rot_gt_trans=bool(rot_term > trans_term))
        rmse_dec_rows.append(rr_dec)
        rmse_dec_by_pid[p['pid']] = rr_dec
    miss_axis['rmse_decomposition'] = dict(
        n=len(rmse_dec_rows),
        note='RMSE^2 = mean||(R_gt-R_est)p||^2 + ||t_gt-t_est||^2 + 2 mean((R_gt-R_est)p . (t_gt-t_est)); RRE<RTE<5deg/0.1m buckets are descriptive only',
        pooled=dict(
            rot_term_mean=float(np.mean([x['rot_term'] for x in rmse_dec_rows])) if rmse_dec_rows else None,
            trans_term_mean=float(np.mean([x['trans_term'] for x in rmse_dec_rows])) if rmse_dec_rows else None,
            cross_term_mean=float(np.mean([x['cross_term'] for x in rmse_dec_rows])) if rmse_dec_rows else None,
            total_mean=float(np.mean([x['total'] for x in rmse_dec_rows])) if rmse_dec_rows else None,
            rot_term_median=float(np.median([x['rot_term'] for x in rmse_dec_rows])) if rmse_dec_rows else None,
            trans_term_median=float(np.median([x['trans_term'] for x in rmse_dec_rows])) if rmse_dec_rows else None,
            cross_term_median=float(np.median([x['cross_term'] for x in rmse_dec_rows])) if rmse_dec_rows else None,
            total_median=float(np.median([x['total'] for x in rmse_dec_rows])) if rmse_dec_rows else None,
            frac_pairs_rot_gt_trans=float(np.mean([x['rot_gt_trans'] for x in rmse_dec_rows])) if rmse_dec_rows else None,
            rot_share_no_cross_mean=float(np.mean([x['rot_share_no_cross'] for x in rmse_dec_rows if x['rot_share_no_cross'] is not None])) if rmse_dec_rows else None,
            trans_share_no_cross_mean=float(np.mean([x['trans_share_no_cross'] for x in rmse_dec_rows if x['trans_share_no_cross'] is not None])) if rmse_dec_rows else None,
        ),
        scene_macro=dict(
            rot_term_mean=scene_macro_value(pairs, scenes, lambda p: rmse_dec_by_pid[p['pid']]['rot_term'] if p['pid'] in rmse_dec_by_pid else None),
            trans_term_mean=scene_macro_value(pairs, scenes, lambda p: rmse_dec_by_pid[p['pid']]['trans_term'] if p['pid'] in rmse_dec_by_pid else None),
            cross_term_mean=scene_macro_value(pairs, scenes, lambda p: rmse_dec_by_pid[p['pid']]['cross_term'] if p['pid'] in rmse_dec_by_pid else None),
            total_mean=scene_macro_value(pairs, scenes, lambda p: rmse_dec_by_pid[p['pid']]['total'] if p['pid'] in rmse_dec_by_pid else None),
            frac_pairs_rot_gt_trans=scene_macro_value(pairs, scenes, lambda p: (1.0 if rmse_dec_by_pid[p['pid']]['rot_gt_trans'] else 0.0) if p['pid'] in rmse_dec_by_pid else None),
            coverage=scene_macro_coverage(pairs, scenes, lambda p: rmse_dec_by_pid[p['pid']]['total'] if p['pid'] in rmse_dec_by_pid else None),
        ),
    )

    # 4) channel selection modes (single / LOO / uniform / combined)
    def eval_selection_mode(mode):
        sel = {}
        for p in pairs:
            Z = p['Z']; bank = p['bank']; cm = p['cand']
            if mode == 'combined':
                sc = p['combined']
            elif mode.startswith('only_'):
                k = mode[5:]
                sc = Z[:, D1D_CHANNEL_ORDER.index(k)]
            elif mode.startswith('loo_'):
                k = mode[4:]
                ww = weights.copy(); ww[D1D_CHANNEL_ORDER.index(k)] = 0.0
                sc = Z @ ww
            elif mode == 'uniform':
                sc = Z.mean(axis=1)
            else:
                raise ValueError(mode)
            j = int(np.argmax(sc))
            m = cm[bank[j]]
            sel[p['pid']] = dict(RR=int(m['RR']), RRE=float(m['RRE']), RTE=float(m['RTE']))
        return metric_summary(sel, ids, scenes), sel

    channel_modes = ['combined', 'uniform'] + ['only_' + k for k in D1D_CHANNEL_ORDER] + ['loo_' + k for k in D1D_CHANNEL_ORDER]
    channel_selection = {}
    mode_sel = {}
    for m in channel_modes:
        summ, sel = eval_selection_mode(m)
        channel_selection[m] = summ
        mode_sel[m] = sel
    # paired LOO repairs/regressions vs combined
    paired_loo = {}
    base_sel = mode_sel['combined']
    for k in D1D_CHANNEL_ORDER:
        s2 = mode_sel['loo_' + k]
        rep = [pid for pid in ids if base_sel[pid]['RR'] == 0 and s2[pid]['RR'] == 1]
        reg = [pid for pid in ids if base_sel[pid]['RR'] == 1 and s2[pid]['RR'] == 0]
        paired_loo['loo_' + k] = dict(
            repairs_count=len(rep), regressions_count=len(reg), net=len(rep) - len(reg),
            repairs_scene_macro=scene_macro_rate(pairs, scenes, lambda p, rep=set(rep): p['pid'] in rep),
            regressions_scene_macro=scene_macro_rate(pairs, scenes, lambda p, reg=set(reg): p['pid'] in reg),
            RR_macro_delta_vs_combined=channel_selection['loo_' + k]['RR'] - channel_selection['combined']['RR'],
            RR_pooled_delta_vs_combined=channel_selection['loo_' + k]['RR_pooled'] - channel_selection['combined']['RR_pooled'],
        )

    # 5) channel diagnostics: pooled + scene-macro; shared-witness contribution on selection misses
    channel_diag = {}
    for k in list(D1D_CHANNEL_ORDER) + ['combined']:
        per_pair = []
        for p in pairs:
            if p['oracle_new'] != 1:
                continue
            sc = p['combined'] if k == 'combined' else p['ch_bank'][k]
            y = p['rr_bank']
            j = int(np.argmax(sc))
            order = np.argsort(-sc, kind='mergesort')
            rr1_pos = [rank + 1 for rank, idx in enumerate(order) if y[idx] == 1]
            margin = float(np.max(sc[y == 1]) - np.max(sc[y == 0])) if ((y == 1).any() and (y == 0).any()) else None
            per_pair.append(dict(
                pid=p['pid'], scene=p['scene'], auc=auc_score(sc, y), top1_rr=int(y[j] == 1),
                srre=spearman_pair(sc, -p['rre_bank']), srte=spearman_pair(sc, -p['rte_bank']),
                margin_own=margin, best_rr1_rank=(min(rr1_pos) if rr1_pos else None)))
        def pooled_mean(key):
            vs = [x[key] for x in per_pair if x[key] is not None]
            return float(np.mean(vs)) if vs else None
        def pooled_median(key):
            vs = [x[key] for x in per_pair if x[key] is not None]
            return float(np.median(vs)) if vs else None
        # compute scene_macro by grouping per_pair scene directly
        def macro_over_entries(key, fn=np.mean):
            vals = []
            for sc in sorted(set(x['scene'] for x in per_pair)):
                vs = [x[key] for x in per_pair if x['scene'] == sc and x[key] is not None]
                if vs:
                    vals.append(float(fn(vs)))
            return float(np.mean(vals)) if vals else None
        channel_diag[k] = dict(
            n_pairs_with_oracle_RR1=len(per_pair),
            n_pairs_auc_defined=len([x for x in per_pair if x['auc'] is not None]),
            n_pairs_spearman_RRE_defined=len([x for x in per_pair if x['srre'] is not None]),
            n_pairs_spearman_RTE_defined=len([x for x in per_pair if x['srte'] is not None]),
            n_pairs_own_margin_defined=len([x for x in per_pair if x['margin_own'] is not None]),
            pooled=dict(
                auc_mean=pooled_mean('auc'), auc_median=pooled_median('auc'),
                top1_RR_rate=float(np.mean([x['top1_rr'] for x in per_pair])) if per_pair else None,
                spearman_negRRE_mean=pooled_mean('srre'), spearman_negRRE_median=pooled_median('srre'),
                spearman_negRRE_positive_frac=(float(np.mean([x['srre'] > 0 for x in per_pair if x['srre'] is not None])) if any(x['srre'] is not None for x in per_pair) else None),
                spearman_negRTE_mean=pooled_mean('srte'), spearman_negRTE_median=pooled_median('srte'),
                spearman_negRTE_positive_frac=(float(np.mean([x['srte'] > 0 for x in per_pair if x['srte'] is not None])) if any(x['srte'] is not None for x in per_pair) else None),
                own_margin_RR1_minus_nonRR1_median=pooled_median('margin_own'),
                best_RR1_rank_mean=pooled_mean('best_rr1_rank'), best_RR1_rank_median=pooled_median('best_rr1_rank'),
            ),
            scene_macro=dict(
                auc_mean=macro_over_entries('auc', np.mean),
                top1_RR_rate=macro_over_entries('top1_rr', np.mean),
                spearman_negRRE_mean=macro_over_entries('srre', np.mean),
                spearman_negRTE_mean=macro_over_entries('srte', np.mean),
                own_margin_RR1_minus_nonRR1_mean=macro_over_entries('margin_own', np.mean),
                own_margin_RR1_minus_nonRR1_median=macro_over_entries('margin_own', np.median),
                best_RR1_rank_mean=macro_over_entries('best_rr1_rank', np.mean),
                best_RR1_rank_median=macro_over_entries('best_rr1_rank', np.median),
            ),
        )

    # shared-witness contribution on frozen selection misses
    witness_rows = []
    witness_max_abs_sum_err = 0.0
    for p in sel_miss:
        rr1_idx = np.where(p['rr_bank'] == 1)[0]
        if len(rr1_idx) == 0:
            raise ValueError(f'{ds}/{p["pid"]}: miss without RR1 candidate')
        # highest combined-score RR1 witness; stable first index tie
        wal = int(rr1_idx[int(np.argmax(p['combined'][rr1_idx]))])
        sel = p['bi']
        diff = weights * (p['Z'][wal] - p['Z'][sel])
        score_gap = float(p['combined'][wal] - p['combined'][sel])
        sum_err = abs(float(diff.sum()) - score_gap)
        witness_max_abs_sum_err = max(witness_max_abs_sum_err, sum_err)
        if sum_err > 1e-9:
            raise ValueError(f'{ds}/{p["pid"]}: shared-witness contribution sum mismatch {diff.sum()} vs {score_gap}')
        witness_rows.append(dict(pid=p['pid'], scene=p['scene'], contrib=diff,
                                 score_gap=score_gap, witness_pool=p['bank'][wal],
                                 selected_pool=p['bank'][sel]))
    contrib_summary = {}
    for ci, k in enumerate(D1D_CHANNEL_ORDER):
        vals = [r['contrib'][ci] for r in witness_rows]
        contrib_summary[k] = dict(
            weight=float(weights[ci]),
            pooled_mean=float(np.mean(vals)) if vals else None,
            pooled_median=float(np.median(vals)) if vals else None,
            scene_macro_mean=scene_macro_value(pairs, scenes, lambda p, ci=ci: next((r['contrib'][ci] for r in witness_rows if r['pid'] == p['pid']), None)),
            fraction_negative_pooled=float(np.mean([v < 0 for v in vals])) if vals else None,
            fraction_positive_pooled=float(np.mean([v > 0 for v in vals])) if vals else None,
            scene_macro_coverage=scene_macro_coverage(pairs, scenes, lambda p, ci=ci: next((r['contrib'][ci] for r in witness_rows if r['pid'] == p['pid']), None)),
            note='contribution w_k*(Z[witness,k]-Z[selected,k]) on frozen selection misses; witness = highest-combined-score RR1 candidate',
        )
    gap_vals = [r['score_gap'] for r in witness_rows]
    witness_summary = dict(
        n_selection_misses=len(witness_rows),
        score_gap_pooled_mean=float(np.mean(gap_vals)) if gap_vals else None,
        score_gap_pooled_median=float(np.median(gap_vals)) if gap_vals else None,
        score_gap_scene_macro_mean=scene_macro_value(pairs, scenes, lambda p: next((r['score_gap'] for r in witness_rows if r['pid'] == p['pid']), None)),
        channel_contributions=contrib_summary,
        sum_check_max_abs_error=float(witness_max_abs_sum_err),
        scene_macro_coverage=scene_macro_coverage(pairs, scenes, lambda p: next((r['score_gap'] for r in witness_rows if r['pid'] == p['pid']), None)),
        note='scene_macro_coverage reports valid scenes/samples for miss-conditioned macro averaging; pooled denominators are n_selection_misses',
    )

    # 6) per-scene diagnosis
    per_scene = {}
    for sc in sorted(set(scenes.values())):
        sub = [p for p in pairs if p['scene'] == sc]
        sel_scene = {p['pid']: p['selected_metric'] for p in sub}
        ms = metric_summary(sel_scene, [p['pid'] for p in sub], {p['pid']: sc for p in sub})
        # remove nested per_scene
        row = dict(n=ms['n'], RR=ms['RR'], RRE_mean=ms['RRE_mean'], RRE_median=ms['RRE_median'],
                   RTE_mean=ms['RTE_mean'], RTE_median=ms['RTE_median'],
                   bad_rate=ms['bad_rate'], bad_total=ms['bad_total'])
        row.update(dict(
            oracle_new=float(np.mean([p['oracle_new'] for p in sub])),
            oracle_old=float(np.mean([p['oracle_old'] for p in sub])),
            oracle_all27=float(np.mean([p['oracle_all27'] for p in sub])),
            da3=float(np.mean([p['da3_rr'] for p in sub])),
            raw=float(np.mean([p['raw_rr'] for p in sub])),
            selected_success=float(np.mean([is_S(p) for p in sub])),
            selection_failure=float(np.mean([(not is_S(p)) and is_B(p) for p in sub])),
            retention_failure=float(np.mean([(not is_S(p)) and (not is_B(p)) and is_U(p) for p in sub])),
            generation_failure=float(np.mean([(not is_S(p)) and (not is_B(p)) and (not is_U(p)) for p in sub])),
            da3_success_selection_miss=float(np.mean([is_D(p) and (not is_S(p)) and is_B(p) for p in sub])),
            da3_success_outside_bank=float(np.mean([is_D(p) and (not is_S(p)) and (not is_B(p)) for p in sub])),
            selected_success_da3_fail=float(np.mean([is_S(p) and (not is_D(p)) for p in sub])),
        ))
        per_scene[sc] = row

    # 7) frozen 2x2 supporting evidence + cost detail
    frozen_2x2 = {k: {kk: d['summary'][k].get(kk) for kk in
                      ('RR', 'RRE_mean', 'RRE_median', 'RTE_mean', 'RTE_median', 'bad_pose_rate', 'bad_pose_total', 'n_valid_pairs')}
                  for k in ('old_bank_d5', 'old_bank_d1a', 'old_bank_multiev',
                            'new_bank_d5', 'new_bank_d1a', 'new_bank_multiev', 'all27_bank_d5_t0')
                  if k in d['summary']}
    t = d['timing']; tm = t['full_pool_attribution_workload']['mean_sec']
    total_ret = t['retained_bank_main_verifier']['mean_total_sec']
    cost = dict(
        selection_wall_sec=t['selection_wall_sec'], jobs=t['jobs'],
        parallel_pairs_per_sec_full_workload=t['selection_pairs_per_sec_parallel_wall_full_workload'],
        worker_latency_sec_mean_in_parallel_pool=t['worker_latency_sec_mean_in_parallel_pool'],
        worker_latency_sec_median_in_parallel_pool=t['worker_latency_sec_median_in_parallel_pool'],
        full_pool_mean_total_sec=tm.get('full_pool_attribution_total_sec'),
        full_pool_attribution_mean_sec_all_channels=tm,
        retained_main_verifier_mean_total_sec=total_ret,
        retained_breakdown_mean_sec=t['retained_bank_main_verifier']['channel_breakdown_sec_mean'],
        retained_share={k: (v / total_ret if total_ret else None)
                        for k, v in t['retained_bank_main_verifier']['channel_breakdown_sec_mean'].items()},
        representation_build_sec_mean=tm.get('fixedfield_build_rep_sec'),
        representation_build_share_retained=(tm.get('fixedfield_build_rep_sec') / total_ret if total_ret else None),
        archived_proposal_generation_costs=t['archived_proposal_generation_costs'],
        timing_note=t.get('note'),
        caveat=('normal_dot and edge_cd share one FixedSourceViewObjective.score_components call; '
                'their separate marginal costs cannot be inferred from this timing block. Selection timings '
                'are worker/component timings, not end-to-end FPS; full-pool attribution vs retained replay distinguished.'),
    )

    # 8) explicit decision predicates (no undocumented thresholds)
    fp = failure_partition
    decision = dict(
        selected_rr_macro=selected_rr_macro,
        oracle_new_macro=oracle_new_macro,
        oracle_old_macro=oracle_old_macro,
        oracle_all27_macro=oracle_all27_macro,
        da3_macro=da3_macro,
        raw_macro=raw_macro,
        selection_gap_macro=oracle_new_macro - selected_rr_macro,
        oracle_all27_gain_over_new_macro=oracle_all27_macro - oracle_new_macro,
        oracle_new_minus_da3_macro=oracle_new_macro - da3_macro,
        dominant_failure_by_scene_macro=max(
            ['selection_failure_retained_bank_has_RR1',
             'retention_failure_full_pool_has_RR1_not_retained',
             'generation_coverage_failure_no_pool_RR1'],
            key=lambda k: fp[k]['scene_macro_rate']),
        dominant_failure_by_pooled_count=max(
            ['selection_failure_retained_bank_has_RR1',
             'retention_failure_full_pool_has_RR1_not_retained',
             'generation_coverage_failure_no_pool_RR1'],
            key=lambda k: fp[k]['count']),
        selection_failure_exceeds_retention_plus_generation_macro=bool(
            fp['selection_failure_retained_bank_has_RR1']['scene_macro_rate'] >
            fp['retention_failure_full_pool_has_RR1_not_retained']['scene_macro_rate'] +
            fp['generation_coverage_failure_no_pool_RR1']['scene_macro_rate']),
        da3_deficit_components_scene_macro=dict(
            selection_miss=da3_decomp['da3_success_selection_miss']['scene_macro_rate'],
            outside_bank_total=da3_decomp['da3_success_outside_bank_retained_total']['scene_macro_rate'],
            outside_bank_full_pool_covers=da3_decomp['da3_success_outside_bank_full_pool_covers']['scene_macro_rate'],
            outside_full_pool=da3_decomp['da3_success_outside_full_pool']['scene_macro_rate'],
            selected_success_da3_fail=da3_decomp['selected_success_da3_fail']['scene_macro_rate'],
        ),
        note='predicates use scene-macro rates and explicit counts; oracle increments are upper bounds, not achievable RR gains; no method/config changes',
    )

    # frozen provenance metadata
    fm = d['meta']
    provenance = dict(
        dataset=ds, scenario=fm.get('approved_scenario'), n=fm.get('n'),
        selector=fm.get('selector'), scorer_version=fm.get('selector_contract', {}).get('scorer_version'),
        selector_weights=fm.get('selector_contract', {}).get('weights'),
        full_mode=fm.get('full_mode'), code_fingerprints=fm.get('code_fingerprints'),
        approved_input_fingerprints=fm.get('approved_input_fingerprints'),
        evaluation_complete=fm.get('evaluation_complete'),
        acceptance_pass=fm.get('acceptance_pass'),
        historical_d5_ok=fm.get('historical_d5_all27_check', {}).get('passed'),
        historical_d1a_ok=fm.get('historical_d1a_old_bank_check', {}).get('passed'),
        bank_membership_ok=fm.get('bank_membership_check', {}).get('passed'),
        integrity_checks_passed=True, n_pairs_checked=n_checked,
    )

    return dict(dataset=ds, n=len(pairs), provenance=provenance,
                selected_summary=selected_stats,
                outcomes=dict(
                    n=len(pairs),
                    selected_macro_RR=selected_rr_macro,
                    oracle_new_macro_RR=oracle_new_macro,
                    oracle_old_macro_RR=oracle_old_macro,
                    oracle_all27_macro_RR=oracle_all27_macro,
                    da3_macro_RR=da3_macro,
                    raw_macro_RR=raw_macro,
                    selection_gap_macro=oracle_new_macro - selected_rr_macro,
                    all27_gain_over_new_macro=oracle_all27_macro - oracle_new_macro,
                    da3_minus_selected_macro=da3_macro - selected_rr_macro,
                ),
                failure_partition=failure_partition,
                da3_deficit_decomposition=da3_decomp,
                selection_miss_error_axis=miss_axis,
                channel_selection=channel_selection,
                paired_loo_vs_combined=paired_loo,
                channel_diagnostics=channel_diag,
                shared_witness_on_selection_misses=witness_summary,
                per_scene=per_scene,
                frozen_2x2_summary=frozen_2x2,
                cost=cost,
                decision=decision)


def main():
    out = {}
    for ds in ['7scenes', 'scannet']:
        print('=== diagnosing', ds, flush=True)
        out[ds] = diagnose_dataset(ds)
    outp = ROOT / 'output/freereg_swapview/structbank_bottleneck_diagnosis_20261220.json'
    outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(outp, 'w'), indent=1)
    for ds in out:
        o = out[ds]
        print('\n===', ds, '===')
        print('outcomes', json.dumps(o['outcomes'], indent=1))
        print('failure_partition', json.dumps(o['failure_partition'], indent=1))
        print('da3_decomp', json.dumps(o['da3_deficit_decomposition'], indent=1))
        print('decision', json.dumps(o['decision'], indent=1))
        print('miss axis rmse', json.dumps(o['selection_miss_error_axis']['rmse_decomposition'], indent=1))
        print('witness contributions', json.dumps(o['shared_witness_on_selection_misses'], indent=1))
        print('channel selection:')
        for m, s in o['channel_selection'].items():
            print(' %-12s RR %.4f RRE %.3f/%.3f RTE %.4f/%.4f bad %.4f/%d' % (
                m, s['RR'], s['RRE_mean'], s['RRE_median'], s['RTE_mean'], s['RTE_median'],
                s['bad_rate'], s['bad_total']))
        print('LOO paired', json.dumps(o['paired_loo_vs_combined'], indent=1))
        print('channel diag', json.dumps({k: {kk: o['channel_diagnostics'][k].get(kk) for kk in
                                             ('pooled', 'scene_macro')} for k in o['channel_diagnostics']}, indent=1))
        print('cost shares', json.dumps(o['cost']['retained_share'], indent=1))
    print('SAVED', outp)


if __name__ == '__main__':
    main()
