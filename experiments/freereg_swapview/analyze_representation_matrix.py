"""Audited analysis of the dev56 structural-representation matrix.

Protocol:
- canonical fixed 56-pair dev56 manifest; all pairs remain in fixed denominator;
- TF-Global V2 D5 top1 baseline read from frozen D4 candidate JSON (best_T);
- each representation combo = D4 13 slots + SPv2 13 slots (26 frozen slots),
  rot_cluster10 (sigma=10 deg) top-1 selection; selection uses no GT;
- GT evaluation is a separate phase, per-pair isolated; invalid metrics never
  become fake zeros for continuous errors;
- contract failures are explicit; global configuration/schema errors block table.
"""
from __future__ import annotations
import argparse, json, math, sys, time, traceback
from collections import Counter
from pathlib import Path
import numpy as np
ROOT = Path('/home/data/return/paper_exam/FreeReg'); sys.path.insert(0, str(ROOT))
from experiments.freereg_swapview.swapview_common import load_manifest, paths, T_gt_s2t
from experiments.freereg_swapview.eval_rre_cluster_selection import rotation_cluster_scores
from experiments.freereg_swapview.structure_representations import REP_SYSTEM_VERSION
from experiments.freereg_coarsepose.eval_agreement_v2 import eval_ours_pair, valid_T
from experiments.freereg_swapview.analyze_global_trajectory import _S4, _cand_metrics

REP_ALG_VERSION = 'structural_prior_v2_representation_split_20261219'
CLUSTER_SIGMA = 10.0
EXPECTED_ENV = dict(python='3.8.5', numpy='1.23.1', scipy='1.9.1', opencv='4.3.0')
EXPECTED_ROW_META = dict(
    version='structural_prior_v2_fixed', n_rot_starts=64, normal_samples=200,
    normal_kappa=10.0, normal_maxiter=60, normal_seed=0, normal_uniform_sample=True,
    rotation_opt=True, translation_prior='corr', rng_mode='independent',
    normal_rng_streams='independent_source_target_rotation',
    normal_stream_seeds=dict(source=0, target=0, rotation=0),
    corr_voxel=0.10, corr_smooth=0.8, corr_normal_w=2.0, corr_peaks=8,
    corr_diversity_scale=0.10, corr_fft_zero_pad_vox=4, corr_trans_bound=2.0,
    pose_key_decimals=12, init_top_proxy=16, init_top_corr=8,
    refine_rot_steps=[0.15, 0.075, 0.0375, 0.01875, 0.009],
    refine_trans_steps=[0.20, 0.10, 0.05, 0.025, 0.0125],
    refine_iters=2, pool_n=13,
    pool_quota=dict(refined=5, init_proxy=4, init_corr=4),
    control='none', algorithm_version=REP_ALG_VERSION,
)
COMBOS = [
    # name, filename, source_rep, target_rep, source_proxy_contract, expected_proxy_source_rep
    ('dense_grid+raw', 'structural_ind56_rep_dense_grid_raw.json',
     'dense_source_grid', 'raw_target_field', 'representation', 'dense_source_grid'),
    ('dense_grid+filled', 'structural_ind56_rep_dense_grid_filled.json',
     'dense_source_grid', 'filled_target_field', 'representation', 'dense_source_grid'),
    ('point2500+raw', 'structural_ind56_rep_point2500_raw.json',
     'point_cache_2500', 'raw_target_field', 'representation', 'point_cache_2500'),
    ('point2500+filled', 'structural_ind56_rep_point2500_filled.json',
     'point_cache_2500', 'filled_target_field', 'representation', 'point_cache_2500'),
    ('point2500+raw|fixed_dense_raw_proxy', 'structural_ind56_rep_point2500_raw_fixedproxy.json',
     'point_cache_2500', 'raw_target_field', 'fixed_dense_raw', 'dense_source_grid'),
    ('point2500+filled|fixed_dense_raw_proxy', 'structural_ind56_rep_point2500_filled_fixedproxy.json',
     'point_cache_2500', 'filled_target_field', 'fixed_dense_raw', 'dense_source_grid'),
]
BASE_NAME = COMBOS[0][0]


def invalid_metric(reason):
    return dict(RR=0, pose_valid=False, RRE=None, RTE=None, rmse=None,
                bad_pose=True, num_corr=None, IR=None, FMR=None, error=str(reason))


def valid_metric(m):
    if not isinstance(m, dict) or not bool(m.get('pose_valid')):
        return False
    if int(m.get('RR', -1)) not in (0, 1):
        return False
    if not isinstance(m.get('bad_pose'), bool):
        return False
    for k in ('RRE', 'RTE', 'rmse'):
        try:
            v = float(m[k])
        except Exception:
            return False
        if not math.isfinite(v):
            return False
    return True


def _row_contract(pid, row, srep, trep, proxy_contract, expected_proxy):
    errs = []
    if not isinstance(row, dict):
        return ['row_not_dict']
    if row.get('error'):
        return ['row_error']
    cands = row.get('candidates')
    if not isinstance(cands, list) or not (1 <= len(cands) <= 13):
        errs.append('n_candidates_out_of_range')
        return errs
    if not all(isinstance(c, dict) for c in cands):
        errs.append('candidate_not_dict'); return errs
    if [c.get('rank') for c in cands] != list(range(len(cands))):
        errs.append('candidate_rank_order')
    for i, c in enumerate(cands):
        if not valid_T(c.get('T')):
            errs.append(f'invalid_T_slot_{i}'); break
        try:
            if not math.isfinite(float(c.get('score'))):
                errs.append(f'candidate_nonfinite_score_slot_{i}'); break
        except Exception:
            errs.append(f'candidate_missing_score_slot_{i}'); break
    m = row.get('meta')
    if not isinstance(m, dict):
        errs.append('missing_meta'); return errs
    pc = m.get('pool_counts')
    quotas = dict(refined=5, init_proxy=4, init_corr=4)
    pc_ok = isinstance(pc, dict) and set(pc) == set(quotas) and all(
        isinstance(pc.get(k), int) and 0 <= pc.get(k) <= quotas[k] for k in quotas)
    if not pc_ok:
        errs.append('meta_pool_counts_invalid:' + repr(pc))
    actual_groups = Counter(c.get('group') for c in cands if isinstance(c, dict))
    actual_kinds = Counter(c.get('kind') for c in cands if isinstance(c, dict))
    if pc_ok:
        if dict(actual_groups) != dict(pc):
            errs.append('actual_candidate_group_counts_mismatch_meta:' + str(dict(actual_groups)))
        if dict(actual_kinds) != dict(pc):
            errs.append('actual_candidate_kind_counts_mismatch_meta:' + str(dict(actual_kinds)))
        if len(cands) != sum(pc.values()):
            errs.append('candidate_total_mismatch_pool_counts')
    for k, v in EXPECTED_ROW_META.items():
        if m.get(k) != v:
            errs.append(f'meta_{k}_mismatch:{m.get(k)!r}!={v!r}'); break
    dm = m.get('data_meta')
    if not isinstance(dm, dict):
        errs.append('missing_data_meta'); return errs
    req_dm = dict(representation_system=REP_SYSTEM_VERSION,
                  source_representation=srep, proposal_source_representation=srep,
                  target_representation=trep, source_proxy_contract=proxy_contract,
                  proxy_source_representation=expected_proxy)
    for k, v in req_dm.items():
        if dm.get(k) != v:
            errs.append(f'data_meta_{k}_mismatch:{dm.get(k)!r}!={v!r}'); break
    impl = dm.get('d1d3_impl')
    if not isinstance(impl, str) or not impl.startswith('d1d3_core.'):
        errs.append('missing_shared_d1d3_impl')
    return errs


def _load_top(path):
    d = json.load(open(path))
    return d


def _check_top_meta(d, dataset, srep, trep, proxy_contract):
    errs = []
    m = d.get('meta')
    if not isinstance(m, dict):
        return ['missing_top_meta']
    if m.get('dataset') != dataset:
        errs.append('dataset_mismatch')
    if int(m.get('n', -1)) != 56:
        errs.append('top_n!=56')
    if m.get('algorithm_version') != REP_ALG_VERSION:
        errs.append('algorithm_version_mismatch')
    if m.get('representation_system') != REP_SYSTEM_VERSION:
        errs.append('representation_system_mismatch')
    if m.get('source_representation') != srep:
        errs.append('source_representation_mismatch')
    if m.get('target_representation') != trep:
        errs.append('target_representation_mismatch')
    if m.get('source_proxy_contract') != proxy_contract:
        errs.append('source_proxy_contract_mismatch')
    if m.get('rng_mode') != 'independent':
        errs.append('rng_mode_mismatch')
    env = m.get('environment')
    if not isinstance(env, dict):
        errs.append('missing_environment_fingerprint')
    else:
        for k, v in EXPECTED_ENV.items():
            if str(env.get(k)) != str(v):
                errs.append(f'env_{k}_mismatch:{env.get(k)}!={v}')
    return errs


def _sc_macro(rows, scenes, fn):
    scs = sorted(set(scenes.values()))
    vals = []
    for sc in scs:
        rr = [r for r in rows if r['scene'] == sc]
        vals.append(float(np.mean([fn(r) for r in rr])))
    return float(np.mean(vals)) if vals else None


def summarize(metric_by_id, ids, scenes):
    rows = []
    for pid in ids:
        m = metric_by_id.get(pid) or invalid_metric('missing_metric')
        ok = bool(m.get('pose_valid')) and m.get('RRE') is not None and m.get('RTE') is not None
        rows.append(dict(pair_id=pid, scene=scenes[pid], ok=ok,
                         RR=int(m.get('RR', 0)) if ok else int(m.get('RR', 0)),
                         bad=bool(m.get('bad_pose', True)),
                         RRE=float(m['RRE']) if ok else None,
                         RTE=float(m['RTE']) if ok else None,
                         rmse=float(m['rmse']) if ok and m.get('rmse') is not None else None,
                         error=m.get('error')))

    def scene_cont(key, fn):
        per = []
        for sc in sorted(set(scenes[p] for p in ids)):
            v = [r[key] for r in rows if r['scene'] == sc and r[key] is not None]
            if v:
                per.append(float(fn(v)))
        return float(np.mean(per)) if per else None

    out = dict(
        n=len(ids), n_valid=int(sum(r['ok'] for r in rows)),
        n_metric_errors=int(sum(r['error'] is not None for r in rows)),
        RR_macro=_sc_macro(rows, scenes, lambda r: r['RR']),
        bad_total=int(sum(r['bad'] for r in rows)),
        RRE_mean_macro=scene_cont('RRE', np.mean),
        RRE_med_macro=scene_cont('RRE', np.median),
        RTE_mean_macro=scene_cont('RTE', np.mean),
        RTE_med_macro=scene_cont('RTE', np.median),
        RRE_lt5_count=int(sum(r['RRE'] is not None and r['RRE'] < 5 for r in rows)),
        RRE_lt10_count=int(sum(r['RRE'] is not None and r['RRE'] < 10 for r in rows)),
        RRE_lt5_macro=_sc_macro(rows, scenes,
                                lambda r: int(r['RRE'] is not None and r['RRE'] < 5)),
        RRE_lt10_macro=_sc_macro(rows, scenes,
                                 lambda r: int(r['RRE'] is not None and r['RRE'] < 10)),
    )
    out['per_scene'] = {}
    for sc in sorted(set(scenes[p] for p in ids)):
        rr = [r for r in rows if r['scene'] == sc]
        rv = [r['RRE'] for r in rr if r['RRE'] is not None]
        tv = [r['RTE'] for r in rr if r['RTE'] is not None]
        out['per_scene'][sc] = dict(
            n=len(rr), n_valid=len(rv), RR_mean=float(np.mean([r['RR'] for r in rr])),
            bad_count=int(sum(r['bad'] for r in rr)),
            RRE_mean=float(np.mean(rv)) if rv else None,
            RRE_med=float(np.median(rv)) if rv else None,
            RTE_mean=float(np.mean(tv)) if tv else None,
            RTE_med=float(np.median(tv)) if tv else None,
            RRE_lt5_count=int(sum(x < 5 for x in rv)),
            RRE_lt10_count=int(sum(x < 10 for x in rv)))
    return out


def _valid_sel(m):
    return m is not None and m.get('pose_valid') and m.get('RRE') is not None


def paired_wl(ma, mb, pred, ids):
    w = l = tie = 0
    for pid in ids:
        va = pred(ma.get(pid) or invalid_metric('missing'))
        vb = pred(mb.get(pid) or invalid_metric('missing'))
        if va and not vb: w += 1
        elif vb and not va: l += 1
        else: tie += 1
    return dict(W=w, L=l, tie=tie)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs-file', default='output/freereg_swapview/independent_pairs.json')
    ap.add_argument('--d4-candidates', default='output/freereg_swapview/tf_candidates_ind56.json')
    ap.add_argument('--high27-reference', default='output/freereg_swapview/rre_cluster_selection_ind56_v2.json')
    ap.add_argument('--prefix-dir', default='output/freereg_swapview')
    ap.add_argument('--out', default='output/freereg_swapview/representation_matrix_dev56_v1.json')
    ap.add_argument('--combos', default=None,
                    help='optional comma-separated combo names to analyze subset (default all six)')
    a = ap.parse_args()
    combos = COMBOS
    if a.combos:
        keep = set(x.strip() for x in a.combos.split(',') if x.strip())
        combos = [c for c in COMBOS if c[0] in keep]
        if not combos:
            raise SystemExit('no combos selected')
    man = load_manifest('7scenes')
    pf = json.load(open(ROOT / a.pairs_file))
    ids = [r['pair_id'] for r in pf['pairs']]
    if len(ids) != 56 or len(set(ids)) != 56:
        raise SystemExit(f'dev56 manifest contract violated: n={len(ids)} unique={len(set(ids))}')
    scenes = {p: man[p]['scene'] for p in ids}
    sc_counts = Counter(scenes.values())
    if len(sc_counts) != 7 or any(v != 8 for v in sc_counts.values()):
        raise SystemExit(f'dev56 scene composition contract violated: {dict(sc_counts)}')
    global_failures = []
    high27_ref = None
    hp = ROOT / a.high27_reference
    if not hp.is_file():
        global_failures.append('missing high27 reference: ' + str(hp))
    else:
        try:
            hd = json.load(open(hp))
            hid = (hd.get('high_rre') or {}).get('pair_ids') or []
            if len(hid) != 27 or len(set(hid)) != 27 or not set(hid).issubset(set(ids)):
                global_failures.append('invalid high27 reference pair_ids: need 27 unique dev56 ids')
            else:
                high27_ref = dict(pair_ids=list(hid), source_file=str(hp.relative_to(ROOT)),
                                  note='frozen plus_f1 high-RRE 27 subset; explanatory only')
        except Exception as e:
            global_failures.append('unreadable high27 reference: ' + repr(e))

    # ---- D4 fixed baseline contract ----
    d4_path = ROOT / a.d4_candidates
    d4d = _load_top(d4_path)
    d4m = d4d.get('meta') if isinstance(d4d.get('meta'), dict) else d4d
    if d4m.get('dataset') != '7scenes' or list(d4m.get('seeds', [])) != [0, 1] or \
            int(d4m.get('stage2_top', -1)) != 4 or int(d4m.get('n_cand_top', -1)) != 20:
        global_failures.append('D4 top meta config mismatch: ' + json.dumps(d4m, default=str)[:400])
    d4_rows = d4d.get('rows')
    if not isinstance(d4_rows, list):
        global_failures.append('D4 rows missing')
        d4_rows = []
    d4 = {}
    for r in d4_rows:
        pid = r.get('pair_id')
        if pid in d4:
            global_failures.append(f'D4 duplicate pair_id {pid}')
        d4[pid] = r
    if set(d4) != set(ids):
        global_failures.append(f'D4 pair set mismatch: {len(d4)} rows vs canonical 56')
    d4_contract = []
    for pid in ids:
        r = d4.get(pid)
        if not isinstance(r, dict) or r.get('error'):
            d4_contract.append((pid, 'd4_row_error_or_missing')); continue
        cs = r.get('candidates')
        if not isinstance(cs, list) or len(cs) != 13:
            d4_contract.append((pid, 'd4_n_candidates!=13')); continue
        if [c.get('rank') for c in cs] != list(range(13)):
            d4_contract.append((pid, 'd4_rank_order')); continue
        if not all(valid_T(c.get('T')) for c in cs):
            d4_contract.append((pid, 'd4_invalid_candidate_T')); continue
        if not valid_T(r.get('best_T')):
            d4_contract.append((pid, 'd4_invalid_best_T'))
    if d4_contract:
        global_failures.append(f'D4 per-pair contract failures: {d4_contract[:5]} (n={len(d4_contract)})')

    # ---- load and check representation combo files ----
    combo_data = {}
    data_summaries = {}
    for name, fn, srep, trep, proxy_contract, expected_proxy in combos:
        path = ROOT / a.prefix_dir / fn
        if not path.is_file():
            global_failures.append(f'missing combo file {name}: {path}')
            continue
        try:
            d = _load_top(path)
        except Exception as e:
            global_failures.append(f'unreadable combo file {name}: {e}')
            continue
        top_errs = _check_top_meta(d, '7scenes', srep, trep, proxy_contract)
        if top_errs:
            global_failures.append(f'{name} top meta failure: {top_errs}')
        rows = d.get('rows')
        if not isinstance(rows, list):
            global_failures.append(f'{name} rows missing')
            continue
        byid = {}
        extras = []
        for r in rows:
            pid = r.get('pair_id') if isinstance(r, dict) else None
            if pid in byid:
                global_failures.append(f'{name} duplicate pair_id {pid}')
            byid[pid] = r
            if pid not in scenes:
                extras.append(pid)
        if extras:
            global_failures.append(f'{name} extra pair ids not in canonical dev56: {extras[:5]}')
        contract = {}
        for pid in ids:
            row = byid.get(pid)
            if row is None:
                contract[pid] = ['missing_row']
            else:
                errs = _row_contract(pid, row, srep, trep, proxy_contract, expected_proxy)
                # map above intentionally expects data_meta; row meta check helper handles
                if errs:
                    contract[pid] = errs
        combo_data[name] = (byid, contract)
        top = d.get('meta', {})
        secs = [float(byid[p].get('sec', np.nan)) for p in ids if p in byid and isinstance(byid[p], dict)]
        preps = [float(byid[p].get('sec_prep', np.nan)) for p in ids if p in byid and isinstance(byid[p], dict)]
        priors = [float(byid[p].get('sec_prior', np.nan)) for p in ids if p in byid and isinstance(byid[p], dict)]
        ok_secs = [x for x in secs if np.isfinite(x)]
        ok_preps = [x for x in preps if np.isfinite(x)]
        ok_priors = [x for x in priors if np.isfinite(x)]
        data_summaries[name] = dict(
            file=str(path.relative_to(ROOT)), source_rep=srep, target_rep=trep,
            source_proxy_contract=proxy_contract, expected_proxy_source_rep=expected_proxy,
            n_rows=len(rows), n_pair_contract_failures=sum(bool(v) for v in contract.values()),
            pair_contract_failures=[(p, v) for p, v in contract.items() if v][:10],
            jobs=top.get('jobs'), environment=top.get('environment'),
            rng_mode=top.get('rng_mode'),
            sec_mean=float(np.mean(ok_secs)) if ok_secs else None,
            sec_median=float(np.median(ok_secs)) if ok_secs else None,
            sec_prep_mean=float(np.mean(ok_preps)) if ok_preps else None,
            sec_prior_mean=float(np.mean(ok_priors)) if ok_priors else None)
    if global_failures:
        out = dict(meta=dict(result='BLOCKED_CONFIGURATION_FAILURE',
                             pairs_file=a.pairs_file, n=56,
                             global_failures=global_failures,
                             combo_summaries=data_summaries),
                   rows=[])
        outp = ROOT / a.out; outp.parent.mkdir(parents=True, exist_ok=True)
        json.dump(out, open(outp, 'w'), indent=1)
        print('BLOCKED_CONFIGURATION_FAILURE')
        print(json.dumps(global_failures, indent=1))
        raise SystemExit(2)

    # ---- phase 1: selection only (no GT) ----
    selections = {c[0]: {} for c in combos}
    selection_secs = {c[0]: [] for c in combos}
    for name, *_ in combos:
        byid, contract = combo_data[name]
        for pid in ids:
            if contract.get(pid):
                selections[name][pid] = dict(ok=False, error='contract_failure',
                                             contract_errors=contract[pid])
                continue
            d4Ts = [np.asarray(c['T'], float) for c in d4[pid]['candidates']]
            spTs = [np.asarray(c['T'], float) for c in byid[pid]['candidates']]
            Ts = d4Ts + spTs
            if len(d4Ts) != 13 or not (1 <= len(spTs) <= 13):
                selections[name][pid] = dict(ok=False, error='pool_len_invalid')
                continue
            t_s = time.perf_counter()
            try:
                score, ang = rotation_cluster_scores(Ts, CLUSTER_SIGMA)
            except Exception as e:
                selections[name][pid] = dict(ok=False, error='selection_exception:' + repr(e))
                continue
            selection_secs[name].append(float(time.perf_counter() - t_s))
            sc = np.asarray(score, float)
            finite = np.isfinite(sc)
            if not finite.any():
                selections[name][pid] = dict(ok=False, error='no_finite_selection_score')
                continue
            sc_safe = np.where(finite, sc, -np.inf)
            bi = int(np.argmax(sc_safe))
            selections[name][pid] = dict(
                ok=True, error=None, pool_index=bi,
                source=('d4' if bi < 13 else 'struct'),
                source_index=(int(bi) if bi < 13 else int(bi - 13)),
                pool_underfill=bool(len(spTs) < 13),
                n_d4_candidates=int(len(d4Ts)), n_sp_candidates=int(len(spTs)),
                T=np.asarray(Ts[bi], float).tolist(),
                candidate_scores=[float(x) if np.isfinite(x) else None for x in sc],
                candidate_finite=[bool(x) for x in finite],
                n_valid_candidates=int(len(Ts)))

    # ---- phase 2: GT offline evaluation with per-pair isolation ----
    metrics = {name: {} for name, *_ in combos}
    oracle = {name: {} for name, *_ in combos}
    d4_baseline_metrics = {}
    eval_errors = []
    rows_out = []
    for pid in ids:
        row = man[pid]
        out = dict(pair_id=pid, scene=row['scene'], combos={})
        try:
            Q = np.load(paths('7scenes', row)['target_cloud']).astype(np.float64)
            if Q.ndim != 2 or Q.shape[1] != 3 or len(Q) == 0 or not np.isfinite(Q).all():
                raise ValueError('invalid target point cloud for evaluation')
            T_c2i = np.linalg.inv(T_gt_s2t(row))
            S = _S4(Q)
        except Exception as e:
            err = 'gt_input_exception:' + repr(e)
            eval_errors.append((pid, err))
            for name, *_ in combos:
                metrics[name][pid] = invalid_metric(err)
                oracle[name][pid] = None
                sel = selections[name][pid]
                ce = combo_data[name][1].get(pid, [])
                out['combos'][name] = dict(
                    contract_ok=(pid not in combo_data[name][1]),
                    contract_errors=ce, selection=dict(sel),
                    oracle=dict(ok=False, n_valid_candidates=None, error=err),
                    metric=invalid_metric(err))
            d4_baseline_metrics[pid] = invalid_metric(err)
            out['d4_d5_baseline'] = invalid_metric(err)
            rows_out.append(out)
            continue
        # D4/D5 baseline: frozen best_T (D5 top1)
        try:
            mb = eval_ours_pair(np.asarray(d4[pid]['best_T'], float), T_c2i, Q)
            if not valid_metric(mb):
                mb = invalid_metric('non_finite_or_malformed_baseline_metric')
        except Exception as e:
            mb = invalid_metric('baseline_eval_exception:' + repr(e)); eval_errors.append((pid, mb['error']))
        d4_baseline_metrics[pid] = mb
        out['d4_d5_baseline'] = mb
        for name, *_ in combos:
            byid, contract = combo_data[name]
            sel = selections[name][pid]
            rec = dict(contract_ok=pid not in contract, contract_errors=contract.get(pid, []),
                       selection=dict(sel))
            # oracle over valid candidate transforms; record n_valid; only if full 26 contract ok
            try:
                allT = []
                if pid in d4:
                    allT += [np.asarray(c['T'], float) for c in d4[pid].get('candidates', [])]
                if pid in byid:
                    allT += [np.asarray(c['T'], float) for c in byid[pid].get('candidates', [])]
                validTs = [T for T in allT if valid_T(T)]
                if pid not in contract and len(allT) >= 25 and len(validTs) == len(allT):
                    cm = _cand_metrics(np.asarray(validTs, float), T_c2i, S)
                    rec['oracle'] = dict(
                        ok=True, n_valid_candidates=int(len(validTs)),
                        min_RRE=float(np.min(cm['RRE'])),
                        has_lt5=bool((cm['RRE'] < 5).any()),
                        has_lt10=bool((cm['RRE'] < 10).any()))
                    oracle[name][pid] = rec['oracle']
                else:
                    rec['oracle'] = dict(ok=False, n_valid_candidates=int(len(validTs)))
                    oracle[name][pid] = None
            except Exception as e:
                rec['oracle'] = dict(ok=False, n_valid_candidates=None,
                                     error='oracle_exception:' + repr(e))
                oracle[name][pid] = None
            # metric only if selection ok; otherwise invalid
            if not sel.get('ok'):
                m = invalid_metric('selection_error:' + str(sel.get('error')))
            else:
                try:
                    m = eval_ours_pair(np.asarray(sel['T'], float), T_c2i, Q)
                    if not valid_metric(m):
                        m = invalid_metric('non_finite_or_malformed_metric')
                except Exception as e:
                    m = invalid_metric('metric_eval_exception:' + repr(e))
                    eval_errors.append((pid, name + ':' + repr(e)))
            metrics[name][pid] = m
            rec['metric'] = m
            out['combos'][name] = rec
        rows_out.append(out)

    # ---- summaries & evidence ----
    summary = {name: summarize(metrics[name], ids, scenes) for name, *_ in combos}
    summary['tf_global_v2_d5_top1'] = summarize(d4_baseline_metrics, ids, scenes)
    for name, *_ in combos:
        sel = selections[name]
        summary[name]['n_selection_ok'] = int(sum(bool(s.get('ok')) for s in sel.values()))
        summary[name]['n_selection_errors'] = len(ids) - summary[name]['n_selection_ok']
        summary[name]['n_pair_contract_failures'] = sum(bool(v) for v in combo_data[name][1].values())
        summary[name]['n_metric_errors'] = int(sum((metrics[name][p].get('error') is not None) for p in ids))
        summary[name]['selection_sources'] = dict(Counter(
            s.get('source') for s in sel.values() if s.get('ok')))
        under = [p for p in ids if sel.get(p, {}).get('ok') and sel[p].get('pool_underfill')]
        summary[name]['n_pool_underfills'] = len(under)
        summary[name]['pool_underfill_pair_ids'] = under
        summary[name]['n_candidates_min'] = min(
            (len(combo_data[name][0][p].get('candidates', [])) for p in ids), default=None)
    oracle_sum = {}
    for name, *_ in combos:
        vals = [oracle[name][p] for p in ids if oracle[name].get(p) and oracle[name][p].get('ok')]
        oracle_sum[name] = dict(
            n_pairs_with_oracle=len(vals),
            n_valid_candidates_min=min([v['n_valid_candidates'] for v in vals]) if vals else None,
            n_valid_candidates_max=max([v['n_valid_candidates'] for v in vals]) if vals else None,
            mean_min_RRE_pooled=float(np.mean([v['min_RRE'] for v in vals])) if vals else None,
            median_min_RRE_pooled=float(np.median([v['min_RRE'] for v in vals])) if vals else None,
            n_lt5=int(sum(v['has_lt5'] for v in vals)),
            n_lt10=int(sum(v['has_lt10'] for v in vals)))
    comparisons = {}
    for name, *_ in combos:
        if name != BASE_NAME and BASE_NAME in metrics:
            comparisons[f'{name}_vs_{BASE_NAME}'] = dict(
                RRE_lt5=paired_wl(metrics[name], metrics[BASE_NAME],
                                  lambda m: m.get('RRE') is not None and m['RRE'] < 5, ids),
                RRE_lt10=paired_wl(metrics[name], metrics[BASE_NAME],
                                   lambda m: m.get('RRE') is not None and m['RRE'] < 10, ids),
                RR=paired_wl(metrics[name], metrics[BASE_NAME],
                             lambda m: int(m.get('RR', 0)) == 1, ids))
        comparisons[f'{name}_vs_tf_global_v2_d5_top1'] = dict(
            RRE_lt5=paired_wl(metrics[name], d4_baseline_metrics,
                              lambda m: m.get('RRE') is not None and m['RRE'] < 5, ids),
            RRE_lt10=paired_wl(metrics[name], d4_baseline_metrics,
                               lambda m: m.get('RRE') is not None and m['RRE'] < 10, ids),
            RR=paired_wl(metrics[name], d4_baseline_metrics,
                         lambda m: int(m.get('RR', 0)) == 1, ids))
    # frozen high27 explanatory subset (validated upfront, 27 unique canonical IDs)
    high27 = None
    if high27_ref is not None:
        hid = high27_ref['pair_ids']
        high27 = dict(high27_ref)
        for name in [*[c[0] for c in combos], 'tf_global_v2_d5_top1']:
            mm = d4_baseline_metrics if name == 'tf_global_v2_d5_top1' else metrics[name]
            vals = [mm[p] for p in hid]
            rr = [float(m['RRE']) for m in vals
                  if m.get('pose_valid') and m.get('RRE') is not None]
            high27[name] = dict(
                n=len(hid), n_valid=len(rr),
                RRE_mean_pooled=float(np.mean(rr)) if rr else None,
                RRE_med_pooled=float(np.median(rr)) if rr else None,
                RRE_lt5_count=int(sum(x < 5 for x in rr)),
                RRE_lt10_count=int(sum(x < 10 for x in rr)),
                RR_count=int(sum(int(m.get('RR', 0)) for m in vals)))
    timing = {}
    for name, *_ in combos:
        timing[name] = dict(
            jobs=data_summaries[name].get('jobs'),
            sec_mean=data_summaries[name].get('sec_mean'),
            sec_median=data_summaries[name].get('sec_median'),
            sec_prep_mean=data_summaries[name].get('sec_prep_mean'),
            sec_prior_mean=data_summaries[name].get('sec_prior_mean'),
            selection_sec_mean=float(np.mean(selection_secs[name])) if selection_secs[name] else None,
            note='archival per-pair proposal sec from runner (prep+prior, concurrent jobs); not end-to-end FPS')
    baseline_ok = all(valid_metric(d4_baseline_metrics.get(p)) for p in ids)
    oracle_ok = all(oracle_sum[name]['n_pairs_with_oracle'] == 56 and
                    oracle_sum[name]['n_valid_candidates_min'] is not None and
                    oracle_sum[name]['n_valid_candidates_min'] >= 25 and
                    oracle_sum[name]['n_valid_candidates_max'] <= 26
                    for name, *_ in combos)
    complete = all(summary[name]['n_metric_errors'] == 0 and
                   summary[name]['n_selection_errors'] == 0 and
                   summary[name]['n_pair_contract_failures'] == 0
                   for name, *_ in combos) and len(eval_errors) == 0 and \
        baseline_ok and oracle_ok and high27_ref is not None
    out = dict(
        meta=dict(pairs_file=a.pairs_file, d4_candidates=a.d4_candidates,
                  n=56, scenes=dict(sc_counts), evaluation_complete=bool(complete),
                  n_eval_errors=len(eval_errors),
                  source_pair_manifest=ids,
                  selector='rot_cluster10 sigma=10deg; D4 13 + SP 13 = 26 slots, all valid required',
                  representation_system=REP_SYSTEM_VERSION,
                  combos=[dict(name=c[0], file=c[1], source_rep=c[2], target_rep=c[3],
                               source_proxy_contract=c[4]) for c in combos],
                  high27=high27, timing=timing,
                  validation=dict(global_failures=global_failures,
                                  d4_contract_failures=d4_contract,
                                  combo_summaries=data_summaries),
                  note='dev56 representation matrix; GT offline only; no GT in selection; all pairs fixed denominator'),
        summary=summary, oracle=oracle_sum, comparisons=comparisons, rows=rows_out)
    outp = ROOT / a.out; outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(outp, 'w'), indent=1, allow_nan=False)
    def _slim(v):
        keys = ('RR_macro','bad_total','RRE_mean_macro','RRE_med_macro',
                'RRE_lt5_count','RRE_lt10_count','n_valid','n_metric_errors',
                'n_selection_errors','n_pair_contract_failures',
                'n_pool_underfills','n_candidates_min')
        return {kk: v[kk] for kk in keys if kk in v}
    print(json.dumps(dict(evaluation_complete=bool(complete),
                          n_eval_errors=len(eval_errors),
                          baseline_ok=baseline_ok, oracle_ok=oracle_ok,
                          summary={k: _slim(v) for k, v in summary.items()},
                          oracle=oracle_sum,
                          high27={k: {kk: v[kk] for kk in ('RRE_mean_pooled','RRE_lt5_count','RRE_lt10_count')}
                                  for k, v in (high27 or {}).items() if isinstance(v, dict)},
                          timing=timing), indent=1))
    print('saved', outp)
    raise SystemExit(0 if complete else 3)

if __name__ == '__main__':
    main()
