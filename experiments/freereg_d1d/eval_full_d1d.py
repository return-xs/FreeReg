"""Evaluate D1-D fixed-budget multi-channel proposals + multi-evidence selector.

Phase 1 (selection): selection workers receive ONLY sanitized inference
rows (image_file/cloud_file/target_cloud/intrinsics); parent parses manifest
for pair-id/scene bookkeeping and parses no GT in workers. Build old/new
fixed-budget banks from frozen GT-free proposal files (anchor, D4, SP
dense_grid+raw), compute D5-only branches first (isolated), then five
continuous evidence channels and all D5/D1A/multi-evidence selections. Any
feature failure fails only the feature branches; D5-only branches remain
independently available. Baseline compare and historical reference files are
loaded only after all Phase-1 workers finish; GT is read only in Phase 2.

Phase 2 (offline isolated): unified AGENTS.md v2 protocol with fixed manifest
denominator, baseline protocol cross-check, historical D5-all27 parity,
historical D1-A old-bank parity, bank membership checks, valid-pose protection
and common-valid sensitivity. Raw FreeReg summary is read from the approved
baseline compare JSON and used only offline for acceptance checks.
"""
from __future__ import annotations
import argparse, hashlib, json, math, os, sys, time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
import numpy as np

ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_swapview.swapview_common import load_manifest, paths, T_gt_s2t
from experiments.freereg_swapview.structure_representations import (
    environment_fingerprint, REP_SYSTEM_VERSION,
)
from experiments.freereg_swapview.d1d3_core import D1D3_IMPL
from experiments.freereg_swapview.anchor_d5_selector import (
    D5_SCORER_VERSION, D5_OBJ_SEL, D5_OBJ_SEARCH, D5_SEARCH_WEIGHT,
    D5_SG, D5_ST, make_d5_objectives, score_candidates_d5,
)
from experiments.freereg_swapview.d1a_rotation_selector import (
    D1A_SCORER_VERSION, KERNEL_KAPPAS, LAMBDA_ROT, NORMAL_SUBSAMPLE,
    SUBSAMPLE_SEED, ZSCORE_STD_EPS, WEIGHT_CANCEL_EPS,
    load_rotation_normals, rotation_evidence_scores,
)
from experiments.freereg_d1d.d1d_multievidence_selector import (
    D1D_SCORER_VERSION, D1D_PROPOSAL_SLOTS, D1D_DEDUP_ATOL, D1D_WEIGHTS,
    D1D_CHANNEL_ORDER, D1D_ZSCORE_STD_EPS, D1D_NN_SUBSAMPLE, D1D_NN_SEED,
    D1D_SOURCE_REP, D1D_TARGET_REP,
    build_fixed_budget_bank, score_d5_branches_d1d,
    score_candidates_d1d, zscore_candidates, combine_multievidence,
)
from experiments.freereg_swapview.eval_full_representation_compare import (
    VARIANT_SPECS, check_d4, check_rep_meta_top, check_rep_row, load_rows,
    invalid_metric, valid_metric, summarize, wl,
)
from experiments.freereg_coarsepose.eval_agreement_v2 import eval_ours_pair, valid_T
from experiments.freereg_swapview.analyze_global_trajectory import _S4, _cand_metrics

FIXED_VARIANT = 'dense_grid+raw'
MIN_SP_SLOTS = 10
MIN_D4_SLOTS = 13
MAX_D4_SLOTS = 13
EXPECTED_REP_SYSTEM = 'structure_representations_v2'
EXPECTED_D1D3_IMPL = 'd1d3_core.local_features+plane_mixture+continuous_edge_field_v1'
EXPECTED_D1A_VERSION = 'd1a_multiscale_normal_zadd_v1_20261220'
EXPECTED_D5_VERSION = 'anchor_d5_common_tfglobal_v2_v2'
EXPECTED_D1D_VERSION = 'd1d_fixedbudget_multievidence_v2_20261220'
BRANCHES = ('old_d5', 'old_d1a', 'old_multiev',
            'new_d5', 'new_d1a', 'new_multiev', 'all27_d5')
MAIN_BRANCH = 'new_multiev'

APPROVED_INPUTS = {
    '7scenes_full': dict(dataset='7scenes', n=2629, smoke=False, files={
        'pairs_file': ('output/freereg_coarsepose/manifests/7scenes_test_matchable_overlap50.json',
                       '70e33ed1608ab0aacf756a2212cbb32b04c16c0cd8776c2df6f2fc78b1cdee1e'),
        'sp_candidates': ('output/freereg_swapview/structural_full_7s_rep_dense_grid_raw.json',
                          '5324ab7e97dcdd16b3492d1f6522e887309e3bf586f85a2b60b2c19dbbe9617b'),
        'd4_candidates': ('output/freereg_swapview/tf_candidates_7s_full.json',
                          '83e61e4817f10ebcd4d2edc7ee0cf39f3ee448ebba6146c7aacfbe5accfb7a79'),
        'anchor_file': ('output/freereg_coarsepose/7scenes/TF_GLOBAL_CONF_ADAP_V2.json',
                        '43e8a1d37f6cef5785d77f72fed6498d09ee52373d7db8ad60da87db7d15228b'),
        'baseline_compare_json': ('output/freereg_coarsepose/7scenes/compare_7scenes_test_overlap50_agreement_v2_conf_adap_v2.json',
                                  '5a2eeb2d4006563ef3de0591fbec1e20e3854c04a92f3052723a9e16c0687502'),
        'reference_anchor_d5_json': ('output/freereg_swapview/full_eval_anchor_d5_7s_anchor_d4_sp.json',
                                     '9707407b7fecb3a5633c54c75278fc4879390441b9c51281e77ebb0682e523dd'),
        'reference_d1a_json': ('output/freereg_swapview/full_eval_d1a_rotation_7s.json',
                               'ee1a5eb8338b7b2ce9429336839608930e0a2bc59802c82c05ecb340b05fe3ba'),
    }),
}

_G = {}


def _sha256_file(path):
    h = hashlib.sha256(); n = 0
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk); n += len(chunk)
    return dict(sha256=h.hexdigest(), bytes=int(n), path=str(path))


def _is_num(x):
    try:
        return x is not None and math.isfinite(float(x))
    except Exception:
        return False


def _ge(a, b, eps=1e-12):
    return bool(_is_num(a) and _is_num(b) and float(a) >= float(b) - eps)


def _le(a, b, eps=1e-12):
    return bool(_is_num(a) and _is_num(b) and float(a) <= float(b) + eps)


def _delta(a, b):
    if not (_is_num(a) and _is_num(b)):
        return None
    return float(a) - float(b)


def _sanitized_row(row, dataset):
    keys = ['image_file', 'cloud_file', 'target_cloud']
    if dataset != '7scenes':
        keys += ['intrinsics']
    return {k: row[k] for k in keys if k in row}


def _init_worker(dataset, anchor_file, d4_file, sp_file, sanitized_rows):
    _G['dataset'] = dataset
    # Phase-1 workers receive ONLY sanitized inference rows (no GT poses/depth).
    _G['man'] = sanitized_rows
    _G['anchor_rows'], _ = load_rows(anchor_file, 'anchor')
    _G['d4_rows'], _ = load_rows(d4_file, 'd4')
    _G['sp_rows'], _ = load_rows(sp_file, 'sp')


def _verify_selection_membership(selection, bank):
    """Worker-side check that every branch selected T is an original bank pose."""
    if not isinstance(selection, dict) or not isinstance(bank, dict):
        return False, 'missing_selection_or_bank'
    all_Ts = bank['all_Ts']
    role_to_pool = {bank['all_roles'][i]: i for i in range(len(all_Ts))}
    branches = selection.get('branches') or {}
    if not isinstance(branches, dict) or not branches:
        return False, 'missing_branches'
    for name, br in branches.items():
        if not isinstance(br, dict) or br.get('T') is None:
            return False, f'{name}:missing_T'
        try:
            T = np.asarray(br['T'], dtype=np.float64)
        except Exception:
            return False, f'{name}:bad_T'
        if name == 'all27_d5':
            idx = int(br.get('selected_index', -1))
            if not (0 <= idx < len(all_Ts)) or not np.allclose(T, all_Ts[idx], atol=1e-9, rtol=0):
                return False, f'{name}:membership_mismatch'
        else:
            role = br.get('role')
            if role not in role_to_pool:
                return False, f'{name}:unknown_role'
            if not np.allclose(T, all_Ts[role_to_pool[role]], atol=1e-9, rtol=0):
                return False, f'{name}:membership_mismatch'
    return True, None


def _partial_selection_from_d5(d5_stage, error):
    bank = d5_stage['bank']
    branches = d5_stage['branches']
    return dict(
        ok=False, error=str(error), scorer_version=D1D_SCORER_VERSION,
        bank_pool_indices=[int(i) for i in bank['bank_pool_indices']],
        candidate_roles=bank['roles'], candidate_sources=bank['sources'],
        candidate_ranks=[int(x) for x in bank['ranks']],
        n_candidates=len(bank['bank_pool_indices']),
        n_generated_proposals=int(bank['n_generated_proposals']),
        n_retained_proposals=int(bank['n_retained_proposals']),
        underfill=bool(bank['underfill']),
        duplicate_skipped=bank['duplicate_skipped'],
        unretained=bank['unretained'],
        all_roles=bank['all_roles'], all_sources=bank['all_sources'],
        all_ranks=bank['all_ranks'],
        d5_all27_scores=[float(x) for x in d5_stage['d5_scores']],
        d5_all27_selected_index=int(branches['all27_d5']['selected_index']),
        d5_all27_selected_role=branches['all27_d5']['pool_role'],
        d5_all27_selected_source=branches['all27_d5']['pool_source'],
        d5_all27_selected_rank=int(branches['all27_d5']['pool_rank']),
        d5_all27_T=branches['all27_d5']['T'],
        branches={k: {kk: vv for kk, vv in v.items()
                      if kk in ('T', 'bank_index', 'pool_index', 'score', 'role',
                                'source', 'rank', 'selected_index', 'pool_role',
                                'pool_source', 'pool_rank', 'bank_roles',
                                'bank_sources', 'bank_ranks', 'bank_pool_indices',
                                'n_candidates', 'combined_scores', 'z_scores')}
                  for k, v in branches.items()},
        feature_stage_ok=False, feature_stage_error=str(error),
    )


def _one_pair(pid):
    """Phase-1 GT-free selection. D5 stage is isolated from feature stage."""
    t0 = time.perf_counter()
    timing = {}
    rec = dict(pair_id=pid, ok_d5=False, d5_error=None, d5_branches=None,
               ok_d1d=False, d1d_error=None, feature_ok=False,
               feature_error=None, selection=None, sel_sec=0.0, timing={},
               n_sp_candidates=0, n_d4_candidates=0, bank_consistency_ok=False,
               bank_consistency_error=None)
    ds = _G['dataset']; row = _G['man'][pid]
    try:
        ar = _G['anchor_rows'].get(pid)
        if ar is None or ar.get('error') or ar.get('T') is None:
            raise ValueError('missing/error anchor candidate')
        T_anchor = np.asarray(ar['T'], dtype=np.float64)
        if not valid_T(T_anchor):
            raise ValueError('invalid anchor SE(3)')
        d4r = _G['d4_rows'].get(pid)
        if not isinstance(d4r, dict) or not isinstance(d4r.get('candidates'), list):
            raise ValueError('missing/malformed D4 candidate row')
        sp_row = _G['sp_rows'].get(pid)
        if not isinstance(sp_row, dict) or not isinstance(sp_row.get('candidates'), list):
            raise ValueError('missing/malformed SP candidate row')
        d4_Ts = [np.asarray(c['T'], dtype=np.float64) for c in d4r['candidates']]
        sp_Ts = [np.asarray(c['T'], dtype=np.float64) for c in sp_row['candidates']]
        rec['n_d4_candidates'] = len(d4_Ts)
        rec['n_sp_candidates'] = len(sp_Ts)
        # worker row is already sanitized at init; keep sanitized copy for selector
        srow = _sanitized_row(row, ds)
        d5_stage = score_d5_branches_d1d(
            T_anchor, d4_Ts, sp_Ts, ds, srow, timing=timing)
        rec['ok_d5'] = True
        rec['d5_selection'] = dict(
            ok=True, error=None, scorer_version=D5_SCORER_VERSION,
            n_candidates=len(d5_stage['d5_res']['candidate_scores']),
            candidate_scores=d5_stage['d5_res']['candidate_scores'],
            selected_index=d5_stage['d5_res']['selected_index'],
            selected_role=d5_stage['d5_res']['selected_role'],
            selected_source=d5_stage['d5_res']['selected_source'],
            selected_rank=d5_stage['d5_res']['selected_rank'],
            T=d5_stage['d5_res']['T'],
            candidate_roles=d5_stage['bank']['all_roles'],
            candidate_sources=d5_stage['bank']['all_sources'],
            candidate_ranks=[int(x) for x in d5_stage['bank']['all_ranks']],
            include_anchor=True, include_d4=True, include_sp=True,
        )
        # D5-only branch selections (old/new/all27) retained even if features fail
        rec['d5_branches'] = {k: dict(v) for k, v in d5_stage['branches'].items()}
    except Exception as e:
        rec['d5_error'] = 'd5_stage_exception:' + repr(e)
        rec['timing'] = dict(timing)
        rec['sel_sec'] = float(time.perf_counter() - t0)
        return rec

    try:
        res = score_candidates_d1d(
            T_anchor, d4_Ts, sp_Ts, ds, srow, d5_stage=d5_stage, timing=timing)
        rec['feature_ok'] = True
        rec['ok_d1d'] = True
        rec['selection'] = res
        ok_m, err_m = _verify_selection_membership(res, d5_stage['bank'])
        rec['bank_consistency_ok'] = bool(ok_m)
        rec['bank_consistency_error'] = err_m
    except Exception as e:
        rec['feature_error'] = 'feature_stage_exception:' + repr(e)
        rec['d1d_error'] = rec['feature_error']
        part = _partial_selection_from_d5(d5_stage, rec['feature_error'])
        part['timing'] = dict(timing)
        rec['selection'] = part
        ok_m, err_m = _verify_selection_membership(part, d5_stage['bank'])
        rec['bank_consistency_ok'] = bool(ok_m)
        rec['bank_consistency_error'] = err_m
    rec['timing'] = dict(timing)
    rec['sel_sec'] = float(time.perf_counter() - t0)
    return rec


def _proto_problems(ref, bm):
    probs = []
    if not isinstance(ref, dict):
        return ['missing ref ours']
    for key in ('RR', 'pose_valid', 'bad_pose', 'RRE', 'RTE', 'rmse'):
        if key not in ref:
            probs.append('missing_ref_' + key)
    if probs:
        return probs
    for key in ('RR', 'pose_valid', 'bad_pose'):
        if ref.get(key) is None or bm.get(key) is None or bool(ref[key]) != bool(bm[key]):
            probs.append(f'{key}_mismatch')
    for key in ('RRE', 'RTE', 'rmse'):
        rv, mv = ref.get(key), bm.get(key)
        if (rv is None) != (mv is None):
            probs.append(f'{key}_null_asymmetry')
        elif rv is not None:
            try:
                if not (np.isfinite(float(rv)) and np.isfinite(float(mv))) or abs(float(rv) - float(mv)) > 1e-6:
                    probs.append(f'{key}_value_mismatch')
            except Exception:
                probs.append(f'{key}_non_numeric')
    return probs


def _metric_eval(T, T_c2i, Q, label, eval_errors, pid):
    try:
        T = np.asarray(T, dtype=np.float64)
        if not valid_T(T):
            raise ValueError('invalid SE(3) T')
        m = eval_ours_pair(T, T_c2i, Q)
        if not valid_metric(m):
            raise ValueError('nonfinite/invalid metric')
        return m
    except Exception as e:
        eval_errors.append((pid, label + ':' + repr(e)))
        return invalid_metric(label + '_eval_exception:' + repr(e))


def _check_metric_equal(a, b, abs_tol=1e-8):
    if a is None and b is None:
        return True
    if not (isinstance(a, dict) and isinstance(b, dict)):
        return False
    for k in ('RR', 'pose_valid', 'bad_pose'):
        if a.get(k) is None or b.get(k) is None:
            if a.get(k) is not b.get(k):
                return False
        elif bool(a.get(k)) != bool(b.get(k)):
            return False
    for k in ('RRE', 'RTE', 'rmse'):
        av, bv = a.get(k), b.get(k)
        if (av is None) != (bv is None):
            return False
        if av is not None:
            if not (_is_num(av) and _is_num(bv)) or abs(float(av) - float(bv)) > abs_tol:
                return False
    return True


def _load_ref_d5(path):
    d = json.load(open(path))
    rows = d.get('rows') or d.get('records')
    if not isinstance(rows, list):
        raise ValueError('reference D5 JSON has no rows/records')
    out = {}
    for r in rows:
        pid = r.get('pair_id')
        if pid in out:
            raise ValueError('duplicate pair_id in reference D5')
        a = r.get('anchor_d5') or {}
        out[pid] = (a.get('selection'), a.get('metric'))
    return out


def _load_ref_d1a(path):
    d = json.load(open(path))
    rows = d.get('rows')
    if not isinstance(rows, list):
        raise ValueError('reference D1A JSON has no rows')
    out = {}
    for r in rows:
        pid = r.get('pair_id')
        if pid in out:
            raise ValueError('duplicate pair_id in reference D1A')
        sel = (r.get('selection') or {}).get('d1a_selection')
        met = (r.get('d1a_rotation') or {}).get('metric')
        out[pid] = (sel, met)
    return out, d.get('summary', {})


def _check_approved_inputs(scenario, a):
    spec = APPROVED_INPUTS[scenario]
    failures = []
    fingerprints = {}
    for key, (rel_path, expected_sha) in spec['files'].items():
        arg_val = getattr(a, key, None)
        if not arg_val:
            failures.append(f'missing {key} for approved scenario {scenario} (expected {rel_path})')
            continue
        p = ROOT / arg_val if not os.path.isabs(arg_val) else Path(arg_val)
        if not p.is_file():
            failures.append(f'{key} file missing: {arg_val}')
            continue
        fp = _sha256_file(p)
        fingerprints[key] = fp
        if fp['sha256'] != expected_sha:
            failures.append(f'{key} sha256 mismatch: {fp["sha256"]} != {expected_sha} ({rel_path})')
    return failures, fingerprints


def _check_versions():
    failures = []
    for label, got, exp in [
            ('D1D_SCORER_VERSION', D1D_SCORER_VERSION, EXPECTED_D1D_VERSION),
            ('D1A_SCORER_VERSION', D1A_SCORER_VERSION, EXPECTED_D1A_VERSION),
            ('D5_SCORER_VERSION', D5_SCORER_VERSION, EXPECTED_D5_VERSION),
            ('REP_SYSTEM_VERSION', REP_SYSTEM_VERSION, EXPECTED_REP_SYSTEM),
            ('D1D3_IMPL', D1D3_IMPL, EXPECTED_D1D3_IMPL)]:
        if got != exp:
            failures.append(f'{label}={got!r} != {exp!r}')
    return failures


def _build_sp_contract(ids, sp_rows, srep, trep, proxy, expected_proxy,
                       min_slots=MIN_SP_SLOTS):
    contract = {}
    for pid in ids:
        row = sp_rows.get(pid)
        errs = check_rep_row(row, srep, trep, proxy, expected_proxy) if pid in sp_rows else ['missing_row']
        if not errs and isinstance(row, dict) and isinstance(row.get('candidates'), list):
            if len(row['candidates']) < int(min_slots):
                errs = [f'sp_slots_below_min{int(min_slots)}']
        if errs:
            contract[pid] = errs
    return contract


def _build_d4_contract(ids, d4_rows):
    contract = {}
    for pid in ids:
        row = d4_rows.get(pid)
        if not isinstance(row, dict) or not isinstance(row.get('candidates'), list):
            contract[pid] = ['missing_or_malformed_d4_row']
            continue
        n = len(row['candidates'])
        if n < MIN_D4_SLOTS or n > MAX_D4_SLOTS:
            contract[pid] = [f'd4_slot_count_{n}_outside_[{MIN_D4_SLOTS},{MAX_D4_SLOTS}]']
    return contract


def _metric_checks_vs(summary_main, summary_ref, tag):
    return {
        f'{tag}.RR_nonweaker': _ge(summary_main.get('RR'), summary_ref.get('RR')),
        f'{tag}.RRE_mean_nonweaker': _le(summary_main.get('RRE_mean'), summary_ref.get('RRE_mean')),
        f'{tag}.RRE_median_nonweaker': _le(summary_main.get('RRE_median'), summary_ref.get('RRE_median')),
        f'{tag}.RTE_mean_nonweaker': _le(summary_main.get('RTE_mean'), summary_ref.get('RTE_mean')),
        f'{tag}.RTE_median_nonweaker': _le(summary_main.get('RTE_median'), summary_ref.get('RTE_median')),
        f'{tag}.bad_pose_rate_nonweaker': _le(summary_main.get('bad_pose_rate'), summary_ref.get('bad_pose_rate')),
        f'{tag}.bad_pose_total_nonweaker': _le(summary_main.get('bad_pose_total'), summary_ref.get('bad_pose_total')),
        f'{tag}.valid_pairs_nonreduced': bool(
            _is_num(summary_main.get('n_valid_pairs')) and _is_num(summary_ref.get('n_valid_pairs', summary_ref.get('n')))
            and int(summary_main['n_valid_pairs']) > 0
            and int(summary_main['n_valid_pairs']) >= int(summary_ref.get('n_valid_pairs', summary_ref.get('n')))),
    }


def _coverage_from_candidate_metrics(m):
    """Exact AGENTS v2 oracle coverage flags from per-candidate metric arrays."""
    rr = np.asarray(m.get('RR', []), dtype=float)
    rre = np.asarray(m.get('RRE', []), dtype=float)
    rte = np.asarray(m.get('RTE', []), dtype=float)
    if rr.size == 0:
        return dict(oracle_RR1=0, oracle_RRE_lt5=0, oracle_RTE_lt01=0,
                    oracle_both5=0, pool_n=0)
    if not (np.isfinite(rre).all() and np.isfinite(rte).all()):
        raise ValueError('nonfinite candidate coverage metrics')
    both = (rre < 5.0) & (rte < 0.1)
    return dict(
        oracle_RR1=int(rr.max() >= 1),
        oracle_RRE_lt5=int((rre < 5.0).any()),
        oracle_RTE_lt01=int((rte < 0.1).any()),
        oracle_both5=int(both.any()),
        pool_n=int(rr.size),
    )


def _aggregate_proposal_coverage(cov_rows, ids, scenes, raw_rr_scene_macro, raw_rr_pooled):
    """Scene-macro + pooled coverage for old/new fixed-budget banks + pass flag."""
    if not cov_rows:
        return dict(valid=False, error='no_coverage_rows')
    by_pid = {r['pair_id']: r for r in cov_rows if isinstance(r, dict) and r.get('pair_id')}
    missing = [p for p in ids if p not in by_pid]
    bad_rows = [p for p in ids if p in by_pid and (
        by_pid[p].get('error') or not isinstance(by_pid[p].get('old_bank_14'), dict)
        or not isinstance(by_pid[p].get('new_bank_14'), dict))]
    if missing or bad_rows:
        return dict(valid=False,
                    error=f'missing_coverage_rows:{len(missing)},bad_coverage_rows:{len(bad_rows)}',
                    missing_ids=missing[:20], bad_ids=bad_rows[:20])
    scene_names = sorted(set(scenes[p] for p in ids))
    out = dict(valid=True, n=len(ids), n_scenes=len(scene_names),
               raw_RR_scene_macro=raw_rr_scene_macro,
               raw_RR_pooled=raw_rr_pooled,
               raw_RR1_total=int(sum(by_pid[p].get('raw_RR', 0) for p in ids)),
               banks={}, new_minus_old={})
    for pool in ('old_bank_14', 'new_bank_14'):
        d = {}
        for key in ('oracle_RR1', 'oracle_RRE_lt5', 'oracle_RTE_lt01',
                    'oracle_both5', 'raw_RR_covered'):
            d[key + '_scene_macro'] = float(np.mean([
                np.mean([by_pid[p][pool][key] for p in ids
                         if scenes[p] == sc]) for sc in scene_names]))
            d[key + '_pooled'] = float(np.mean([
                by_pid[p][pool][key] for p in ids]))
            d[key + '_count'] = int(sum(by_pid[p][pool][key] for p in ids))
        d['pool_n_mean'] = float(np.mean([by_pid[p][pool]['pool_n'] for p in ids]))
        d['raw_RR1_total'] = out['raw_RR1_total']
        d['raw_RR1_uncovered'] = int(sum(
            1 for p in ids if by_pid[p].get('raw_RR', 0) == 1
            and by_pid[p][pool].get('raw_RR_covered', 0) == 0))
        out['banks'][pool] = d
    old, new = out['banks']['old_bank_14'], out['banks']['new_bank_14']
    out['new_minus_old'] = {}
    for key in ('oracle_RR1', 'oracle_RRE_lt5', 'oracle_RTE_lt01',
                'oracle_both5', 'raw_RR_covered'):
        for suffix in ('scene_macro', 'pooled', 'count'):
            k = key + '_' + suffix
            out['new_minus_old'][k] = float(new[k] - old[k])
    out['new_minus_old']['raw_RR1_uncovered_change'] = int(
        new['raw_RR1_uncovered'] - old['raw_RR1_uncovered'])
    gains_losses = {}
    for key in ('oracle_RR1', 'oracle_RRE_lt5', 'oracle_RTE_lt01',
                'oracle_both5', 'raw_RR_covered'):
        g = int(sum(1 for p in ids
                    if by_pid[p]['old_bank_14'][key] == 0
                    and by_pid[p]['new_bank_14'][key] == 1))
        l = int(sum(1 for p in ids
                    if by_pid[p]['old_bank_14'][key] == 1
                    and by_pid[p]['new_bank_14'][key] == 0))
        gains_losses[key] = dict(gain_0_to_1=g, loss_1_to_0=l, net=g - l)
    out['gains_losses'] = gains_losses
    dlt = out['new_minus_old']
    checks = dict(
        oracle_RR1_scene_macro_improved=bool(dlt['oracle_RR1_scene_macro'] > 1e-12),
        oracle_RRE_lt5_scene_macro_nonweaker=bool(dlt['oracle_RRE_lt5_scene_macro'] >= -1e-12),
        oracle_RTE_lt01_scene_macro_nonweaker=bool(dlt['oracle_RTE_lt01_scene_macro'] >= -1e-12),
        oracle_both5_scene_macro_nonweaker=bool(dlt['oracle_both5_scene_macro'] >= -1e-12),
        raw_RR_covered_count_improved=bool(dlt['raw_RR_covered_count'] > 0),
        raw_RR1_uncovered_not_worse=bool(dlt['raw_RR1_uncovered_change'] <= 0),
    )
    out['checks'] = checks
    out['proposal_contribution_pass'] = bool(all(checks.values()))
    return out


def _common_valid_block(main_metrics, ref_metrics, ids, scenes, ref_name):
    """Common-valid intersection sensitivity: summarize BOTH methods on same IDs."""
    common = [p for p in ids
              if valid_metric(main_metrics.get(p)) and valid_metric(ref_metrics.get(p))]
    sm = summarize(main_metrics, common, scenes) if common else {}
    sr = summarize(ref_metrics, common, scenes) if common else {}
    checks = {}
    if common:
        for k, fn, src in [
                ('RR_nonweaker', lambda a, b: _ge(a, b), 'RR'),
                ('RRE_mean_nonweaker', lambda a, b: _le(a, b), 'RRE_mean'),
                ('RRE_median_nonweaker', lambda a, b: _le(a, b), 'RRE_median'),
                ('RTE_mean_nonweaker', lambda a, b: _le(a, b), 'RTE_mean'),
                ('RTE_median_nonweaker', lambda a, b: _le(a, b), 'RTE_median'),
                ('bad_pose_rate_nonweaker', lambda a, b: _le(a, b), 'bad_pose_rate'),
                ('bad_pose_total_nonweaker', lambda a, b: _le(a, b), 'bad_pose_total')]:
            checks[k] = bool(fn(sm.get(src), sr.get(src)))
    else:
        for k in ('RR_nonweaker', 'RRE_mean_nonweaker', 'RRE_median_nonweaker',
                  'RTE_mean_nonweaker', 'RTE_median_nonweaker',
                  'bad_pose_rate_nonweaker', 'bad_pose_total_nonweaker'):
            checks[k] = False
    keys = ('n', 'n_valid_pairs', 'RR', 'RRE_mean', 'RRE_median',
            'RTE_mean', 'RTE_median', 'bad_pose_total', 'bad_pose_rate')
    return dict(
        reference=ref_name,
        n_ids=len(ids),
        n_main_valid=int(sum(1 for p in ids if valid_metric(main_metrics.get(p)))),
        n_reference_valid=int(sum(1 for p in ids if valid_metric(ref_metrics.get(p)))),
        n_common_valid=int(len(common)),
        common_equals_all=bool(len(common) == len(ids)),
        common_ids=common,
        main_common={k: sm.get(k) for k in keys} if sm else {},
        reference_common={k: sr.get(k) for k in keys} if sr else {},
        checks=checks,
        common_checks_passed=bool(bool(common) and all(checks.values())),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=['7scenes', 'scannet'])
    ap.add_argument('--pairs-file', required=True)
    ap.add_argument('--variant', default=FIXED_VARIANT)
    ap.add_argument('--sp-candidates', required=True)
    ap.add_argument('--d4-candidates', required=True)
    ap.add_argument('--anchor-file', required=True)
    ap.add_argument('--baseline-compare-json', required=True)
    ap.add_argument('--reference-anchor-d5-json', required=True)
    ap.add_argument('--reference-d1a-json', required=True)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--smoke-n', type=int, default=12)
    ap.add_argument('--jobs', type=int, default=48)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    global_failures = []
    if a.variant != FIXED_VARIANT:
        global_failures.append(f'frozen D1-D requires variant={FIXED_VARIANT!r}, got {a.variant!r}')
    full_mode = not a.smoke
    global_failures += _check_versions()

    pf = json.load(open(ROOT / a.pairs_file))
    all_ids = [r['pair_id'] for r in pf['pairs']]
    if len(all_ids) != len(set(all_ids)):
        global_failures.append('duplicate manifest pair ids')
    scenario = None
    for sc, spec in APPROVED_INPUTS.items():
        if spec['dataset'] == a.dataset and spec['n'] == len(all_ids):
            scenario = sc
            break
    spec = APPROVED_INPUTS.get(scenario, {}) if scenario else {}
    if scenario is None:
        global_failures.append(f'not an approved frozen input scenario (dataset={a.dataset}, n={len(all_ids)})')
        failure_fp = {}
    else:
        f, failure_fp = _check_approved_inputs(scenario, a)
        global_failures += f
    if global_failures:
        outp = ROOT / a.out
        outp.parent.mkdir(parents=True, exist_ok=True)
        json.dump(dict(meta=dict(result='BLOCKED_CONFIGURATION_FAILURE',
                                 global_failures=global_failures,
                                 approved_input_fingerprints=failure_fp,
                                 code_versions=dict(D1D_SCORER_VERSION=D1D_SCORER_VERSION,
                                                    D1A_SCORER_VERSION=D1A_SCORER_VERSION,
                                                    D5_SCORER_VERSION=D5_SCORER_VERSION)),
                       rows=[]), open(outp, 'w'), indent=1)
        print('BLOCKED', json.dumps(global_failures, indent=1))
        raise SystemExit(2)

    ids = all_ids if full_mode else all_ids[:max(1, int(a.smoke_n))]
    srep, trep, proxy, expected_proxy = VARIANT_SPECS[FIXED_VARIANT]
    man = {p['pair_id']: p for p in pf['pairs']}
    scenes = {p: man[p]['scene'] for p in ids}
    approved_fp = failure_fp

    # SP contract
    sp_rows, sp_top = load_rows(a.sp_candidates, 'sp candidates')
    te = check_rep_meta_top(sp_top, a.dataset, srep, trep, proxy, all_ids)
    if te:
        global_failures += ['sp: ' + x for x in te]
    if set(sp_rows) != set(all_ids):
        global_failures.append(f'sp: pair set mismatch {len(sp_rows)} vs {len(all_ids)}')
    sp_contract = _build_sp_contract(all_ids, sp_rows, srep, trep, proxy, expected_proxy, MIN_SP_SLOTS)

    # D4 contract
    d4_rows, d4_top = load_rows(a.d4_candidates, 'd4 candidates')
    if set(d4_rows) != set(all_ids):
        global_failures.append(f'd4: pair set mismatch {len(d4_rows)} vs {len(all_ids)}')
    d4_meta_errs = check_d4(d4_rows, d4_top, a.dataset, all_ids)
    if d4_meta_errs:
        global_failures += ['d4: ' + x for x in d4_meta_errs]
    if d4_top.get('n') is None or int(d4_top.get('n')) != len(all_ids):
        global_failures.append(f"d4: n={d4_top.get('n')!r} != {len(all_ids)}")
    d4_contract = _build_d4_contract(all_ids, d4_rows)

    # Anchor contract
    anchor_rows, anchor_meta = load_rows(a.anchor_file, 'anchor')
    if set(anchor_rows) != set(all_ids):
        global_failures.append(f'anchor: pair set mismatch {len(anchor_rows)} vs {len(all_ids)}')
    if anchor_meta.get('config') != 'TF_GLOBAL':
        global_failures.append(f"anchor: config={anchor_meta.get('config')!r} != 'TF_GLOBAL'")
    if anchor_meta.get('target_dir') != 'structural_cache/tgt_conf_adap_v2':
        global_failures.append(f"anchor: target_dir={anchor_meta.get('target_dir')!r} != 'structural_cache/tgt_conf_adap_v2'")
    if anchor_meta.get('complete') is not True:
        global_failures.append('anchor: complete is not True')
    if anchor_meta.get('n_pairs') is None or int(anchor_meta.get('n_pairs')) != len(anchor_rows):
        global_failures.append(f"anchor: n_pairs={anchor_meta.get('n_pairs')!r} != records={len(anchor_rows)}")
    for pid in all_ids:
        ar = anchor_rows.get(pid)
        if not isinstance(ar, dict) or ar.get('error') or ar.get('T') is None or not valid_T(np.asarray(ar['T'], float)):
            global_failures.append(f'anchor: invalid/missing T {pid}')
            break

    # Baseline compare / historical references are evaluation-only and loaded
    # AFTER Phase-1 selection. Before Phase 1, parent verifies approved input
    # hashes and proposal/anchor contracts; parent parses manifest metadata
    # (pair id/scene) for bookkeeping, while Phase-1 workers receive only
    # sanitized inference rows (no GT poses/depth fields).
    if global_failures:
        outp = ROOT / a.out
        outp.parent.mkdir(parents=True, exist_ok=True)
        json.dump(dict(meta=dict(result='BLOCKED_CONFIGURATION_FAILURE',
                                 global_failures=global_failures,
                                 approved_input_fingerprints=approved_fp),
                       rows=[]), open(outp, 'w'), indent=1)
        print('BLOCKED', json.dumps(global_failures, indent=1))
        raise SystemExit(2)

    # Phase 1: selection workers receive ONLY sanitized inference rows
    sanitized_rows = {p['pair_id']: _sanitized_row(p, a.dataset) for p in pf['pairs']}
    t_sel0 = time.time()
    with Pool(a.jobs, initializer=_init_worker,
              initargs=(a.dataset, a.anchor_file, a.d4_candidates,
                        a.sp_candidates, sanitized_rows)) as pool:
        sel_list = list(pool.imap_unordered(_one_pair, ids, chunksize=4))
    selection = {r['pair_id']: r for r in sel_list}
    sel_wall = time.time() - t_sel0

    # Deferred evaluation-only reference loading (Phase 2 inputs)
    cj = json.load(open(ROOT / a.baseline_compare_json))
    crows = cj.get('pairs', [])
    cids = [r['pair_id'] for r in crows]
    if len(cids) != len(set(cids)):
        global_failures.append('duplicate pair ids in baseline compare json')
    compare_map = {r['pair_id']: r for r in crows}
    if set(compare_map) != set(all_ids):
        global_failures.append('baseline compare coverage mismatch')
    raw_archived_summary = (cj.get('summary') or {}).get('raw')
    if not isinstance(raw_archived_summary, dict):
        global_failures.append('baseline compare missing summary.raw')
        raw_archived_summary = {}
    raw_by_id = {}
    for pid in all_ids:
        rm = (compare_map.get(pid) or {}).get('raw')
        if not isinstance(rm, dict):
            global_failures.append(f'baseline compare missing raw pair metric {pid}')
            rm = invalid_metric('missing_raw_reference')
        raw_by_id[pid] = rm
    raw_ref_summary = summarize(raw_by_id, ids, scenes)

    ref_d5, ref_d1a, ref_d1a_archived_summary = None, None, None
    try:
        ref_d5 = _load_ref_d5(a.reference_anchor_d5_json)
        if set(ref_d5) != set(all_ids):
            global_failures.append('reference D5 pair set mismatch')
    except Exception as e:
        global_failures.append('reference D5 load failed: ' + repr(e))
    try:
        ref_d1a, ref_d1a_full = _load_ref_d1a(a.reference_d1a_json)
        ref_d1a_archived_summary = ref_d1a_full.get('d1a_rotation')
        if not isinstance(ref_d1a_archived_summary, dict):
            raise ValueError('missing summary.d1a_rotation')
        if set(ref_d1a) != set(all_ids):
            global_failures.append('reference D1A pair set mismatch')
    except Exception as e:
        global_failures.append('reference D1A load failed: ' + repr(e))
    d1a_ref_by_id = {}
    if ref_d1a:
        for pid in all_ids:
            m_ref = ref_d1a[pid][1] if pid in ref_d1a else None
            d1a_ref_by_id[pid] = m_ref if isinstance(m_ref, dict) else invalid_metric('missing_d1a_reference_metric')
    else:
        for pid in all_ids:
            d1a_ref_by_id[pid] = invalid_metric('missing_d1a_reference')
    d1a_ref_summary = summarize(d1a_ref_by_id, ids, scenes)

    def _summary_matches(rec_summary, arch_summary):
        diffs = {}
        for k in ('RR', 'RRE_mean', 'RRE_median', 'RTE_mean', 'RTE_median',
                  'bad_pose_rate', 'bad_pose_total'):
            a, b = rec_summary.get(k), arch_summary.get(k)
            if not (_is_num(a) and _is_num(b)) or abs(float(a) - float(b)) > 1e-8:
                diffs[k] = [a, b]
        return (len(diffs) == 0), diffs

    raw_ref_match, raw_ref_diffs = _summary_matches(raw_ref_summary, raw_archived_summary)
    d1a_ref_match, d1a_ref_diffs = _summary_matches(d1a_ref_summary, ref_d1a_archived_summary or {})
    if full_mode:
        if not raw_ref_match:
            global_failures.append(f'recomputed raw reference summary mismatch archived: {raw_ref_diffs}')
        if not d1a_ref_match:
            global_failures.append(f'recomputed D1A reference summary mismatch archived: {d1a_ref_diffs}')
    if global_failures:
        outp = ROOT / a.out
        outp.parent.mkdir(parents=True, exist_ok=True)
        json.dump(dict(meta=dict(result='BLOCKED_CONFIGURATION_FAILURE',
                                 global_failures=global_failures,
                                 approved_input_fingerprints=approved_fp),
                       rows=[]), open(outp, 'w'), indent=1)
        print('BLOCKED', json.dumps(global_failures, indent=1))
        raise SystemExit(2)

    contract_failures = {}
    main_failure_ids, feature_failure_ids, d5_failure_ids = [], [], []
    failure_details = {}
    for pid in ids:
        errs = list(sp_contract.get(pid, [])) + list(d4_contract.get(pid, []))
        sel = selection.get(pid, {})
        if not sel.get('ok_d5'):
            errs.append('d5_stage:' + str(sel.get('d5_error', 'missing')))
            d5_failure_ids.append(pid)
        if sel.get('ok_d5') and not sel.get('feature_ok'):
            feature_failure_ids.append(pid)
        if not sel.get('ok_d1d'):
            main_failure_ids.append(pid)
            failure_details[pid] = str(sel.get('d1d_error') or sel.get('feature_error') or sel.get('d5_error') or 'missing')
        if errs:
            contract_failures[pid] = errs

    # Phase 2: offline isolated GT evaluation
    metrics = {b: {} for b in BRANCHES}
    metrics_base = {}
    eval_errors = []
    proto_checked = proto_passed = proto_bad = 0
    proto_failures = []
    hist_d5 = dict(required=True, pair_set_equal=(set(ref_d5) == set(all_ids)),
                   n_pairs_expected=len(ids), n_checked_scores=0, n_checked_index=0,
                   n_checked_role_source=0, n_checked_T=0, n_checked_metric=0,
                   score_mismatch_ids=[], index_mismatch_ids=[],
                   role_source_mismatch_ids=[], T_mismatch_ids=[], metric_mismatch_ids=[],
                   max_score_abs_diff=None)
    hist_d1a = dict(required=True, pair_set_equal=(set(ref_d1a) == set(all_ids)),
                    n_pairs_expected=len(ids), n_checked_scores=0, n_checked_z=0,
                    n_checked_index=0, n_checked_T=0, n_checked_metric=0,
                    score_mismatch_ids=[], z_mismatch_ids=[], index_mismatch_ids=[],
                    T_mismatch_ids=[], metric_mismatch_ids=[],
                    max_score_abs_diff=None, max_z_abs_diff=None)
    bank_mismatch_ids = []
    out_rows = []
    coverage_rows = []
    coverage_errors = []
    t_all = time.time()
    for k, pid in enumerate(ids):
        row = man[pid]
        o = dict(pair_id=pid, scene=row['scene'])
        try:
            Q = np.load(paths(a.dataset, row)['target_cloud']).astype(np.float64)
            if Q.ndim != 2 or Q.shape[1] != 3 or len(Q) == 0 or not np.isfinite(Q).all():
                raise ValueError('invalid target cloud')
            T_c2i = np.linalg.inv(T_gt_s2t(row))
            S = _S4(Q)
        except Exception as e:
            err = 'gt_input_exception:' + repr(e)
            eval_errors.append((pid, err))
            bm = invalid_metric(err)
            metrics_base[pid] = bm
            for b in BRANCHES:
                metrics[b][pid] = invalid_metric(err)
            rec = selection.get(pid, {})
            coverage_rows.append(dict(pair_id=pid, scene=row['scene'], error=err,
                                      raw_RR=0, old_bank_14=None, new_bank_14=None))
            coverage_errors.append((pid, err))
            o.update(tf_global_v2_baseline=bm,
                     branches={b: dict(metric=metrics[b][pid], ok=False, error=err) for b in BRANCHES},
                     selection=rec)
            out_rows.append(o)
            continue

        # Offline GT-only proposal coverage audit (exact old/new retained banks)
        covrow = None
        try:
            T_anchor_cov = np.asarray(anchor_rows[pid]['T'], dtype=np.float64)
            d4_Ts_cov = [np.asarray(c['T'], dtype=np.float64)
                         for c in d4_rows[pid]['candidates']]
            sp_Ts_cov = [np.asarray(c['T'], dtype=np.float64)
                         for c in sp_rows[pid]['candidates']]
            bank_cov = build_fixed_budget_bank(T_anchor_cov, d4_Ts_cov, sp_Ts_cov)
            old_Ts_cov = [T_anchor_cov] + sp_Ts_cov
            new_Ts_cov = bank_cov['Ts']
            cov_old = _coverage_from_candidate_metrics(
                _cand_metrics(np.asarray(old_Ts_cov, float), T_c2i, S))
            cov_new = _coverage_from_candidate_metrics(
                _cand_metrics(np.asarray(new_Ts_cov, float), T_c2i, S))
            raw_pair_rr = int(((compare_map.get(pid) or {}).get('raw') or {}).get('RR', 0))
            cov_old['raw_RR_covered'] = int(raw_pair_rr == 1 and cov_old['oracle_RR1'] == 1)
            cov_new['raw_RR_covered'] = int(raw_pair_rr == 1 and cov_new['oracle_RR1'] == 1)
            covrow = dict(pair_id=pid, scene=row['scene'], raw_RR=raw_pair_rr,
                          old_bank_14=cov_old, new_bank_14=cov_new)
            coverage_rows.append(covrow)
        except Exception as e:
            err_cov = 'coverage_exception:' + repr(e)
            coverage_errors.append((pid, err_cov))
            covrow = dict(pair_id=pid, scene=row['scene'], error=err_cov,
                          raw_RR=int(((compare_map.get(pid) or {}).get('raw') or {}).get('RR', 0)),
                          old_bank_14=None, new_bank_14=None)
            coverage_rows.append(covrow)

        # baseline TF-Global V2 from anchor file; protocol check vs compare json
        try:
            br = anchor_rows.get(pid)
            if br is None or br.get('error') or br.get('T') is None:
                raise ValueError('missing/error baseline record')
            Tb = np.asarray(br['T'], dtype=np.float64)
            if not valid_T(Tb):
                raise ValueError('invalid baseline T')
            bm = eval_ours_pair(Tb, T_c2i, Q)
            if not valid_metric(bm):
                raise ValueError('nonfinite baseline metric')
        except Exception as e:
            bm = invalid_metric('baseline_eval_exception:' + repr(e))
            eval_errors.append((pid, bm['error']))
        metrics_base[pid] = bm
        proto_checked += 1
        probs = _proto_problems((compare_map.get(pid) or {}).get('ours'), bm)
        if probs:
            proto_bad += 1
            if len(proto_failures) < 50:
                proto_failures.append(dict(pair_id=pid, problems=probs))
        else:
            proto_passed += 1

        rec = selection.get(pid, {})
        sel = rec.get('selection')
        branch_metrics = {}
        branch_out = {}
        for b in BRANCHES:
            if pid in contract_failures:
                err_txt = 'contract:' + ','.join(contract_failures[pid])
                m = invalid_metric(err_txt)
                ok = False
                err = err_txt
            else:
                br_sel = None
                if isinstance(sel, dict):
                    br_sel = (sel.get('branches') or {}).get(b)
                # partial D5-only selection stores its branches too
                if br_sel is None and isinstance(sel, dict) and b in ('old_d5', 'new_d5', 'all27_d5'):
                    br_sel = (sel.get('branches') or {}).get(b)
                if not isinstance(br_sel, dict) or br_sel.get('T') is None:
                    err = 'branch_selection_missing_or_failed'
                    if isinstance(sel, dict) and sel.get('error'):
                        err += ':' + str(sel.get('error'))
                    m = invalid_metric(b + ':' + err)
                    ok = False
                else:
                    m = _metric_eval(br_sel.get('T'), T_c2i, Q, b, eval_errors, pid)
                    ok = bool(valid_metric(m) and not str(m.get('error', '')).startswith(b + '_eval_exception'))
                    err = None if ok else m.get('error')
            branch_metrics[b] = m
            metrics[b][pid] = m
            br_sel = ((sel or {}).get('branches') or {}).get(b) if isinstance(sel, dict) else None
            branch_out[b] = dict(metric=m, ok=ok, error=err,
                                 T=(br_sel or {}).get('T'),
                                 selected_index=(br_sel or {}).get('bank_index'),
                                 selected_pool_index=(br_sel or {}).get('pool_index'),
                                 selected_source=(br_sel or {}).get('source'),
                                 selected_role=(br_sel or {}).get('role'),
                                 selected_rank=(br_sel or {}).get('rank'))

        # bank membership: every selected T must equal original candidate in role pool
        try:
            Ts_pool = ([np.asarray(anchor_rows[pid]['T'], float)] +
                       [np.asarray(c['T'], float) for c in d4_rows[pid]['candidates']] +
                       [np.asarray(c['T'], float) for c in sp_rows[pid]['candidates']])
            role_to_pool = {'anchor': 0}
            for i in range(len(d4_rows[pid]['candidates'])):
                role_to_pool[f'd4_rank{i}'] = 1 + i
            base_sp = 1 + len(d4_rows[pid]['candidates'])
            for i in range(len(sp_rows[pid]['candidates'])):
                role_to_pool[f'sp_rank{i}'] = base_sp + i
            if isinstance(sel, dict):
                for b in BRANCHES:
                    bs = (sel.get('branches') or {}).get(b)
                    if not isinstance(bs, dict):
                        continue
                    if b == 'all27_d5':
                        idx = int(bs.get('selected_index', -1))
                        T = bs.get('T')
                        if not (0 <= idx < len(Ts_pool)) or T is None or not np.allclose(np.asarray(T, float), Ts_pool[idx], atol=1e-9, rtol=0):
                            if pid not in bank_mismatch_ids:
                                bank_mismatch_ids.append(pid)
                    else:
                        role = bs.get('role')
                        T = bs.get('T')
                        if role not in role_to_pool or T is None or not np.allclose(
                                np.asarray(T, float), Ts_pool[role_to_pool[role]], atol=1e-9, rtol=0):
                            if pid not in bank_mismatch_ids:
                                bank_mismatch_ids.append(pid)
        except Exception:
            if pid not in bank_mismatch_ids:
                bank_mismatch_ids.append(pid)

        # historical D5-all27 parity
        d5_sel = None
        if isinstance(sel, dict):
            d5_sel = sel
        rs, rm = ref_d5.get(pid, (None, None))
        if not isinstance(d5_sel, dict) or rs is None or 'd5_all27_scores' not in d5_sel:
            hist_d5['score_mismatch_ids'].append(pid)
        else:
            hist_d5['n_checked_scores'] += 1
            ours = np.asarray(d5_sel.get('d5_all27_scores', []), float)
            refs = np.asarray(rs.get('candidate_scores', []), float)
            if ours.shape != refs.shape:
                hist_d5['score_mismatch_ids'].append(pid)
            else:
                md = float(np.max(np.abs(ours - refs))) if len(ours) else 0.0
                hist_d5['max_score_abs_diff'] = md if hist_d5['max_score_abs_diff'] is None else max(hist_d5['max_score_abs_diff'], md)
                if md > 1e-8:
                    hist_d5['score_mismatch_ids'].append(pid)
            hist_d5['n_checked_index'] += 1
            if int(d5_sel.get('d5_all27_selected_index', -1)) != int(rs.get('selected_index', -2)):
                hist_d5['index_mismatch_ids'].append(pid)
            hist_d5['n_checked_role_source'] += 1
            if (d5_sel.get('d5_all27_selected_role') != rs.get('selected_role') or
                    d5_sel.get('d5_all27_selected_source') != rs.get('selected_source')):
                hist_d5['role_source_mismatch_ids'].append(pid)
            hist_d5['n_checked_T'] += 1
            try:
                Tr = np.asarray(rs.get('T'), float); To = np.asarray(d5_sel.get('d5_all27_T'), float)
                if Tr.shape != (4, 4) or To.shape != (4, 4) or not np.allclose(Tr, To, atol=1e-8, rtol=0):
                    hist_d5['T_mismatch_ids'].append(pid)
            except Exception:
                hist_d5['T_mismatch_ids'].append(pid)
            hist_d5['n_checked_metric'] += 1
            if not _check_metric_equal(rm, branch_metrics['all27_d5'], abs_tol=1e-8):
                hist_d5['metric_mismatch_ids'].append(pid)

        # historical D1-A old-bank parity (selections, scores, z, T, metric)
        rs1, rm1 = ref_d1a.get(pid, (None, None))
        old1 = ((sel or {}).get('branches') or {}).get('old_d1a') if isinstance(sel, dict) else None
        if not isinstance(old1, dict) or rs1 is None:
            hist_d1a['score_mismatch_ids'].append(pid)
        else:
            ours = np.asarray(old1.get('combined_scores', []), float)
            refs = np.asarray(rs1.get('candidate_combined_scores', []), float)
            hist_d1a['n_checked_scores'] += 1
            if ours.shape != refs.shape or (len(ours) and float(np.max(np.abs(ours - refs))) > 1e-8):
                hist_d1a['score_mismatch_ids'].append(pid)
            elif len(ours):
                md = float(np.max(np.abs(ours - refs)))
                hist_d1a['max_score_abs_diff'] = md if hist_d1a['max_score_abs_diff'] is None else max(hist_d1a['max_score_abs_diff'], md)
            try:
                oz = old1.get('z_scores') or {}
                zd = np.asarray(oz.get('d5', []), float); zr = np.asarray(oz.get('rot', []), float)
                rd = np.asarray(rs1.get('candidate_z_d5', []), float)
                rr = np.asarray(rs1.get('candidate_z_rot', []), float)
                hist_d1a['n_checked_z'] += 1
                zm = 0.0
                if (zd.shape != rd.shape or zr.shape != rr.shape):
                    hist_d1a['z_mismatch_ids'].append(pid)
                else:
                    if len(zd):
                        zm = max(float(np.max(np.abs(zd - rd))), float(np.max(np.abs(zr - rr))))
                    hist_d1a['max_z_abs_diff'] = zm if hist_d1a['max_z_abs_diff'] is None else max(hist_d1a['max_z_abs_diff'], zm)
                    if zm > 1e-8:
                        hist_d1a['z_mismatch_ids'].append(pid)
            except Exception:
                hist_d1a['z_mismatch_ids'].append(pid)
            hist_d1a['n_checked_index'] += 1
            if int(old1.get('bank_index', -1)) != int(rs1.get('selected_index', -2)):
                hist_d1a['index_mismatch_ids'].append(pid)
            hist_d1a['n_checked_T'] += 1
            try:
                Tr = np.asarray(rs1.get('T'), float); To = np.asarray(old1.get('T'), float)
                if Tr.shape != (4, 4) or To.shape != (4, 4) or not np.allclose(Tr, To, atol=1e-8, rtol=0):
                    hist_d1a['T_mismatch_ids'].append(pid)
            except Exception:
                hist_d1a['T_mismatch_ids'].append(pid)
            hist_d1a['n_checked_metric'] += 1
            if not _check_metric_equal(rm1, branch_metrics['old_d1a'], abs_tol=1e-8):
                hist_d1a['metric_mismatch_ids'].append(pid)

        o.update(tf_global_v2_baseline=bm, branches=branch_out,
                 selection=rec, proposal_coverage=covrow)
        out_rows.append(o)
        if (k + 1) % 250 == 0 or (k + 1) == len(ids):
            print(f'{a.dataset} D1D eval {k+1}/{len(ids)} elapsed={time.time()-t_all:.1f}s', flush=True)

    def _hist_finish(d, keys):
        d['score_mismatch_count'] = len(d.get('score_mismatch_ids', []))
        d['index_mismatch_count'] = len(d.get('index_mismatch_ids', []))
        d['role_source_mismatch_count'] = len(d.get('role_source_mismatch_ids', []))
        d['T_mismatch_count'] = len(d.get('T_mismatch_ids', []))
        d['metric_mismatch_count'] = len(d.get('metric_mismatch_ids', []))
        d['passed'] = bool(d['pair_set_equal'] and d['n_checked_scores'] == len(ids) and
                           d['n_checked_index'] == len(ids) and d['n_checked_T'] == len(ids) and
                           d['n_checked_metric'] == len(ids) and
                           d['score_mismatch_count'] == 0 and d['index_mismatch_count'] == 0 and
                           d['role_source_mismatch_count'] == 0 and d['T_mismatch_count'] == 0 and
                           d['metric_mismatch_count'] == 0)
        return d

    hist_d5 = _hist_finish(hist_d5, None)
    hist_d1a['z_mismatch_count'] = len(hist_d1a.get('z_mismatch_ids', []))
    hist_d1a = _hist_finish(hist_d1a, None)
    hist_d1a['passed'] = bool(hist_d1a['passed'] and hist_d1a['n_checked_z'] == len(ids) and
                              hist_d1a['z_mismatch_count'] == 0 and
                              hist_d1a.get('max_z_abs_diff', 0.0) is not None)
    hist_ok = bool(hist_d5['passed'] and hist_d1a['passed'])

    summaries = {b: summarize(metrics[b], ids, scenes) for b in BRANCHES}
    summary_base = summarize(metrics_base, ids, scenes)
    summary_main = summaries[MAIN_BRANCH]

    # selection stats + timing
    main_sels = [selection[p] for p in ids
                 if selection.get(p, {}).get('ok_d1d') and isinstance(selection[p].get('selection'), dict)]
    main_role_counts = Counter(s['selection'].get('selected_source') for s in main_sels)
    n_underfill_new = int(sum(1 for p in ids if (selection.get(p, {}).get('selection') or {}).get('underfill')))
    new_bank_sizes = [len((selection.get(p, {}).get('selection') or {}).get('bank_pool_indices', [])) for p in ids]
    gen_props = [int((selection.get(p, {}).get('selection') or {}).get('n_generated_proposals', 0)) for p in ids
                 if selection.get(p, {}).get('selection')]
    dup_skipped_total = int(sum(len((selection.get(p, {}).get('selection') or {}).get('duplicate_skipped', [])) for p in ids))
    dup_pairs = int(sum(1 for p in ids if len((selection.get(p, {}).get('selection') or {}).get('duplicate_skipped', [])) > 0))
    unretained_total = int(sum(len((selection.get(p, {}).get('selection') or {}).get('unretained', [])) for p in ids))
    sel_secs = [s.get('sel_sec') for s in selection.values() if isinstance(s.get('sel_sec'), (int, float))]
    sel_sec_ok = [selection[p].get('sel_sec') for p in ids if isinstance(selection.get(p, {}).get('sel_sec'), (int, float))]
    sp_counts = [len(sp_rows[p]['candidates']) for p in ids
                 if p not in sp_contract and isinstance(sp_rows.get(p), dict)
                 and isinstance(sp_rows[p].get('candidates'), list)]
    d4_counts = [len(d4_rows[p]['candidates']) for p in ids
                 if p not in d4_contract and isinstance(d4_rows.get(p), dict)
                 and isinstance(d4_rows[p].get('candidates'), list)]
    switch_old_new = int(sum(1 for p in ids
                             if ((selection.get(p, {}).get('selection') or {}).get('branches') or {}).get('old_d5', {}).get('role') !=
                             ((selection.get(p, {}).get('selection') or {}).get('branches') or {}).get('new_multiev', {}).get('role')))
    n_switch_d5_to_main = int(sum(1 for p in ids
                                  if ((selection.get(p, {}).get('selection') or {}).get('branches') or {}).get('new_d5', {}).get('role') !=
                                  ((selection.get(p, {}).get('selection') or {}).get('branches') or {}).get('new_multiev', {}).get('role')))

    summary_main.update(dict(
        n_contract_failures=int(len(contract_failures)),
        n_d1d_selection_failures=int(len(main_failure_ids)),
        n_feature_stage_failures=int(len(feature_failure_ids)),
        n_d5_stage_failures=int(len(d5_failure_ids)),
        n_pool_underfills=int(n_underfill_new),
        n_bank_candidates_min=int(min(new_bank_sizes)) if new_bank_sizes else None,
        n_bank_candidates_max=int(max(new_bank_sizes)) if new_bank_sizes else None,
        n_sp_candidates_min=int(min(sp_counts)) if sp_counts else None,
        n_sp_candidates_max=int(max(sp_counts)) if sp_counts else None,
        n_d4_candidates_min=int(min(d4_counts)) if d4_counts else None,
        n_d4_candidates_max=int(max(d4_counts)) if d4_counts else None,
        n_generated_proposals_min=int(min(gen_props)) if gen_props else None,
        n_generated_proposals_max=int(max(gen_props)) if gen_props else None,
        n_duplicate_skipped_total=int(dup_skipped_total),
        n_pairs_with_duplicate_skipped=int(dup_pairs),
        n_unretained_proposals_total=int(unretained_total),
        n_anchor_chosen=int(main_role_counts.get('anchor', 0)),
        n_d4_chosen=int(main_role_counts.get('d4', 0)),
        n_sp_chosen=int(main_role_counts.get('sp', 0)),
        selection_sec_mean=float(np.mean(sel_sec_ok)) if sel_sec_ok else None,
        selection_sec_median=float(np.median(sel_sec_ok)) if sel_sec_ok else None,
    ))

    # valid-pose diagnostics + common-valid sensitivity (intersection with BOTH references)
    main_invalid_ids = [p for p in ids if not valid_metric(metrics[MAIN_BRANCH].get(p))]
    t0_invalid_ids = [p for p in ids if not valid_metric(metrics['all27_d5'].get(p))]
    valid_loss_ids = [p for p in ids if valid_metric(metrics['all27_d5'].get(p)) and not valid_metric(metrics[MAIN_BRANCH].get(p))]
    common_raw = _common_valid_block(
        metrics[MAIN_BRANCH], raw_by_id, ids, scenes, 'freereg_raw')
    common_d1a = _common_valid_block(
        metrics[MAIN_BRANCH], d1a_ref_by_id, ids, scenes, 'd1a_reference')
    common_sensitivity = dict(
        n_main_valid=int(len(ids) - len(main_invalid_ids)),
        n_main_invalid=int(len(main_invalid_ids)),
        all_pairs_valid_separate=bool(len(main_invalid_ids) == 0),
        vs_freereg_raw=common_raw,
        vs_d1a_reference=common_d1a,
        diag_common_checks_passed=bool(
            common_raw.get('common_checks_passed') and common_d1a.get('common_checks_passed')),
        note=('common intersection computed independently per comparison reference; '
              'does not replace the separate all-pairs-valid acceptance requirement'),
    )

    # proposal coverage summary (offline GT only; exact old/new retained banks)
    raw_rr_pooled = float(np.mean([
        int(((compare_map.get(p) or {}).get('raw') or {}).get('RR', 0)) for p in ids]))
    proposal_coverage = _aggregate_proposal_coverage(
        coverage_rows, ids, scenes, raw_ref_summary.get('RR'), raw_rr_pooled)
    coverage_ok = bool(proposal_coverage.get('valid') and len(coverage_errors) == 0)
    if coverage_errors and proposal_coverage.get('valid'):
        proposal_coverage['valid'] = False
        proposal_coverage['coverage_errors'] = [dict(pair_id=p, error=e) for p, e in coverage_errors[:50]]
    proposal_contribution_pass = bool(
        coverage_ok and proposal_coverage.get('proposal_contribution_pass'))

    # timing aggregation (full-pool attribution + retained-bank main-verifier replay)
    timing_values = {}
    for p in ids:
        t = selection.get(p, {}).get('timing') or {}
        for k, v in t.items():
            if isinstance(v, (int, float)) and math.isfinite(float(v)):
                timing_values.setdefault(k, []).append(float(v))
    timing_mean = {k: float(np.mean(v)) for k, v in timing_values.items() if v}
    timing_median = {k: float(np.median(v)) for k, v in timing_values.items() if v}
    d4_time_s = [float(r.get('time_s')) for r in d4_rows.values()
                 if isinstance(r.get('time_s'), (int, float)) and math.isfinite(float(r.get('time_s')))]
    sp_sec = [float(r.get('sec')) for r in sp_rows.values()
              if isinstance(r.get('sec'), (int, float)) and math.isfinite(float(r.get('sec')))]
    archived_generation_costs = dict(
        d4=dict(source=a.d4_candidates, n_timed=len(d4_time_s),
                top_wall_s=d4_top.get('wall_s'),
                row_time_s_mean=float(np.mean(d4_time_s)) if d4_time_s else None,
                row_time_s_median=float(np.median(d4_time_s)) if d4_time_s else None,
                row_time_s_sum=float(np.sum(d4_time_s)) if d4_time_s else None,
                note='archived per-pair generate time_s from frozen D4 candidate file; not re-timed'),
        sp=dict(source=a.sp_candidates, n_timed=len(sp_sec),
                top_jobs=(sp_top.get('meta') or {}).get('jobs'),
                row_sec_mean=float(np.mean(sp_sec)) if sp_sec else None,
                row_sec_median=float(np.median(sp_sec)) if sp_sec else None,
                row_sec_sum=float(np.sum(sp_sec)) if sp_sec else None,
                note='archived per-pair sec from frozen SP candidate file (includes sec_prior/sec_prep); not re-timed'),
    )

    comparisons = dict()
    for b in BRANCHES:
        if b == MAIN_BRANCH:
            continue
        comparisons[f'{MAIN_BRANCH}_vs_{b}'] = dict(
            RR=wl(metrics[MAIN_BRANCH], metrics[b], ids, lambda m: int(m.get('RR', 0)) == 1),
            RRE_lt5=wl(metrics[MAIN_BRANCH], metrics[b], ids,
                       lambda m: m.get('RRE') is not None and m['RRE'] < 5),
            RRE_lt10=wl(metrics[MAIN_BRANCH], metrics[b], ids,
                        lambda m: m.get('RRE') is not None and m['RRE'] < 10),
        )

    checks = {}
    checks.update(_metric_checks_vs(summary_main, raw_ref_summary, 'vs_freereg_raw'))
    checks.update(_metric_checks_vs(summary_main, d1a_ref_summary, 'vs_d1a_reference'))
    checks['all_pairs_pose_valid'] = bool(len(main_invalid_ids) == 0)
    checks['d1d_selection_failures_zero'] = bool(len(main_failure_ids) == 0)
    checks['proposal_coverage_valid'] = bool(coverage_ok)
    selector_checks = _metric_checks_vs(
        summary_main, summaries['new_d5'], 'vs_new_bank_d5')
    selector_contribution_pass = bool(all(selector_checks.values()))
    metric_checks_pass = bool(all(checks.values()))

    baseline_protocol_ok = bool(proto_bad == 0 and proto_checked == len(ids))
    complete = bool(len(eval_errors) == 0 and proto_bad == 0 and proto_checked == len(ids) and
                    len(contract_failures) == 0 and len(main_failure_ids) == 0 and
                    len(t0_invalid_ids) == 0 and len(bank_mismatch_ids) == 0 and hist_ok and
                    len(main_invalid_ids) == 0 and coverage_ok)
    acceptance_pass = bool(full_mode and complete and baseline_protocol_ok and metric_checks_pass and
                           hist_ok and proposal_contribution_pass and selector_contribution_pass)
    acceptance_failed_checks = [k for k, v in checks.items() if not bool(v)]
    if not proposal_contribution_pass:
        acceptance_failed_checks.append('proposal_contribution_check_not_passed')
    if not selector_contribution_pass:
        acceptance_failed_checks.append('selector_contribution_check_not_passed')
    if not full_mode:
        acceptance_failed_checks.append('smoke_mode_never_formal_acceptance')
    if not complete:
        acceptance_failed_checks.append('evaluation_not_complete')
    if not baseline_protocol_ok:
        acceptance_failed_checks.append('baseline_protocol_not_passed')
    if not hist_ok:
        acceptance_failed_checks.append('historical_parity_not_passed')

    code_files = {}
    for key, path in [
            ('d1d_multievidence_selector', ROOT / 'experiments/freereg_d1d/d1d_multievidence_selector.py'),
            ('d1a_rotation_selector', ROOT / 'experiments/freereg_swapview/d1a_rotation_selector.py'),
            ('anchor_d5_selector', ROOT / 'experiments/freereg_swapview/anchor_d5_selector.py'),
            ('eval_full_d1d', Path(__file__)),
            ('structure_representations', ROOT / 'experiments/freereg_swapview/structure_representations.py'),
            ('fixed_field_proposal', ROOT / 'experiments/freereg_swapview/fixed_field_proposal.py'),
            ('d1d3_core', ROOT / 'experiments/freereg_swapview/d1d3_core.py')]:
        try:
            code_files[key] = _sha256_file(path)
        except Exception as e:
            code_files[key] = dict(error=repr(e), path=str(path))

    meta = dict(
        dataset=a.dataset, pairs_file=a.pairs_file, n=len(ids),
        n_manifest=len(all_ids), n_scenes=len(set(scenes.values())),
        scenes=dict(Counter(scenes.values())), variant=FIXED_VARIANT,
        approved_scenario=scenario,
        approved_input_fingerprints=approved_fp,
        approved_input_check_passed=True,
        sp_spec=dict(source_rep=srep, target_rep=trep, source_proxy_contract=proxy,
                     expected_proxy=expected_proxy),
        sp_candidates=a.sp_candidates, d4_candidates=a.d4_candidates,
        anchor_file=a.anchor_file,
        baseline_compare_json=a.baseline_compare_json,
        reference_anchor_d5_json=a.reference_anchor_d5_json,
        reference_d1a_json=a.reference_d1a_json,
        anchor_meta=anchor_meta, d4_meta=d4_top,
        anchor_provenance_note=('anchor is frozen TF-Global V2 default branch top1 output; '
                                'config/target_dir/complete/n_pairs validated; not GT'),
        baseline_compare_status=('passed' if baseline_protocol_ok else 'failed'),
        baseline_compare_checked=proto_checked, baseline_compare_passed=proto_passed,
        baseline_protocol_mismatches=proto_bad, baseline_compare_failures=proto_failures,
        historical_d5_all27_check=hist_d5,
        historical_d1a_old_bank_check=hist_d1a,
        bank_membership_check=dict(n_mismatch=int(len(bank_mismatch_ids)),
                                   mismatch_ids=bank_mismatch_ids,
                                   passed=bool(len(bank_mismatch_ids) == 0)),
        evaluation_complete=bool(complete), n_eval_errors=len(eval_errors),
        n_contract_failures=int(len(contract_failures)),
        n_d1d_selection_failures=int(len(main_failure_ids)),
        n_feature_stage_failures=int(len(feature_failure_ids)),
        n_d5_stage_failures=int(len(d5_failure_ids)),
        d1d_selection_failure_ids=main_failure_ids,
        d1d_selection_failure_details=failure_details,
        contract_failure_details=contract_failures,
        selector='d1d_fixedbudget_multievidence_v2',
        raw_summary_source=('baseline_compare_json summary.raw (archived FreeReg raw reference) '
                            'and per-pair raw summarized over exact evaluated ids/scenes; offline only'),
        d1a_reference_summary_source=('reference_d1a_json summary.d1a_rotation (archived) and '
                                      'per-pair d1a metrics summarized over exact evaluated ids/scenes; offline only'),
        raw_archived_summary=raw_archived_summary,
        d1a_reference_archived_summary=ref_d1a_archived_summary,
        raw_reference_recomputed_summary=raw_ref_summary,
        d1a_reference_recomputed_summary=d1a_ref_summary,
        raw_reference_recompute_matches_archived=(bool(raw_ref_match) if full_mode else None),
        d1a_reference_recompute_matches_archived=(bool(d1a_ref_match) if full_mode else None),
        raw_reference_recompute_diffs=(raw_ref_diffs if full_mode else None),
        d1a_reference_recompute_diffs=(d1a_ref_diffs if full_mode else None),
        raw_summary=raw_ref_summary,
        d1a_reference_summary=d1a_ref_summary,
        phase1_selection_isolation=dict(
            worker_input='sanitized_rows_only(image_file,cloud_file,target_cloud,intrinsics)',
            parent_manifest_parsing=('parent parses full manifest for pair ids/scene metadata; '
                                     'evaluation references and GT poses/depth are loaded/used only after Phase-1 workers finish'),
            evaluation_references_loaded='after_phase1',
            selection_workers_receive_gt=False,
            phase2_gt_offline_only=True,
        ),
        checks=checks,
        checks_vs_freereg_raw={k: v for k, v in checks.items() if k.startswith('vs_freereg_raw.')},
        checks_vs_d1a_reference={k: v for k, v in checks.items() if k.startswith('vs_d1a_reference.')},
        selector_checks_vs_new_bank_d5=selector_checks,
        selector_contribution_pass=bool(selector_contribution_pass),
        proposal_contribution_pass=bool(proposal_contribution_pass),
        metric_checks_pass=metric_checks_pass,
        acceptance_pass=acceptance_pass,
        acceptance_failed_checks=acceptance_failed_checks,
        acceptance_scope=('formal full requires full mode + complete + baseline protocol + '
                          'historical D5-all27 and D1-A old-bank parity + bank membership + '
                          'all raw/D1A metric non-degradation checks (including bad_pose_total) + '
                          'separate proposal coverage pass and selector contribution pass'),
        selector_contract=dict(
            scorer_version=D1D_SCORER_VERSION,
            d5_component_version=D5_SCORER_VERSION,
            d1a_component_version=D1A_SCORER_VERSION,
            d5_obj_sel=D5_OBJ_SEL, d5_obj_search=D5_OBJ_SEARCH,
            d5_search_weight=D5_SEARCH_WEIGHT, d5_sg=D5_SG, d5_st=D5_ST,
            proposal_slots=int(D1D_PROPOSAL_SLOTS),
            interleave_stream='D4_0, SP_0, D4_1, SP_1, ...; anchor first',
            dedup_atol=float(D1D_DEDUP_ATOL),
            dedup_rule='skip candidate numerically identical to retained (max abs diff <= atol, rtol=0); duplicates never vote/cover',
            underfill_rule='stream exhaustion leaves legal underfill; no fabricated proposal',
            budget_accounting='all 13 D4 + n_SP generated/visible proposals counted; retain <=13 proposal slots + anchor (<=14 poses)',
            weights={k: float(v) for k, v in D1D_WEIGHTS.items()},
            channel_order=list(D1D_CHANNEL_ORDER),
            source_rep=D1D_SOURCE_REP, target_rep=D1D_TARGET_REP,
            normal_kernel_kappas=[float(k) for k in KERNEL_KAPPAS],
            normal_subsample=int(NORMAL_SUBSAMPLE), normal_seed=int(SUBSAMPLE_SEED),
            lambda_rot_d1a=float(LAMBDA_ROT),
            nn_subsample=int(D1D_NN_SUBSAMPLE), nn_seed=int(D1D_NN_SEED),
            nn_rule='source/target cache normal sample; nearest neighbor under T; weighted |normal dot| alignment',
            zscore_std_eps=float(D1D_ZSCORE_STD_EPS),
            weight_cancel_eps=float(WEIGHT_CANCEL_EPS),
            combination=('per-bank population zscore each channel; weighted sum '
                         + str({k: float(v) for k, v in D1D_WEIGHTS.items()})
                         + '; argmax; candidate-order tie (anchor first)'),
            nonfinite='fails feature stage/pair explicitly; never silently drops candidates',
            candidate_se3_check='strict finite SE(3) per candidate',
            extra_refinement=False, threshold=False, GT_in_selection=False,
            output_pose='original selected candidate T unchanged',
            exploration_disclosure=('weights/channels/interleave retained-slot rule were explored on '
                                   '7Scenes full exploratory features before this frozen run; '
                                   'formal run is a frozen re-run, not an unbiased independent confirmation'),
        ),
        protocol_note='AGENTS.md unified v2; pose-only IR/FMR=N/A; fixed manifest denominator; GT only offline',
        full_mode=bool(full_mode), smoke_mode=bool(a.smoke),
        selection_wall_sec=float(sel_wall), jobs=int(a.jobs),
        environment=environment_fingerprint(),
        code_versions=dict(D1D_SCORER_VERSION=D1D_SCORER_VERSION,
                           D1A_SCORER_VERSION=D1A_SCORER_VERSION,
                           D5_SCORER_VERSION=D5_SCORER_VERSION,
                           REP_SYSTEM_VERSION=REP_SYSTEM_VERSION,
                           D1D3_IMPL=D1D3_IMPL),
        code_fingerprints=code_files,
    )

    out = dict(
        meta=meta,
        summary=dict(freereg_raw_reference=raw_ref_summary,
                     d1a_reference=d1a_ref_summary,
                     tf_global_v2_baseline=summary_base,
                     old_bank_d5=summaries['old_d5'],
                     old_bank_d1a=summaries['old_d1a'],
                     old_bank_multiev=summaries['old_multiev'],
                     new_bank_d5=summaries['new_d5'],
                     new_bank_d1a=summaries['new_d1a'],
                     new_bank_multiev=summary_main,
                     all27_bank_d5_t0=summaries['all27_d5']),
        proposal_coverage=proposal_coverage,
        selector_checks_vs_new_bank_d5=selector_checks,
        selector_contribution_pass=bool(selector_contribution_pass),
        proposal_contribution_pass=bool(proposal_contribution_pass),
        selection_stats=dict(
            main_role_counts=dict(main_role_counts),
            main_anchor_chosen=int(main_role_counts.get('anchor', 0)),
            main_d4_chosen=int(main_role_counts.get('d4', 0)),
            main_sp_chosen=int(main_role_counts.get('sp', 0)),
            n_underfill_new=int(n_underfill_new),
            n_duplicate_skipped_total=int(dup_skipped_total),
            n_pairs_with_duplicate_skipped=int(dup_pairs),
            n_unretained_proposals_total=int(unretained_total),
            n_generated_proposals_min=summary_main.get('n_generated_proposals_min'),
            n_generated_proposals_max=summary_main.get('n_generated_proposals_max'),
            n_bank_candidates_min=summary_main.get('n_bank_candidates_min'),
            n_bank_candidates_max=summary_main.get('n_bank_candidates_max'),
            n_old_sp_candidates_min=summary_main.get('n_sp_candidates_min'),
            n_old_sp_candidates_max=summary_main.get('n_sp_candidates_max'),
            n_d4_candidates_min=summary_main.get('n_d4_candidates_min'),
            n_d4_candidates_max=summary_main.get('n_d4_candidates_max'),
            n_switch_new_bank_d5_to_multiev=n_switch_d5_to_main,
        ),
        checks=checks,
        checks_vs_freereg_raw=meta['checks_vs_freereg_raw'],
        checks_vs_d1a_reference=meta['checks_vs_d1a_reference'],
        metric_checks_pass=metric_checks_pass,
        acceptance=dict(passed=acceptance_pass,
                        failed_checks=acceptance_failed_checks,
                        full_mode=bool(full_mode),
                        evaluation_complete=bool(complete),
                        baseline_protocol_ok=bool(baseline_protocol_ok),
                        historical_d5_ok=bool(hist_d5['passed']),
                        historical_d1a_ok=bool(hist_d1a['passed']),
                        proposal_contribution_pass=bool(proposal_contribution_pass),
                        selector_contribution_pass=bool(selector_contribution_pass),
                        proposal_pass_distinct_from_selector=('proposal_contribution_pass is the '
                                                              'offline proposal-coverage flag; selector_contribution_pass '
                                                              'is main vs new_bank_d5; both required for D1-D acceptance')),
        comparisons=comparisons,
        valid_pose_diagnostics=dict(
            n_valid_main=int(len(ids) - len(main_invalid_ids)),
            n_valid_all27_t0=int(len(ids) - len(t0_invalid_ids)),
            main_invalid_ids=main_invalid_ids,
            t0_invalid_ids=t0_invalid_ids,
            valid_loss_ids=valid_loss_ids,
        ),
        common_valid_sensitivity=common_sensitivity,
        timing=dict(
            selection_wall_sec=float(sel_wall), jobs=int(a.jobs),
            worker_latency_sec_mean_in_parallel_pool=summary_main.get('selection_sec_mean'),
            worker_latency_sec_median_in_parallel_pool=summary_main.get('selection_sec_median'),
            derived_pairs_per_sec_from_worker_latency_mean=(
                (1.0 / summary_main['selection_sec_mean'])
                if summary_main.get('selection_sec_mean') and summary_main['selection_sec_mean'] > 0 else None),
            selection_pairs_per_sec_parallel_wall_full_workload=(
                float(len(ids)) / float(sel_wall) if sel_wall > 0 else None),
            full_pool_attribution_workload=dict(
                mean_sec=timing_mean,
                median_sec=timing_median,
                description='five channels scored on all 24-27 candidate poses for 2x2 attribution and backend parity checks'),
            retained_bank_main_verifier=dict(
                mean_total_sec=timing_mean.get('retained_bank_main_verifier_total_sec'),
                median_total_sec=timing_median.get('retained_bank_main_verifier_total_sec'),
                channel_breakdown_sec_mean={
                    'd5_load_plus_score': (timing_mean.get('d5_objectives_load_sec', 0.0) +
                                           timing_mean.get('d5_score_retained_sec', 0.0)),
                    'rot_normals_load_plus_score': (timing_mean.get('rot_normals_load_sec', 0.0) +
                                                    timing_mean.get('rot_score_retained_sec', 0.0)),
                    'fixedfield_load_build_score': (timing_mean.get('fixedfield_load_inputs_sec', 0.0) +
                                                    timing_mean.get('fixedfield_build_rep_sec', 0.0) +
                                                    timing_mean.get('fixedfield_score_retained_sec', 0.0)),
                    'nn_cache_sample_tree_score': (timing_mean.get('nn_cache_load_sec', 0.0) +
                                                   timing_mean.get('nn_sample_prepare_sec', 0.0) +
                                                   timing_mean.get('nn_tree_build_sec', 0.0) +
                                                   timing_mean.get('nn_score_retained_sec', 0.0)),
                    'selector_combine': timing_mean.get('selector_combine_new_multiev_sec', 0.0),
                },
                description=('replay of retained-bank scoring on the same already-loaded representations/'
                             'caches/tree; reported separately from full-pool attribution timing')),
            archived_proposal_generation_costs=archived_generation_costs,
            note=('NOT end-to-end FPS. Selection timings are measured inside parallel worker pool '
                  'jobs; full-pool attribution scores 24-27 poses, while retained_bank_main_verifier '
                  'replays scoring on the retained <=14 bank using the same loaded reps/caches/tree. '
                  'Proposal generation is read from frozen proposal caches; archived D4 row time_s '
                  'and SP row sec are reported separately and are not re-timed in this run. '
                  'derived_pairs_per_sec is 1/worker-latency, not a serial benchmark.'),
        ),
        rows=out_rows,
    )
    outp = ROOT / a.out
    outp.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = outp.with_name(outp.name + '.tmp')
    with open(tmp_out, 'w') as f:
        json.dump(out, f, indent=1, allow_nan=False)
    os.replace(tmp_out, outp)

    brief_keys = ('n', 'n_valid_pairs', 'RR', 'bad_pose_total', 'bad_pose_rate',
                  'RRE_mean', 'RRE_median', 'RTE_mean', 'RTE_median',
                  'RRE_lt5_count', 'RRE_lt10_count', 'RRE_lt5_rate', 'RRE_lt10_rate')
    brief = {k: {kk: v.get(kk) for kk in brief_keys if kk in v}
             for k, v in out['summary'].items()}
    print(json.dumps(dict(
        evaluation_complete=complete, n_eval_errors=len(eval_errors),
        protocol_bad=proto_bad,
        historical_d5_passed=hist_d5['passed'],
        historical_d1a_passed=hist_d1a['passed'],
        bank_membership_passed=(len(bank_mismatch_ids) == 0),
        main_failures=len(main_failure_ids), feature_failures=len(feature_failure_ids),
        d5_failures=len(d5_failure_ids),
        summary=brief,
        selection_stats=out['selection_stats'],
        checks=checks, selector_checks_vs_new_bank_d5=selector_checks,
        selector_contribution_pass=selector_contribution_pass,
        proposal_contribution_pass=proposal_contribution_pass,
        proposal_coverage=proposal_coverage,
        metric_checks_pass=metric_checks_pass,
        acceptance_pass=acceptance_pass,
        acceptance_failed_checks=acceptance_failed_checks,
        timing=out['timing'],
        common_valid_sensitivity=common_sensitivity,
    ), indent=1), flush=True)
    print('SAVED', outp, flush=True)
    raise SystemExit(0 if (complete and acceptance_pass) else (0 if (complete and not full_mode) else 3))


if __name__ == '__main__':
    main()
