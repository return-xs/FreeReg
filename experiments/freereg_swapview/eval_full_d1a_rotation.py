"""Evaluate the frozen D1-A rotation-evidence selector on approved splits.

Phase 1 (selection, no GT/depth): frozen bank = TF-Global V2 default top1 anchor
+ SP slots (dense_grid+raw only). D5 channel is computed independently first
(T0 = D5 top1); rotation channel errors only fail D1-A, never erase T0.
Phase 2 (offline isolated): unified AGENTS.md v2 protocol, fixed denominator,
baseline protocol cross-check, historical T0 score/index/T/metric parity, bank
membership checks, valid-pose protection and common-valid sensitivity.

Formal acceptance requires full mode + complete evaluation + zero contract/eval
errors + passed baseline protocol + passed historical T0 check + all frozen
input/version checks + metric inequalities. Smoke mode can never pass formal
acceptance.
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
    build_candidate_bank, load_rotation_normals, select_d1a_rotation_from_bank,
)
from experiments.freereg_swapview.eval_full_representation_compare import (
    VARIANT_SPECS, check_rep_meta_top, check_rep_row, load_rows,
    invalid_metric, valid_metric, summarize, wl,
)
from experiments.freereg_coarsepose.eval_agreement_v2 import eval_ours_pair, valid_T
from experiments.freereg_swapview.analyze_global_trajectory import _S4

FIXED_VARIANT = 'dense_grid+raw'
MIN_SP_SLOTS = 10
EXPECTED_REP_SYSTEM = 'structure_representations_v2'
EXPECTED_D1D3_IMPL = 'd1d3_core.local_features+plane_mixture+continuous_edge_field_v1'
EXPECTED_D1A_VERSION = 'd1a_multiscale_normal_zadd_v1_20261220'
EXPECTED_D5_VERSION = 'anchor_d5_common_tfglobal_v2_v2'

# Approved frozen input files (path relative to ROOT, sha256) for the only
# formal scenarios; any other bank/manifest/reference is blocked before run.
APPROVED_INPUTS = {
    '7scenes_full': dict(dataset='7scenes', n=2629, smoke=False, files={
        'pairs_file': ('output/freereg_coarsepose/manifests/7scenes_test_matchable_overlap50.json', '70e33ed1608ab0aacf756a2212cbb32b04c16c0cd8776c2df6f2fc78b1cdee1e'),
        'sp_candidates': ('output/freereg_swapview/structural_full_7s_rep_dense_grid_raw.json', '5324ab7e97dcdd16b3492d1f6522e887309e3bf586f85a2b60b2c19dbbe9617b'),
        'anchor_file': ('output/freereg_coarsepose/7scenes/TF_GLOBAL_CONF_ADAP_V2.json', '43e8a1d37f6cef5785d77f72fed6498d09ee52373d7db8ad60da87db7d15228b'),
        'baseline_compare_json': ('output/freereg_coarsepose/7scenes/compare_7scenes_test_overlap50_agreement_v2_conf_adap_v2.json', '5a2eeb2d4006563ef3de0591fbec1e20e3854c04a92f3052723a9e16c0687502'),
        'reference_anchor_d5_json': ('output/freereg_swapview/full_eval_anchor_d5_7s.json', 'f54120f7e16aaa66adf34fd70ab27dd7d71674d5aefb882bc130b5886211bb37'),
    }),
    'scannet_full': dict(dataset='scannet', n=551, smoke=False, files={
        'pairs_file': ('output/freereg_coarsepose/manifests/scannet_test_matchable_overlap50.json', 'c4d5acfb4b5203b108d84f1e08a5e1f6a834a2e89c402aa17add08f7b012331c'),
        'sp_candidates': ('output/freereg_swapview/structural_full_scannet551_rep_dense_grid_raw.json', '0a43dd351f7d539f8809141c5ea463ddd56b876934f900dbf52c05d74cdf8671'),
        'anchor_file': ('output/freereg_coarsepose/scannet_2d3d/TF_GLOBAL_CONF_ADAP_V2.json', '05be392d35676f302192f9996c2139e1e3739e12207d88da544af2a7c77ab546'),
        'baseline_compare_json': ('output/freereg_coarsepose/scannet_2d3d/compare_scannet_test_overlap50_agreement_v2_conf_adap_v2.json', 'ff49c9550f04b4ebc1a9d73b0c6f7fe61b3ddcbcc0b376fa17a4cd757c4bc3cd'),
        'reference_anchor_d5_json': ('output/freereg_swapview/full_eval_anchor_d5_scannet.json', '7134d1e5b028606a1ff010ac0e26f2e8cd1aecbc370ab5a280588ae984145110'),
    }),
    '7scenes_val_confirmation': dict(dataset='7scenes', n=322, smoke=False,
        allow_noncanonical_manifest=True, require_reference_t0=False,
        require_baseline_compare=True, require_cache_manifest=True,
        cache_base='output/freereg_swapview/d1a_val_confirm/base',
        n_src=244, n_tgt=246, files={
        'pairs_file': ('output/freereg_coarsepose/manifests/7scenes_val_subset300_overlap50.json', 'd2ce080917b13fd6905f40ec5e56806bbdb57f52ab069d6b4076e6d3123cfafe'),
        'sp_candidates': ('output/freereg_swapview/val_confirm_sp_rep_dense_grid_raw.json', '15ea9ab470bc706837d1b6e96a69c944334a95b8b4dfd155ed3efa9ae2e508a1'),
        'anchor_file': ('output/freereg_swapview/d1a_val_confirm/anchor_tf_global_v2_val.json', '55c7f46c042f42e0b0a72bd95c725e9c990a4c6630ad9ac172d44d7dcc3e371e'),
        'baseline_compare_json': ('output/freereg_swapview/d1a_val_confirm/compare_val_overlap50_agreement_v2_anchor.json', 'a76c1ef4a22f3de10513694ff6c8686283db3b5639e0ffe32ac630d835695ae9'),
        'cache_manifest': ('output/freereg_swapview/d1a_val_confirm/cache_manifest.json', 'aeec549735fe8b8f7a2583102d0ec286db35d272ee24f0b3875cd0b93bcd4a51'),
    }),
    '7scenes_dev56_smoke': dict(dataset='7scenes', n=56, smoke=True, files={
        'pairs_file': ('output/freereg_swapview/independent_pairs.json', '573dd13292144f1a6821311d91004e8b70a06c484fa1b10e052c3776984855be'),
        'sp_candidates': ('output/freereg_swapview/structural_ind56_rep_dense_grid_raw.json', 'eff627d1f506709c0d64b7af10cdc0c03f3606980f5f4ee34fdc03666bcb638a'),
        'anchor_file': ('output/freereg_coarsepose/7scenes/TF_GLOBAL_CONF_ADAP_V2.json', '43e8a1d37f6cef5785d77f72fed6498d09ee52373d7db8ad60da87db7d15228b'),
        'reference_anchor_d5_json': ('output/freereg_swapview/anchor_d5_dev56.json', '5e7d071e53df068bc7828cefdff2233d0400fe70721c36eedfaf84fa90c87450'),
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


def _lt_strict(a, b, eps=1e-12):
    return bool(_is_num(a) and _is_num(b) and float(a) < float(b) - eps)


def _delta(a, b):
    if not (_is_num(a) and _is_num(b)):
        return None
    return float(a) - float(b)


def _empty_summary():
    return dict(n=0, n_scenes=0, n_valid_pairs=0, IR=None, FMR=None, RR=None,
                RRE_mean=None, RRE_median=None, RTE_mean=None, RTE_median=None,
                bad_pose_rate=None, bad_pose_total=0, RRE_lt5_count=0,
                RRE_lt10_count=0, RRE_lt5_rate=None, RRE_lt10_rate=None,
                per_scene=[])


def _safe_summarize(metrics, ids, scenes):
    if not ids:
        return _empty_summary()
    return summarize(metrics, ids, scenes)


def _init_worker(dataset, anchor_file, sp_file, pairs_file=None, cache_base=None):
    _G['dataset'] = dataset
    if pairs_file:
        pf = json.load(open(ROOT / pairs_file if not os.path.isabs(pairs_file) else pairs_file))
        _G['man'] = {p['pair_id']: p for p in pf['pairs']}
    else:
        _G['man'] = load_manifest(dataset)
    _G['cache_base'] = cache_base
    _G['anchor_rows'], _ = load_rows(anchor_file, 'anchor')
    _G['sp_rows'], _ = load_rows(sp_file, 'sp')


def _one_pair(pid):
    """Phase-1 selection only: D5 and rotation branches isolated; no GT read."""
    t0 = time.perf_counter()
    rec = dict(pair_id=pid, ok_d5=False, d5_error=None, d5_selection=None,
               ok_d1a=False, d1a_error=None, d1a_selection=None,
               sel_sec=0.0, n_sp_candidates=0, pool_underfill=False,
               bank_consistency_ok=False, bank_consistency_error=None)
    ds = _G['dataset']; row = _G['man'][pid]
    sp_Ts = []
    Ts = []
    try:
        ar = _G['anchor_rows'].get(pid)
        if ar is None or ar.get('error') or ar.get('T') is None:
            raise ValueError('missing/error anchor candidate')
        T_anchor = np.asarray(ar['T'], dtype=np.float64)
        if not valid_T(T_anchor):
            raise ValueError('invalid anchor SE(3)')
        sp_row = _G['sp_rows'].get(pid)
        if not isinstance(sp_row, dict):
            raise ValueError('missing/malformed SP candidate row')
        cs = sp_row.get('candidates')
        if not isinstance(cs, list):
            raise ValueError('malformed SP candidates list')
        sp_Ts = [np.asarray(c['T'], dtype=np.float64) for c in cs]
        rec['n_sp_candidates'] = len(sp_Ts)
        rec['pool_underfill'] = bool(len(sp_Ts) < 13)
        Ts, roles, sources, ranks = build_candidate_bank(
            T_anchor, sp_Ts, include_anchor=True, include_sp=True)
        obj_search, obj_sel = make_d5_objectives(ds, row, base=_G.get('cache_base'))
        d5_res = score_candidates_d5(
            T_anchor, sp_Ts, include_anchor=True, include_d4=False, include_sp=True,
            dataset=ds, row=row, objectives=(obj_search, obj_sel))
        if len(d5_res.get('candidate_scores', [])) != len(Ts):
            raise ValueError('D5 candidate bank size mismatch')
        # verify selected T is the original bank member
        si = int(d5_res['selected_index'])
        if not (0 <= si < len(Ts)) or not np.allclose(
                np.asarray(d5_res['T'], float), Ts[si], atol=1e-9, rtol=0):
            raise ValueError('D5 selected T not equal original bank T')
        rec['ok_d5'] = True
        rec['d5_selection'] = d5_res
        rec['bank_consistency_ok'] = True
    except Exception as e:
        rec['d5_error'] = 'd5_selection_exception:' + repr(e)
        rec['sel_sec'] = float(time.perf_counter() - t0)
        return rec

    try:
        normals = load_rotation_normals(ds, row, base=_G.get('cache_base'))
        d1a_res = select_d1a_rotation_from_bank(
            Ts, rec['d5_selection']['candidate_scores'], normals)
        d1a_res.update(dict(
            candidate_roles=roles, candidate_sources=sources, candidate_ranks=ranks,
            candidate_scores=rec['d5_selection']['candidate_scores'],
            candidate_rotation_scores=d1a_res['candidate_rotation_scores'],
            selected_role=roles[int(d1a_res['selected_index'])],
            selected_source=sources[int(d1a_res['selected_index'])],
            selected_rank=int(ranks[int(d1a_res['selected_index'])]),
            d5_top1_role=roles[int(d1a_res['d5_top1_index'])],
            d5_top1_source=sources[int(d1a_res['d5_top1_index'])],
            d5_top1_rank=int(ranks[int(d1a_res['d5_top1_index'])]),
            d5_top1_score=float(rec['d5_selection']['candidate_scores'][int(d1a_res['d5_top1_index'])]),
            anchor_score=float(rec['d5_selection']['candidate_scores'][0]),
            n_sp_candidates=len(sp_Ts),
        ))
        si = int(d1a_res['selected_index'])
        if not (0 <= si < len(Ts)) or not np.allclose(
                np.asarray(d1a_res['T'], float), Ts[si], atol=1e-9, rtol=0):
            raise ValueError('D1A selected T not equal original bank T')
        rec['ok_d1a'] = True
        rec['d1a_selection'] = d1a_res
    except Exception as e:
        rec['ok_d1a'] = False
        rec['d1a_error'] = 'd1a_selection_exception:' + repr(e)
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


def _load_reference_t0(path):
    d = json.load(open(path))
    rows = d.get('rows')
    if rows is None:
        rows = d.get('records')
    if not isinstance(rows, list):
        raise ValueError('reference T0 JSON has no rows/records')
    out = {}
    for r in rows:
        pid = r.get('pair_id')
        if pid in out:
            raise ValueError('duplicate pair_id in reference T0')
        sel = (r.get('anchor_d5') or {}).get('selection') if isinstance(r.get('anchor_d5'), dict) else None
        met = (r.get('anchor_d5') or {}).get('metric') if isinstance(r.get('anchor_d5'), dict) else None
        out[pid] = (sel, met)
    return out, {k: v for k, v in d.items() if k not in ('rows', 'records')}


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
    extra = []
    if getattr(a, 'baseline_compare_json', None) and 'baseline_compare_json' not in spec['files']:
        extra.append('unexpected baseline_compare_json for smoke scenario')
    if scenario == '7scenes_dev56_smoke' and getattr(a, 'baseline_compare_json', None):
        failures.append('smoke scenario must not use baseline_compare_json')
    return failures, fingerprints


def _verify_cache_manifest(manifest_path, expected_base_rel, expected_n_src, expected_n_tgt):
    failures = []
    p = ROOT / manifest_path if not os.path.isabs(manifest_path) else Path(manifest_path)
    if not p.is_file():
        return ['cache_manifest missing: ' + str(manifest_path)], dict(passed=False)
    d = json.load(open(p))
    base_abs = str((ROOT / expected_base_rel).resolve())
    if d.get('stage') != 'caches':
        failures.append('cache_manifest bad stage')
    if d.get('n_src') != int(expected_n_src) or d.get('n_tgt') != int(expected_n_tgt):
        failures.append(f'cache_manifest counts mismatch {d.get("n_src")}/{d.get("n_tgt")}')
    files = d.get('files')
    if not isinstance(files, list):
        failures.append('cache_manifest files missing')
        files = []
    n_checked = 0; mismatches = []
    for rec in files:
        rel = rec.get('path'); sha = rec.get('sha256')
        fp = ROOT / rel if rel and not os.path.isabs(rel) else Path(rel or '')
        if not rel or not fp.is_file():
            mismatches.append(str(rel)); continue
        if not str(fp.resolve()).startswith(base_abs + os.sep):
            mismatches.append('outside_base:' + str(rel)); continue
        try:
            h = hashlib.sha256(fp.read_bytes()).hexdigest()
        except Exception:
            mismatches.append('read_error:' + str(rel)); continue
        n_checked += 1
        if h != sha:
            mismatches.append(str(rel))
    if len(files) != int(expected_n_src) + int(expected_n_tgt):
        failures.append(f'cache_manifest file count {len(files)} != {int(expected_n_src)+int(expected_n_tgt)}')
    if mismatches:
        failures.append(f'cache_manifest mismatches {len(mismatches)} first={mismatches[:3]}')
    out = dict(passed=(len(failures) == 0), n_files=len(files), n_checked=n_checked,
               mismatches=len(mismatches), base=expected_base_rel)
    return failures, out


def _check_versions():
    failures = []
    if D1A_SCORER_VERSION != EXPECTED_D1A_VERSION:
        failures.append(f'D1A_SCORER_VERSION={D1A_SCORER_VERSION!r} != {EXPECTED_D1A_VERSION!r}')
    if D5_SCORER_VERSION != EXPECTED_D5_VERSION:
        failures.append(f'D5_SCORER_VERSION={D5_SCORER_VERSION!r} != {EXPECTED_D5_VERSION!r}')
    if REP_SYSTEM_VERSION != EXPECTED_REP_SYSTEM:
        failures.append(f'REP_SYSTEM_VERSION={REP_SYSTEM_VERSION!r} != {EXPECTED_REP_SYSTEM!r}')
    if D1D3_IMPL != EXPECTED_D1D3_IMPL:
        failures.append(f'D1D3_IMPL={D1D3_IMPL!r} != {EXPECTED_D1D3_IMPL!r}')
    return failures


def _build_sp_contract(ids, sp_rows, srep, trep, proxy, expected_proxy, min_slots=MIN_SP_SLOTS):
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


def _metric_checks(summary_d1a, summary_t0, summary_base, n_ids, n_d1a_invalid):
    checks_vs_t0 = dict(
        RR_nonweaker=_ge(summary_d1a.get('RR'), summary_t0.get('RR')),
        RRE_mean_strictly_improved=_lt_strict(summary_d1a.get('RRE_mean'), summary_t0.get('RRE_mean')),
        RRE_median_strictly_improved=_lt_strict(summary_d1a.get('RRE_median'), summary_t0.get('RRE_median')),
        RTE_mean_nonweaker=_le(summary_d1a.get('RTE_mean'), summary_t0.get('RTE_mean')),
        RTE_median_nonweaker=_le(summary_d1a.get('RTE_median'), summary_t0.get('RTE_median')),
        valid_pairs_nonreduced=bool(
            _is_num(summary_d1a.get('n_valid_pairs')) and _is_num(summary_t0.get('n_valid_pairs'))
            and int(summary_d1a['n_valid_pairs']) > 0
            and int(summary_d1a['n_valid_pairs']) >= int(summary_t0['n_valid_pairs'])),
        d1a_all_pairs_valid=bool(int(n_d1a_invalid) == 0),
    )
    checks_vs_baseline = dict(
        RR_nonweaker=_ge(summary_d1a.get('RR'), summary_base.get('RR')),
        RRE_mean_nonweaker=_le(summary_d1a.get('RRE_mean'), summary_base.get('RRE_mean')),
        RRE_median_nonweaker=_le(summary_d1a.get('RRE_median'), summary_base.get('RRE_median')),
        RTE_mean_nonweaker=_le(summary_d1a.get('RTE_mean'), summary_base.get('RTE_mean')),
        RTE_median_nonweaker=_le(summary_d1a.get('RTE_median'), summary_base.get('RTE_median')),
        valid_pairs_nonreduced=bool(
            _is_num(summary_d1a.get('n_valid_pairs')) and _is_num(summary_base.get('n_valid_pairs'))
            and int(summary_d1a['n_valid_pairs']) > 0
            and int(summary_d1a['n_valid_pairs']) >= int(summary_base['n_valid_pairs'])),
    )
    checks = {('vs_t0.' + k): bool(v) for k, v in checks_vs_t0.items()}
    checks.update({('vs_baseline.' + k): bool(v) for k, v in checks_vs_baseline.items()})
    return checks_vs_t0, checks_vs_baseline, checks


def _deltas_safe(summary_d1a, summary_t0, summary_base):
    def _bd(a, b, sa, sb):
        if (_is_num(a) and _is_num(b) and int(sa.get('n') or 0) > 0 and
                int(sb.get('n') or 0) > 0):
            return int(a - b)
        return None
    return dict(
        d1a_minus_t0=dict(
            RR=_delta(summary_d1a.get('RR'), summary_t0.get('RR')),
            RRE_mean=_delta(summary_d1a.get('RRE_mean'), summary_t0.get('RRE_mean')),
            RRE_median=_delta(summary_d1a.get('RRE_median'), summary_t0.get('RRE_median')),
            RTE_mean=_delta(summary_d1a.get('RTE_mean'), summary_t0.get('RTE_mean')),
            RTE_median=_delta(summary_d1a.get('RTE_median'), summary_t0.get('RTE_median')),
            bad_pose_total=_bd(summary_d1a.get('bad_pose_total'), summary_t0.get('bad_pose_total'), summary_d1a, summary_t0),
        ),
        d1a_minus_baseline=dict(
            RR=_delta(summary_d1a.get('RR'), summary_base.get('RR')),
            RRE_mean=_delta(summary_d1a.get('RRE_mean'), summary_base.get('RRE_mean')),
            RRE_median=_delta(summary_d1a.get('RRE_median'), summary_base.get('RRE_median')),
            RTE_mean=_delta(summary_d1a.get('RTE_mean'), summary_base.get('RTE_mean')),
            RTE_median=_delta(summary_d1a.get('RTE_median'), summary_base.get('RTE_median')),
            bad_pose_total=_bd(summary_d1a.get('bad_pose_total'), summary_base.get('bad_pose_total'), summary_d1a, summary_base),
        ),
    )


def _historical_check_summary(ref_t0, ids):
    return dict(pair_set_equal=(set(ref_t0) == set(ids)) if ref_t0 is not None else False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=['7scenes', 'scannet'])
    ap.add_argument('--pairs-file', required=True)
    ap.add_argument('--variant', default=FIXED_VARIANT)
    ap.add_argument('--sp-candidates', required=True)
    ap.add_argument('--anchor-file', required=True)
    ap.add_argument('--baseline-compare-json', default=None)
    ap.add_argument('--reference-anchor-d5-json', default=None)
    ap.add_argument('--cache-manifest', default=None,
                    help='approved cache manifest (required for new-split confirmation)')
    ap.add_argument('--cache-base', default=None,
                    help='approved cache base relative to ROOT (required for new-split confirmation)')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--jobs', type=int, default=12)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    global_failures = []
    if a.variant != FIXED_VARIANT:
        global_failures.append(f'frozen D1-A requires variant={FIXED_VARIANT!r}, got {a.variant!r}')
    full_mode = not a.smoke
    global_failures += _check_versions()

    pf = json.load(open(ROOT / a.pairs_file))
    ids = [r['pair_id'] for r in pf['pairs']]
    if len(ids) != len(set(ids)):
        global_failures.append('duplicate manifest pair ids')
    scenario = None
    for sc, spec in APPROVED_INPUTS.items():
        if (spec['dataset'] == a.dataset and spec['n'] == len(ids) and
                bool(spec.get('smoke', False)) == bool(a.smoke)):
            scenario = sc
            break
    spec = APPROVED_INPUTS.get(scenario, {}) if scenario else {}
    man_canonical = load_manifest(a.dataset)
    allow_noncanonical = bool(spec.get('allow_noncanonical_manifest', False))
    if scenario is None:
        global_failures.append(f'not an approved frozen input scenario (dataset={a.dataset}, n={len(ids)}, smoke={a.smoke})')
        approved_fp = {}
        man = man_canonical
    else:
        man = ({p['pair_id']: p for p in pf['pairs']} if allow_noncanonical else man_canonical)
        if any(p not in man for p in ids):
            global_failures.append('manifest ids missing from canonical manifest')
        if full_mode and not allow_noncanonical and (set(ids) != set(man.keys()) or len(ids) != len(man)):
            global_failures.append('full mode requires canonical full manifest')
        af, approved_fp = _check_approved_inputs(scenario, a)
        global_failures += af
        if int(spec.get('n')) != len(ids):
            global_failures.append('approved scenario n mismatch')
        if full_mode and spec.get('require_baseline_compare', True) and not a.baseline_compare_json:
            global_failures.append('full mode requires --baseline-compare-json')
        if spec.get('require_reference_t0', True) and not a.reference_anchor_d5_json:
            global_failures.append('approved scenario requires --reference-anchor-d5-json')
        if spec.get('require_cache_manifest', False):
            if not a.cache_manifest:
                global_failures.append('approved scenario requires --cache-manifest')
            if not a.cache_base:
                global_failures.append('approved scenario requires --cache-base')
            elif spec.get('cache_base') and os.path.normpath(a.cache_base) != os.path.normpath(spec['cache_base']):
                global_failures.append(f"cache_base={a.cache_base!r} != approved {spec.get('cache_base')!r}")
            if a.cache_manifest and spec.get('cache_base'):
                cmf, cm_meta = _verify_cache_manifest(
                    a.cache_manifest, spec['cache_base'], spec.get('n_src', 244), spec.get('n_tgt', 246))
                global_failures += cmf
                approved_fp['cache_manifest_check'] = cm_meta
    if global_failures:
        outp = ROOT / a.out
        outp.parent.mkdir(parents=True, exist_ok=True)
        json.dump(dict(meta=dict(result='BLOCKED_CONFIGURATION_FAILURE',
                                 global_failures=global_failures,
                                 approved_input_fingerprints=approved_fp,
                                 code_versions=dict(D1A_SCORER_VERSION=D1A_SCORER_VERSION,
                                                    D5_SCORER_VERSION=D5_SCORER_VERSION,
                                                    REP_SYSTEM_VERSION=REP_SYSTEM_VERSION,
                                                    D1D3_IMPL=D1D3_IMPL)),
                       rows=[]), open(outp, 'w'), indent=1)
        print('BLOCKED', json.dumps(global_failures, indent=1))
        raise SystemExit(2)

    srep, trep, proxy, expected_proxy = VARIANT_SPECS[FIXED_VARIANT]
    scenes = {p: man[p]['scene'] for p in ids}

    # SP candidate contract (strict checks; contract failures propagate to invalid metric rows)
    sp_rows, sp_top = load_rows(a.sp_candidates, 'sp candidates')
    te = check_rep_meta_top(sp_top, a.dataset, srep, trep, proxy, ids)
    if te:
        global_failures += ['sp: ' + x for x in te]
    if set(sp_rows) != set(ids):
        global_failures.append(f'sp: pair set mismatch {len(sp_rows)} vs {len(ids)}')
    sp_contract = _build_sp_contract(
        ids, sp_rows, srep, trep, proxy, expected_proxy, MIN_SP_SLOTS)

    # Anchor/default provenance contract
    anchor_rows, anchor_meta = load_rows(a.anchor_file, 'anchor')
    if full_mode and set(anchor_rows) != set(ids):
        global_failures.append(f'anchor: pair set mismatch {len(anchor_rows)} vs {len(ids)}')
    if anchor_meta.get('config') != 'TF_GLOBAL':
        global_failures.append(f"anchor: config={anchor_meta.get('config')!r} != 'TF_GLOBAL'")
    if anchor_meta.get('target_dir') != 'structural_cache/tgt_conf_adap_v2':
        global_failures.append(f"anchor: target_dir={anchor_meta.get('target_dir')!r} != 'structural_cache/tgt_conf_adap_v2'")
    if anchor_meta.get('complete') is not True:
        global_failures.append('anchor: complete is not True')
    if anchor_meta.get('n_pairs') is None or int(anchor_meta.get('n_pairs')) != len(anchor_rows):
        global_failures.append(f"anchor: n_pairs={anchor_meta.get('n_pairs')!r} missing or != records={len(anchor_rows)}")
    for pid in ids:
        ar = anchor_rows.get(pid)
        if not isinstance(ar, dict) or ar.get('error') or ar.get('T') is None or not valid_T(np.asarray(ar['T'], float)):
            global_failures.append(f'anchor: invalid/missing T {pid}')
            break

    compare_map = None
    if a.baseline_compare_json:
        cj = json.load(open(ROOT / a.baseline_compare_json))
        crows = cj.get('pairs', [])
        cids = [r['pair_id'] for r in crows]
        if len(cids) != len(set(cids)):
            raise SystemExit('duplicate pair ids in baseline compare json')
        compare_map = {r['pair_id']: r for r in crows}
        if full_mode and set(compare_map) != set(ids):
            global_failures.append('baseline compare coverage mismatch')

    ref_t0 = None
    if a.reference_anchor_d5_json:
        try:
            ref_t0, ref_meta = _load_reference_t0(a.reference_anchor_d5_json)
            if set(ref_t0) != set(ids):
                global_failures.append(f'reference T0 pair set mismatch {len(ref_t0)} vs {len(ids)}')
        except Exception as e:
            global_failures.append('reference T0 load failed: ' + repr(e))
    if global_failures:
        outp = ROOT / a.out
        outp.parent.mkdir(parents=True, exist_ok=True)
        json.dump(dict(meta=dict(result='BLOCKED_CONFIGURATION_FAILURE',
                                 global_failures=global_failures,
                                 approved_input_fingerprints=approved_fp,
                                 code_versions=dict(D1A_SCORER_VERSION=D1A_SCORER_VERSION,
                                                    D5_SCORER_VERSION=D5_SCORER_VERSION,
                                                    REP_SYSTEM_VERSION=REP_SYSTEM_VERSION,
                                                    D1D3_IMPL=D1D3_IMPL)),
                       rows=[]), open(outp, 'w'), indent=1)
        print('BLOCKED', json.dumps(global_failures, indent=1))
        raise SystemExit(2)

    # Phase 1: selection only (no GT)
    t_sel0 = time.time()
    worker_pairs_file = a.pairs_file if allow_noncanonical else None
    worker_cache_base = str(ROOT / spec['cache_base']) if spec.get('cache_base') else None
    with Pool(a.jobs, initializer=_init_worker,
              initargs=(a.dataset, a.anchor_file, a.sp_candidates,
                        worker_pairs_file, worker_cache_base)) as pool:
        sel_list = list(pool.imap_unordered(_one_pair, ids, chunksize=4))
    selection = {r['pair_id']: r for r in sel_list}
    sel_wall = time.time() - t_sel0

    contract_failures = {}
    d1a_failure_ids = []
    d1a_failure_details = {}
    for pid in ids:
        errs = list(sp_contract.get(pid, []))
        sel = selection.get(pid, {})
        if not sel.get('ok_d5'):
            errs.append('d5_selection:' + str(sel.get('d5_error', 'missing')))
        if errs:
            contract_failures[pid] = errs
        if not sel.get('ok_d1a'):
            d1a_failure_ids.append(pid)
            d1a_failure_details[pid] = str(sel.get('d1a_error', sel.get('d5_error', 'missing')))

    # Phase 2: offline isolated GT evaluation
    metrics_d1a, metrics_t0, metrics_base = {}, {}, {}
    eval_errors = []
    proto_checked = proto_passed = proto_bad = 0
    proto_failures = []
    out_rows = []
    # historical T0 comparison accumulators
    hist_required = bool(spec.get('require_reference_t0', True))
    hist = dict(required=hist_required,
                status=('required' if hist_required else 'not_applicable_new_split'),
                pair_set_equal=(True if ref_t0 is not None else (not hist_required)),
                n_reference=len(ref_t0) if ref_t0 else 0,
                n_checked_scores=0, n_checked_index=0, n_checked_T=0,
                n_checked_metric=0, score_mismatch_ids=[], role_source_mismatch_ids=[],
                index_mismatch_ids=[], T_mismatch_ids=[], metric_mismatch_ids=[],
                max_score_abs_diff=None)
    bank_mismatch_ids = []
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
            m_b = invalid_metric(err); m_t0 = invalid_metric(err); m_da = invalid_metric(err)
            metrics_base[pid] = m_b; metrics_t0[pid] = m_t0; metrics_d1a[pid] = m_da
            rec = selection.get(pid, {})
            o.update(tf_global_v2_baseline=m_b,
                     anchor_d5_d5top1_t0=dict(metric=m_t0, ok=False, error=err),
                     d1a_rotation=dict(metric=m_da, ok=False, error=err),
                     selection=rec)
            out_rows.append(o)
            continue

        # frozen TF-Global V2 baseline from anchor file, same evaluator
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
        if compare_map is not None:
            proto_checked += 1
            probs = _proto_problems((compare_map.get(pid) or {}).get('ours'), bm)
            if probs:
                proto_bad += 1
                if len(proto_failures) < 50:
                    proto_failures.append(dict(pair_id=pid, problems=probs))
            else:
                proto_passed += 1

        sel = selection.get(pid, {})
        if pid in sp_contract:
            err_txt = 'sp_contract:' + ','.join(sp_contract[pid])
            m_t0 = invalid_metric(err_txt)
            m_da = invalid_metric(err_txt)
            o.update(tf_global_v2_baseline=bm,
                     anchor_d5_d5top1_t0=dict(metric=m_t0, ok=False, error=err_txt),
                     d1a_rotation=dict(metric=m_da, ok=False, error=err_txt),
                     selection=sel)
            metrics_t0[pid] = m_t0; metrics_d1a[pid] = m_da
            out_rows.append(o)
            continue

        # T0 (D5 top1) independent of D1-A rotation channel
        t0_ok = bool(sel.get('ok_d5') and isinstance(sel.get('d5_selection'), dict))
        if not t0_ok:
            err_txt = str(sel.get('d5_error', 'missing d5_selection'))
            m_t0 = invalid_metric('d5_selection_error:' + err_txt)
        else:
            m_t0 = _metric_eval(sel['d5_selection'].get('T'), T_c2i, Q,
                                'd5_top1_t0', eval_errors, pid)
        # D1-A (rotation evidence); failure only affects D1-A
        d1a_ok = bool(sel.get('ok_d1a') and isinstance(sel.get('d1a_selection'), dict))
        if not d1a_ok:
            err_txt = str(sel.get('d1a_error', sel.get('d5_error', 'missing d1a_selection')))
            m_da = invalid_metric('d1a_selection_error:' + err_txt)
        else:
            m_da = _metric_eval(sel['d1a_selection'].get('T'), T_c2i, Q,
                                'd1a_rotation', eval_errors, pid)
        metrics_t0[pid] = m_t0; metrics_d1a[pid] = m_da
        o.update(tf_global_v2_baseline=bm,
                 anchor_d5_d5top1_t0=dict(metric=m_t0, ok=t0_ok,
                                          error=None if t0_ok else str(sel.get('d5_error'))),
                 d1a_rotation=dict(metric=m_da, ok=d1a_ok,
                                   error=None if d1a_ok else str(sel.get('d1a_error'))),
                 selection=sel)
        # historical T0 parity and bank membership
        if ref_t0 is not None:
            ref_sel, ref_metric = ref_t0.get(pid, (None, None))
            d5s = sel.get('d5_selection') if isinstance(sel.get('d5_selection'), dict) else None
            if d5s is None or ref_sel is None:
                hist['score_mismatch_ids'].append(pid)
            else:
                hist['n_checked_scores'] += 1
                ours = np.asarray(d5s.get('candidate_scores', []), float)
                refs = np.asarray(ref_sel.get('candidate_scores', []), float)
                if ours.shape != refs.shape:
                    hist['score_mismatch_ids'].append(pid)
                else:
                    md = float(np.max(np.abs(ours - refs))) if len(ours) else 0.0
                    hist['max_score_abs_diff'] = md if hist['max_score_abs_diff'] is None else max(hist['max_score_abs_diff'], md)
                    if md > 1e-8:
                        hist['score_mismatch_ids'].append(pid)
                hist['n_checked_index'] += 1
                if int(d5s.get('selected_index', -1)) != int(ref_sel.get('selected_index', -2)):
                    hist['index_mismatch_ids'].append(pid)
                if (d5s.get('selected_role') != ref_sel.get('selected_role') or
                        d5s.get('selected_source') != ref_sel.get('selected_source')):
                    hist['role_source_mismatch_ids'].append(pid)
                hist['n_checked_T'] += 1
                try:
                    Tr = np.asarray(ref_sel.get('T'), float); To = np.asarray(d5s.get('T'), float)
                    if Tr.shape != (4, 4) or To.shape != (4, 4) or not np.allclose(Tr, To, atol=1e-8, rtol=0):
                        hist['T_mismatch_ids'].append(pid)
                except Exception:
                    hist['T_mismatch_ids'].append(pid)
            hist['n_checked_metric'] += 1
            if not _check_metric_equal(ref_metric, m_t0, abs_tol=1e-8):
                hist['metric_mismatch_ids'].append(pid)
            # our selected T0 must equal bank member selected index
            try:
                Ts = [np.asarray(anchor_rows[pid]['T'], float)] + [
                    np.asarray(c['T'], float) for c in sp_rows[pid]['candidates']]
                idx = int(d5s['selected_index'])
                if not (0 <= idx < len(Ts)) or not np.allclose(np.asarray(d5s['T'], float), Ts[idx], atol=1e-9, rtol=0):
                    bank_mismatch_ids.append(pid)
            except Exception:
                bank_mismatch_ids.append(pid)
        if d1a_ok:
            try:
                Ts = [np.asarray(anchor_rows[pid]['T'], float)] + [
                    np.asarray(c['T'], float) for c in sp_rows[pid]['candidates']]
                da = sel['d1a_selection']; idx = int(da['selected_index'])
                if not (0 <= idx < len(Ts)) or not np.allclose(np.asarray(da['T'], float), Ts[idx], atol=1e-9, rtol=0):
                    if pid not in bank_mismatch_ids:
                        bank_mismatch_ids.append(pid)
            except Exception:
                if pid not in bank_mismatch_ids:
                    bank_mismatch_ids.append(pid)
        out_rows.append(o)
        if (k + 1) % 250 == 0 or (k + 1) == len(ids):
            print(f'{a.dataset} eval {k+1}/{len(ids)} elapsed={time.time()-t_all:.1f}s', flush=True)

    hist['score_mismatch_count'] = len(hist['score_mismatch_ids'])
    hist['index_mismatch_count'] = len(hist['index_mismatch_ids'])
    hist['role_source_mismatch_count'] = len(hist['role_source_mismatch_ids'])
    hist['T_mismatch_count'] = len(hist['T_mismatch_ids'])
    hist['metric_mismatch_count'] = len(hist['metric_mismatch_ids'])
    hist['n_pairs_expected'] = len(ids)
    hist['passed'] = bool(ref_t0 is not None and hist['pair_set_equal'] and
                         hist['n_checked_scores'] == len(ids) and
                         hist['n_checked_index'] == len(ids) and
                         hist['n_checked_T'] == len(ids) and
                         hist['n_checked_metric'] == len(ids) and
                         hist['score_mismatch_count'] == 0 and
                         hist['index_mismatch_count'] == 0 and
                         hist['role_source_mismatch_count'] == 0 and
                         hist['T_mismatch_count'] == 0 and
                         hist['metric_mismatch_count'] == 0)
    if not hist_required:
        hist['passed'] = None
        hist['status'] = 'not_applicable_new_split'
    hist_ok = bool(hist['passed']) if hist_required else bool(not hist_required)

    summary_d1a = _safe_summarize(metrics_d1a, ids, scenes)
    summary_t0 = _safe_summarize(metrics_t0, ids, scenes)
    summary_base = _safe_summarize(metrics_base, ids, scenes)

    ok_d5_sels = [selection[p] for p in ids
                  if selection.get(p, {}).get('ok_d5') and isinstance(selection[p].get('d5_selection'), dict)]
    ok_d1a_sels = [selection[p] for p in ids
                   if selection.get(p, {}).get('ok_d1a') and isinstance(selection[p].get('d1a_selection'), dict)]
    role_counts = Counter(s['d1a_selection']['selected_source'] for s in ok_d1a_sels)
    top1_counts = Counter(s['d5_selection']['selected_source'] for s in ok_d5_sels)
    n_anchor_chosen = role_counts.get('anchor', 0)
    n_sp_chosen = role_counts.get('sp', 0)
    n_switch_from_d5 = int(sum(1 for s in ok_d1a_sels
                               if int(s['d1a_selection']['selected_index']) != int(s['d1a_selection']['d5_top1_index'])))
    n_switch_anchor_to_sp = int(sum(1 for s in ok_d1a_sels
                                    if s['d1a_selection']['selected_source'] == 'sp' and
                                    s['d5_selection']['selected_source'] == 'anchor'))
    n_switch_sp_to_anchor = int(sum(1 for s in ok_d1a_sels
                                    if s['d1a_selection']['selected_source'] == 'anchor' and
                                    s['d5_selection']['selected_source'] == 'sp'))
    margins = [s['d1a_selection'].get('delta_combined_vs_anchor') for s in ok_d1a_sels
               if s['d1a_selection'].get('delta_combined_vs_anchor') is not None]
    sel_secs = [s.get('sel_sec') for s in ok_d5_sels if isinstance(s.get('sel_sec'), (int, float))]
    n_underfill = int(sum(1 for p in ids if selection.get(p, {}).get('pool_underfill')))
    sp_counts = [len(sp_rows[p]['candidates']) for p in ids
                 if p not in sp_contract and isinstance(sp_rows.get(p), dict)
                 and isinstance(sp_rows[p].get('candidates'), list)]
    neg_src = sum(1 for s in ok_d1a_sels if s['d1a_selection'].get('normal_weights_negative_source', 0) > 0)
    neg_tgt = sum(1 for s in ok_d1a_sels if s['d1a_selection'].get('normal_weights_negative_target', 0) > 0)
    summary_d1a.update(dict(
        n_contract_failures=int(len(contract_failures)),
        n_d1a_selection_failures=int(len(d1a_failure_ids)),
        n_pool_underfills=n_underfill,
        n_sp_candidates_min=int(min(sp_counts)) if sp_counts else None,
        n_sp_candidates_max=int(max(sp_counts)) if sp_counts else None,
        n_anchor_chosen=int(n_anchor_chosen), n_sp_chosen=int(n_sp_chosen),
        n_d1a_selection_ok=int(len(ok_d1a_sels)),
        n_d5_selection_ok=int(len(ok_d5_sels)),
        n_switch_from_d5_top1=n_switch_from_d5,
        n_delta_vs_anchor_positive=int(sum(1 for x in margins if x > 0)),
        delta_vs_anchor_mean=float(np.mean(margins)) if margins else None,
        delta_vs_anchor_median=float(np.median(margins)) if margins else None,
        delta_vs_anchor_max=float(np.max(margins)) if margins else None,
        selection_sec_mean=float(np.mean(sel_secs)) if sel_secs else None,
        selection_sec_median=float(np.median(sel_secs)) if sel_secs else None,
        n_pairs_with_negative_source_weights=int(neg_src),
        n_pairs_with_negative_target_weights=int(neg_tgt),
    ))

    # valid-pose diagnostics + common-valid sensitivity
    d1a_invalid_ids = [p for p in ids if not valid_metric(metrics_d1a.get(p))]
    t0_invalid_ids = [p for p in ids if not valid_metric(metrics_t0.get(p))]
    valid_loss_ids = [p for p in ids if valid_metric(metrics_t0.get(p)) and not valid_metric(metrics_d1a.get(p))]
    invalid_by_scene = Counter(scenes[p] for p in d1a_invalid_ids)
    valid_loss_by_scene = Counter(scenes[p] for p in valid_loss_ids)
    common_ids = [p for p in ids if valid_metric(metrics_d1a.get(p)) and valid_metric(metrics_t0.get(p))]
    summary_d1a_common = _safe_summarize(metrics_d1a, common_ids, scenes)
    summary_t0_common = _safe_summarize(metrics_t0, common_ids, scenes)
    common_sensitivity = dict(
        n_common_valid=int(len(common_ids)), n_t0_valid=int(len(ids) - len(t0_invalid_ids)),
        n_d1a_valid=int(len(ids) - len(d1a_invalid_ids)),
        common_equals_all=bool(len(common_ids) == len(ids)),
        t0_common={k: summary_t0_common.get(k) for k in
                   ('n', 'n_valid_pairs', 'RR', 'RRE_mean', 'RRE_median', 'RTE_mean', 'RTE_median', 'bad_pose_total')},
        d1a_common={k: summary_d1a_common.get(k) for k in
                    ('n', 'n_valid_pairs', 'RR', 'RRE_mean', 'RRE_median', 'RTE_mean', 'RTE_median', 'bad_pose_total')},
        checks=dict(
            RR_nonweaker=_ge(summary_d1a_common.get('RR'), summary_t0_common.get('RR')),
            RRE_mean_nonweaker=_le(summary_d1a_common.get('RRE_mean'), summary_t0_common.get('RRE_mean')),
            RRE_median_nonweaker=_le(summary_d1a_common.get('RRE_median'), summary_t0_common.get('RRE_median')),
            RTE_mean_nonweaker=_le(summary_d1a_common.get('RTE_mean'), summary_t0_common.get('RTE_mean')),
            RTE_median_nonweaker=_le(summary_d1a_common.get('RTE_median'), summary_t0_common.get('RTE_median')),
        ),
    )
    common_sensitivity['passed'] = bool(all(common_sensitivity['checks'].values()))

    comparisons = dict(
        d1a_vs_d5top1_t0=dict(
            RRE_lt5=wl(metrics_d1a, metrics_t0, ids,
                       lambda m: m.get('RRE') is not None and m['RRE'] < 5),
            RRE_lt10=wl(metrics_d1a, metrics_t0, ids,
                        lambda m: m.get('RRE') is not None and m['RRE'] < 10),
            RR=wl(metrics_d1a, metrics_t0, ids, lambda m: int(m.get('RR', 0)) == 1),
        ),
        d1a_vs_tf_global_v2_baseline=dict(
            RRE_lt5=wl(metrics_d1a, metrics_base, ids,
                       lambda m: m.get('RRE') is not None and m['RRE'] < 5),
            RRE_lt10=wl(metrics_d1a, metrics_base, ids,
                        lambda m: m.get('RRE') is not None and m['RRE'] < 10),
            RR=wl(metrics_d1a, metrics_base, ids, lambda m: int(m.get('RR', 0)) == 1),
        ),
        d5top1_t0_vs_tf_global_v2_baseline=dict(
            RRE_lt5=wl(metrics_t0, metrics_base, ids,
                       lambda m: m.get('RRE') is not None and m['RRE'] < 5),
            RRE_lt10=wl(metrics_t0, metrics_base, ids,
                        lambda m: m.get('RRE') is not None and m['RRE'] < 10),
            RR=wl(metrics_t0, metrics_base, ids, lambda m: int(m.get('RR', 0)) == 1),
        ),
    )

    checks_vs_t0, checks_vs_baseline, checks = _metric_checks(
        summary_d1a, summary_t0, summary_base, len(ids), len(d1a_invalid_ids))
    metric_checks_pass = bool(all(checks.values()))
    baseline_protocol_ok = bool(compare_map is not None and proto_bad == 0 and proto_checked == len(ids))
    # complete = evaluation executed over fixed denominator with valid D5 T0 and protocol/T0 checks;
    # D1-A-specific selection failures are isolated into d1a_failure_ids and fail acceptance.
    complete = bool(len(eval_errors) == 0 and proto_bad == 0 and
                    (compare_map is None or proto_checked == len(ids)) and
                    len(contract_failures) == 0 and len(t0_invalid_ids) == 0 and
                    len(bank_mismatch_ids) == 0 and hist_ok)
    acceptance_pass = bool(full_mode and complete and baseline_protocol_ok and
                           metric_checks_pass and hist_ok)
    acceptance_failed_checks = [k for k, v in checks.items() if not bool(v)]
    if not full_mode:
        acceptance_failed_checks.append('smoke_mode_never_formal_acceptance')
    if not complete:
        acceptance_failed_checks.append('evaluation_not_complete')
    if not baseline_protocol_ok:
        acceptance_failed_checks.append('baseline_protocol_not_passed')
    if hist_required and not hist_ok:
        acceptance_failed_checks.append('historical_t0_check_not_passed')

    input_fingerprints = approved_fp
    code_files = {}
    for key, path in [('d1a_rotation_selector', ROOT / 'experiments/freereg_swapview/d1a_rotation_selector.py'),
                      ('anchor_d5_selector', ROOT / 'experiments/freereg_swapview/anchor_d5_selector.py'),
                      ('eval_full_d1a_rotation', Path(__file__)),
                      ('structure_representations', ROOT / 'experiments/freereg_swapview/structure_representations.py')]:
        try:
            code_files[key] = _sha256_file(path)
        except Exception as e:
            code_files[key] = dict(error=repr(e), path=str(path))
    meta = dict(
        dataset=a.dataset, pairs_file=a.pairs_file, n=len(ids), n_scenes=len(set(scenes.values())),
        scenes=dict(Counter(scenes.values())), variant=FIXED_VARIANT,
        approved_scenario=scenario,
        approved_input_fingerprints=approved_fp,
        approved_input_check_passed=True,
        approved_scenario_flags=dict(
            allow_noncanonical_manifest=allow_noncanonical,
            require_reference_t0=bool(spec.get('require_reference_t0', True)),
            require_baseline_compare=bool(spec.get('require_baseline_compare', True)),
            require_cache_manifest=bool(spec.get('require_cache_manifest', False)),
            cache_base=spec.get('cache_base')),
        cache_manifest=a.cache_manifest,
        cache_base=spec.get('cache_base'),
        sp_spec=dict(source_rep=srep, target_rep=trep, source_proxy_contract=proxy,
                     expected_proxy=expected_proxy),
        sp_candidates=a.sp_candidates, anchor_file=a.anchor_file,
        reference_anchor_d5_json=a.reference_anchor_d5_json,
        include_anchor=True, include_sp=True, include_d4=False,
        anchor_meta=anchor_meta,
        anchor_provenance_note=('anchor is frozen TF-Global V2 default branch top1 output; '
                                'config/target_dir/complete/n_pairs validated; not GT'),
        baseline_compare_json=a.baseline_compare_json,
        baseline_compare_status=('not_run' if compare_map is None else
                                 ('passed' if baseline_protocol_ok else 'failed')),
        baseline_compare_checked=proto_checked, baseline_compare_passed=proto_passed,
        baseline_protocol_mismatches=proto_bad, baseline_compare_failures=proto_failures,
        historical_t0_check=hist,
        bank_membership_check=dict(n_mismatch=int(len(bank_mismatch_ids)),
                                   mismatch_ids=bank_mismatch_ids,
                                   passed=bool(len(bank_mismatch_ids) == 0)),
        evaluation_complete=bool(complete), n_eval_errors=len(eval_errors),
        n_contract_failures=int(len(contract_failures)),
        n_d1a_selection_failures=int(len(d1a_failure_ids)),
        d1a_selection_failure_ids=d1a_failure_ids,
        d1a_selection_failure_details=d1a_failure_details,
        contract_failure_details=contract_failures,
        selector='d1a_multiscale_normal_zadd_v1',
        t0_reference='anchor_d5_common_tfglobal_v2 dense_grid+raw D5-top1 original T (recomputed in same bank and checked vs historical reference)',
        checks_vs_t0=checks_vs_t0, checks_vs_baseline=checks_vs_baseline,
        metric_checks_pass=metric_checks_pass,
        acceptance_pass=acceptance_pass, acceptance_failed_checks=acceptance_failed_checks,
        acceptance_scope='formal full requires full mode + complete + baseline protocol + historical T0/bank checks + all metric checks',
        selector_contract=dict(
            scorer_version=D1A_SCORER_VERSION,
            d5_component_version=D5_SCORER_VERSION,
            d5_obj_sel=D5_OBJ_SEL, d5_obj_search=D5_OBJ_SEARCH,
            d5_search_weight=D5_SEARCH_WEIGHT, d5_sg=D5_SG, d5_st=D5_ST,
            kappas=[float(k) for k in KERNEL_KAPPAS],
            lambda_rot=float(LAMBDA_ROT),
            normal_subsample=int(NORMAL_SUBSAMPLE), subsample_seed=int(SUBSAMPLE_SEED),
            normal_subsample_draw='single RandomState(0): source indices then target indices, replace=False',
            zscore_std_eps=float(ZSCORE_STD_EPS), weight_cancel_eps=float(WEIGHT_CANCEL_EPS),
            normal_caches='source structural_cache/src + target structural_cache/tgt_conf_adap_v2 (unit normals, signed weights wP normalized by sum)',
            normal_evidence='relative-rotation-sensitive, translation/normal-sign-invariant multi-scale kernel mean_{kappa} sum w_s w_t exp(-kappa(1-((R n_s).n_t)^2))',
            combination='per-pair candidate z_D5 + 0.1*z_rot; argmax; candidate-order tie break (anchor first)',
            representation='D5 declared: source point_cache_2500 + target filled_target_field',
            min_sp_slots=MIN_SP_SLOTS,
            nonfinite_candidate_score='fails pair (never silently dropped)',
            candidate_se3_check='strict finite SE(3) per candidate',
            extra_refinement=False, threshold=False, GT_in_selection=False,
            output_pose='original selected candidate T unchanged',
        ),
        protocol_note='AGENTS.md unified v2; pose-only IR/FMR=N/A; fixed manifest denominator; GT only offline',
        full_mode=bool(full_mode), smoke_mode=bool(a.smoke),
        selection_wall_sec=float(sel_wall), jobs=int(a.jobs),
        environment=environment_fingerprint(),
        code_versions=dict(D1A_SCORER_VERSION=D1A_SCORER_VERSION,
                           D5_SCORER_VERSION=D5_SCORER_VERSION,
                           REP_SYSTEM_VERSION=REP_SYSTEM_VERSION,
                           D1D3_IMPL=D1D3_IMPL),
        code_fingerprints=code_files,
    )
    deltas = _deltas_safe(summary_d1a, summary_t0, summary_base)
    out = dict(
        meta=meta,
        summary=dict(tf_global_v2_baseline=summary_base,
                     anchor_d5_d5top1_t0=summary_t0,
                     d1a_rotation=summary_d1a),
        selection_stats=dict(
            role_counts=dict(role_counts), d5_top1_role_counts=dict(top1_counts),
            n_underfill=n_underfill,
            sp_candidates_min=summary_d1a['n_sp_candidates_min'],
            sp_candidates_max=summary_d1a['n_sp_candidates_max'],
            anchor_chosen=n_anchor_chosen, sp_chosen=n_sp_chosen,
            n_switch_from_d5_top1=n_switch_from_d5,
            n_switch_anchor_to_sp=n_switch_anchor_to_sp,
            n_switch_sp_to_anchor=n_switch_sp_to_anchor,
            n_pairs_with_negative_source_weights=int(neg_src),
            n_pairs_with_negative_target_weights=int(neg_tgt),
        ),
        checks=checks, checks_vs_t0=checks_vs_t0, checks_vs_baseline=checks_vs_baseline,
        metric_checks_pass=metric_checks_pass,
        acceptance=dict(passed=acceptance_pass, failed_checks=acceptance_failed_checks,
                        full_mode=bool(full_mode), evaluation_complete=bool(complete),
                        baseline_protocol_ok=bool(baseline_protocol_ok),
                        historical_t0_ok=hist_ok,
                        historical_t0_required=hist_required),
        comparisons=comparisons, deltas=deltas,
        valid_pose_diagnostics=dict(
            n_valid_d1a=int(len(ids) - len(d1a_invalid_ids)),
            n_valid_t0=int(len(ids) - len(t0_invalid_ids)),
            d1a_invalid_ids=d1a_invalid_ids,
            t0_invalid_ids=t0_invalid_ids,
            valid_loss_ids=valid_loss_ids,
            d1a_invalid_by_scene=dict(invalid_by_scene),
            valid_loss_by_scene=dict(valid_loss_by_scene),
        ),
        common_valid_sensitivity=common_sensitivity,
        timing=dict(
            selection_wall_sec=float(sel_wall), jobs=int(a.jobs),
            selection_sec_mean=summary_d1a['selection_sec_mean'],
            selection_sec_median=summary_d1a['selection_sec_median'],
            note='selection scoring only (D5 + rotation evidence per pair, parallel wall/mean); excludes cache build/offline eval; not end-to-end FPS',
        ),
        rows=out_rows,
    )
    outp = ROOT / a.out
    outp.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = outp.with_name(outp.name + '.tmp')
    with open(tmp_out, 'w') as f:
        json.dump(out, f, indent=1, allow_nan=False)
    os.replace(tmp_out, outp)
    brief = {k: {kk: v.get(kk) for kk in
                 ('n', 'n_valid_pairs', 'RR', 'bad_pose_total', 'RRE_mean', 'RRE_median',
                  'RTE_mean', 'RTE_median', 'RRE_lt5_count', 'RRE_lt10_count',
                  'RRE_lt5_rate', 'RRE_lt10_rate', 'n_contract_failures',
                  'n_d1a_selection_failures', 'n_pool_underfills',
                  'n_sp_candidates_min', 'n_sp_candidates_max',
                  'n_anchor_chosen', 'n_sp_chosen', 'n_switch_from_d5_top1') if kk in v}
             for k, v in out['summary'].items()}
    print(json.dumps(dict(evaluation_complete=complete, n_eval_errors=len(eval_errors),
                          protocol_bad=proto_bad, summary=brief,
                          historical_t0_passed=hist['passed'],
                          bank_membership_passed=(len(bank_mismatch_ids) == 0),
                          d1a_failures=len(d1a_failure_ids),
                          selection_stats=out['selection_stats'], checks=checks,
                          metric_checks_pass=metric_checks_pass,
                          acceptance_pass=acceptance_pass,
                          acceptance_failed_checks=acceptance_failed_checks,
                          deltas=deltas, comparisons=comparisons,
                          common_valid_sensitivity=common_sensitivity,
                          selection_wall_sec=sel_wall), indent=1), flush=True)
    print('SAVED', outp, flush=True)
    raise SystemExit(0 if (complete and acceptance_pass) else (0 if (complete and not full_mode) else 3))


if __name__ == '__main__':
    main()
