"""Evaluate the Anchor-D5 coarse pose contract on dev56 or full 7Scenes/ScanNet.

Phase 1 (selection): no GT read. Candidate bank = mandatory TF-Global V2 default
top1 anchor + frozen SP proposal slots (optionally D4 slots for ablation), each
scored by the exact frozen TF-Global D5 composite likelihood; argmax; selected
original pose returned. Phase 2 (offline evaluation): unified AGENTS.md v2
protocol, fixed manifest denominator, baseline protocol cross-check.
"""
from __future__ import annotations
import argparse, hashlib, json, math, os, sys, time, traceback
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
import numpy as np

ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_swapview.swapview_common import load_manifest, paths, T_gt_s2t
from experiments.freereg_swapview.structure_representations import environment_fingerprint
from experiments.freereg_swapview.anchor_d5_selector import (
    D5_SCORER_VERSION, D5_OBJ_SEL, D5_OBJ_SEARCH, D5_SEARCH_WEIGHT,
    D5_SG, D5_ST, make_d5_objectives, score_candidates_d5,
)
from experiments.freereg_swapview.eval_full_representation_compare import (
    VARIANT_SPECS, check_d4, check_rep_meta_top, check_rep_row, load_rows,
    invalid_metric, valid_metric, summarize, wl,
)

MIN_SP_SLOTS = 10  # legal underfill observed range for full campaign is 10..13

from experiments.freereg_coarsepose.eval_agreement_v2 import eval_ours_pair, valid_T
from experiments.freereg_swapview.analyze_global_trajectory import _S4

_G = {}


def _sha256_file(path):
    h = hashlib.sha256(); n = 0
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk); n += len(chunk)
    return dict(sha256=h.hexdigest(), bytes=int(n), path=str(path))


def _init_worker(dataset, anchor_file, sp_file, d4_file,
                 include_anchor=True, include_d4=False, include_sp=True):
    _G['dataset'] = dataset
    _G['man'] = load_manifest(dataset)
    _G['anchor_rows'], _ = load_rows(anchor_file, 'anchor')
    _G['sp_rows'] = load_rows(sp_file, 'sp')[0] if (sp_file and include_sp) else {}
    _G['d4_rows'] = None
    if d4_file and include_d4:
        _G['d4_rows'], _ = load_rows(d4_file, 'd4')
    _G['include_anchor'] = bool(include_anchor)
    _G['include_d4'] = bool(include_d4)
    _G['include_sp'] = bool(include_sp)


def _one_pair(pid):
    """Selection only: no GT/depth/pose manifest access beyond structural caches."""
    t0 = time.perf_counter()
    try:
        ds = _G['dataset']; row = _G['man'][pid]
        ar = _G['anchor_rows'].get(pid)
        T_anchor = None
        if ar is not None and not ar.get('error') and ar.get('T') is not None:
            T_anchor = np.asarray(ar['T'], dtype=np.float64)
            if not valid_T(T_anchor):
                T_anchor = None
        include_sp = bool(_G.get('include_sp', True))
        sp_Ts = []
        if include_sp:
            sp_row = _G['sp_rows'].get(pid)
            if sp_row is None:
                raise ValueError('missing SP candidate row')
            sp_Ts = [np.asarray(c['T'], dtype=np.float64) for c in sp_row['candidates']]
        d4_Ts = None
        if _G.get('d4_rows') is not None:
            d4_Ts = [np.asarray(c['T'], dtype=np.float64) for c in _G['d4_rows'][pid]['candidates']]
        obj_search, obj_sel = make_d5_objectives(ds, row)
        res = score_candidates_d5(
            T_anchor, sp_Ts, d4_Ts=d4_Ts,
            include_anchor=bool(_G.get('include_anchor', True)),
            include_d4=bool(_G.get('include_d4', False)),
            include_sp=include_sp,
            dataset=ds, row=row, objectives=(obj_search, obj_sel))
        res['pair_id'] = pid
        res['sel_sec'] = float(time.perf_counter() - t0)
        res['n_sp_candidates'] = len(sp_Ts)
        res['n_d4_candidates'] = len(d4_Ts) if d4_Ts is not None else 0
        res['pool_underfill'] = bool(include_sp and len(sp_Ts) < 13)
        return res
    except Exception as e:
        return dict(ok=False, error='selection_exception:' + repr(e), pair_id=pid,
                    sel_sec=float(time.perf_counter() - t0))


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=['7scenes', 'scannet'])
    ap.add_argument('--pairs-file', required=True)
    ap.add_argument('--variant', default='dense_grid+raw')
    ap.add_argument('--sp-candidates', default=None)
    ap.add_argument('--anchor-file', required=True,
                    help='TF-Global V2 default branch top1 output (frozen baseline records); not GT')
    ap.add_argument('--d4-candidates', default=None)
    ap.add_argument('--include-d4', action='store_true')
    ap.add_argument('--anchor-only', action='store_true',
                    help='identity control: candidate bank = anchor only; verifies baseline identity')
    ap.add_argument('--no-anchor', action='store_true',
                    help='ablation: exclude anchor from candidate bank (SP-only D5 max)')
    ap.add_argument('--baseline-compare-json', default=None)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--jobs', type=int, default=12)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    if a.variant not in VARIANT_SPECS:
        raise SystemExit('unknown variant: ' + a.variant)
    if a.include_d4 and not a.d4_candidates:
        raise SystemExit('--include-d4 requires --d4-candidates')
    if a.anchor_only and a.no_anchor:
        raise SystemExit('--anchor-only conflicts with --no-anchor')
    if a.anchor_only and a.include_d4:
        raise SystemExit('--anchor-only conflicts with --include-d4')
    if not a.anchor_only and not a.sp_candidates:
        raise SystemExit('non-anchor-only mode requires --sp-candidates')
    full_mode = not a.smoke
    if full_mode and not a.baseline_compare_json:
        raise SystemExit('full mode requires --baseline-compare-json')
    srep, trep, proxy, expected_proxy = VARIANT_SPECS[a.variant]
    man = load_manifest(a.dataset)
    pf = json.load(open(ROOT / a.pairs_file))
    ids = [r['pair_id'] for r in pf['pairs']]
    if len(ids) != len(set(ids)):
        raise SystemExit('duplicate manifest pair ids')
    if full_mode and (set(ids) != set(man.keys()) or len(ids) != len(man)):
        raise SystemExit('full mode requires canonical full manifest')
    if any(p not in man for p in ids):
        raise SystemExit('manifest ids missing from canonical manifest')
    scenes = {p: man[p]['scene'] for p in ids}
    global_failures = []

    # SP candidate contract validation (same strict checks as full representation eval)
    sp_rows, sp_top = {}, {}
    sp_contract = {}
    if not a.anchor_only:
        sp_rows, sp_top = load_rows(a.sp_candidates, 'sp candidates')
        te = check_rep_meta_top(sp_top, a.dataset, srep, trep, proxy, ids)
        if te:
            global_failures += ['sp: ' + x for x in te]
        if set(sp_rows) != set(ids):
            global_failures.append(f'sp: pair set mismatch {len(sp_rows)} vs {len(ids)}')
        for pid in ids:
            errs = check_rep_row(sp_rows.get(pid), srep, trep, proxy, expected_proxy) if pid in sp_rows else ['missing_row']
            if not errs and pid in sp_rows and isinstance(sp_rows[pid].get('candidates'), list):
                if len(sp_rows[pid]['candidates']) < MIN_SP_SLOTS:
                    errs = [f'sp_slots_below_min{MIN_SP_SLOTS}']
            if errs:
                sp_contract[pid] = errs

    # Anchor/default baseline contract: TF-Global V2 default output must cover
    # all ids with valid T and carry the frozen TF_GLOBAL/default config metadata.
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

    d4_rows = None
    if a.d4_candidates:
        d4_rows, d4_meta = load_rows(a.d4_candidates, 'd4 candidates')
        if a.include_d4:
            ge = check_d4(d4_rows, d4_meta, a.dataset, ids)
            if ge:
                global_failures += ['d4: ' + x for x in ge]

    compare_map = None
    if a.baseline_compare_json:
        cj = json.load(open(ROOT / a.baseline_compare_json))
        crows = cj.get('pairs', [])
        cids = [r['pair_id'] for r in crows]
        if len(cids) != len(set(cids)):
            raise SystemExit('duplicate pair ids in baseline compare json')
        compare_map = {r['pair_id']: r for r in crows}
        if full_mode and set(compare_map) != set(ids):
            raise SystemExit('baseline compare coverage mismatch')

    if global_failures:
        outp = ROOT / a.out
        outp.parent.mkdir(parents=True, exist_ok=True)
        json.dump(dict(meta=dict(result='BLOCKED_CONFIGURATION_FAILURE',
                                 global_failures=global_failures), rows=[]), open(outp, 'w'), indent=1)
        print('BLOCKED', json.dumps(global_failures, indent=1))
        raise SystemExit(2)

    # Phase 1: selection only (no GT). Pass all flags explicitly to workers.
    t_sel0 = time.time()
    include_anchor = not a.no_anchor
    include_d4 = bool(a.include_d4) and not a.anchor_only
    include_sp_flag = (not a.anchor_only)
    with Pool(a.jobs, initializer=_init_worker,
              initargs=(a.dataset, a.anchor_file,
                        a.sp_candidates if include_sp_flag else None,
                        a.d4_candidates if include_d4 else None,
                        include_anchor, include_d4, include_sp_flag)) as pool:
        sel_list = list(pool.imap_unordered(_one_pair, ids, chunksize=4))
    selection = {r['pair_id']: r for r in sel_list}
    sel_wall = time.time() - t_sel0
    anchor_only_identity_ok = None
    if a.anchor_only:
        try:
            anchor_only_identity_ok = bool(all(
                selection.get(p, {}).get('ok') and
                np.array_equal(np.asarray(selection[p]['T'], dtype=np.float64),
                               np.asarray(anchor_rows[p]['T'], dtype=np.float64))
                for p in ids))
        except Exception:
            anchor_only_identity_ok = False
    contract_failures = {}
    for pid in ids:
        errs = list(sp_contract.get(pid, []))
        if not selection.get(pid, {}).get('ok'):
            errs.append('selection:' + str(selection.get(pid, {}).get('error', 'missing')))
        if errs:
            contract_failures[pid] = errs

    # Phase 2: offline GT evaluation with per-pair isolation
    metrics = {}
    base_metrics = {}
    eval_errors = []
    proto_checked = proto_passed = proto_bad = 0
    proto_failures = []
    out_rows = []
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
            metrics[pid] = invalid_metric(err)
            base_metrics[pid] = invalid_metric(err)
            o['tf_global_v2_d5_top1'] = invalid_metric(err)
            o['anchor_d5'] = dict(selection=selection.get(pid), metric=invalid_metric(err))
            out_rows.append(o)
            continue
        # baseline from frozen anchor file, same evaluator
        try:
            br = anchor_rows.get(pid)
            if br is None or br.get('error') or br.get('T') is None:
                raise ValueError('missing/error anchor baseline record')
            Tb = np.asarray(br['T'], dtype=np.float64)
            if not valid_T(Tb):
                raise ValueError('invalid anchor baseline T')
            bm = eval_ours_pair(Tb, T_c2i, Q)
            if not valid_metric(bm):
                raise ValueError('nonfinite baseline metric')
        except Exception as e:
            bm = invalid_metric('baseline_eval_exception:' + repr(e))
            eval_errors.append((pid, bm['error']))
        base_metrics[pid] = bm
        o['tf_global_v2_d5_top1'] = bm
        if compare_map is not None:
            proto_checked += 1
            probs = _proto_problems((compare_map.get(pid) or {}).get('ours'), bm)
            if probs:
                proto_bad += 1
                if len(proto_failures) < 50:
                    proto_failures.append(dict(pair_id=pid, problems=probs))
            else:
                proto_passed += 1
        sel = selection.get(pid) or dict(ok=False, error='missing selection')
        if not sel.get('ok'):
            m = invalid_metric('selection_error:' + str(sel.get('error')))
        else:
            try:
                m = eval_ours_pair(np.asarray(sel['T'], dtype=np.float64), T_c2i, Q)
                if not valid_metric(m):
                    m = invalid_metric('nonfinite_metric')
                    eval_errors.append((pid, 'anchor_d5:nonfinite_metric'))
            except Exception as e:
                m = invalid_metric('metric_exception:' + repr(e))
                eval_errors.append((pid, 'anchor_d5:' + repr(e)))
        metrics[pid] = m
        o['anchor_d5'] = dict(selection=sel, metric=m,
                              contract_ok=(pid not in contract_failures),
                              contract_errors=contract_failures.get(pid, []))
        out_rows.append(o)
        if (k + 1) % 250 == 0 or (k + 1) == len(ids):
            print(f'{a.dataset} eval {k+1}/{len(ids)} elapsed={time.time()-t_all:.1f}s', flush=True)

    summary_new = summarize(metrics, ids, scenes)
    summary_base = summarize(base_metrics, ids, scenes)
    # selection statistics (no GT)
    ok_sels = [selection[p] for p in ids if selection.get(p, {}).get('ok')]
    role_counts = Counter(s['selected_source'] for s in ok_sels)
    n_anchor_chosen = role_counts.get('anchor', 0)
    n_sp_chosen = role_counts.get('sp', 0)
    n_d4_chosen = role_counts.get('d4', 0)
    margins = [s.get('delta_vs_anchor') for s in ok_sels if s.get('delta_vs_anchor') is not None]
    sel_secs = [s.get('sel_sec') for s in ok_sels if isinstance(s.get('sel_sec'), (int, float))]
    n_underfill = int(sum(1 for p in ids if selection.get(p, {}).get('ok') and selection[p].get('pool_underfill')))
    sp_counts = [len(sp_rows[p]['candidates']) for p in ids if p in sp_rows]
    summary_new.update(dict(
        n_contract_failures=int(len(contract_failures)),
        n_pool_underfills=n_underfill,
        n_sp_candidates_min=int(min(sp_counts)) if sp_counts else None,
        n_sp_candidates_max=int(max(sp_counts)) if sp_counts else None,
        n_anchor_chosen=int(n_anchor_chosen),
        n_sp_chosen=int(n_sp_chosen),
        n_d4_chosen=int(n_d4_chosen),
        n_selection_ok=int(len(ok_sels)),
        n_delta_vs_anchor_positive=int(sum(1 for x in margins if x > 0)),
        delta_vs_anchor_mean=float(np.mean(margins)) if margins else None,
        delta_vs_anchor_median=float(np.median(margins)) if margins else None,
        delta_vs_anchor_max=float(np.max(margins)) if margins else None,
        selection_sec_mean=float(np.mean(sel_secs)) if sel_secs else None,
        selection_sec_median=float(np.median(sel_secs)) if sel_secs else None,
    ))
    comparisons = dict(anchor_d5_vs_tf_global_v2=dict(
        RRE_lt5=wl(metrics, base_metrics, ids,
                   lambda m: m.get('RRE') is not None and m['RRE'] < 5),
        RRE_lt10=wl(metrics, base_metrics, ids,
                    lambda m: m.get('RRE') is not None and m['RRE'] < 10),
        RR=wl(metrics, base_metrics, ids, lambda m: int(m.get('RR', 0)) == 1),
    ))
    # non-inferiority / improvement checks on the required metrics
    def _delta(k, lower_is_better):
        b, n = summary_base.get(k), summary_new.get(k)
        if b is None or n is None:
            return None
        return (b - n) if lower_is_better else (n - b)
    checks = dict(
        RR_nonweaker=(summary_base['RR'] is not None and summary_new['RR'] >= summary_base['RR'] - 1e-12),
        RRE_mean_nonweaker=(summary_new['RRE_mean'] <= summary_base['RRE_mean'] + 1e-12),
        RRE_median_nonweaker=(summary_new['RRE_median'] <= summary_base['RRE_median'] + 1e-12),
        RTE_mean_nonweaker=(summary_new['RTE_mean'] <= summary_base['RTE_mean'] + 1e-12),
        RTE_median_nonweaker=(summary_new['RTE_median'] <= summary_base['RTE_median'] + 1e-12),
    )
    complete = (len(eval_errors) == 0 and proto_bad == 0 and
                (compare_map is None or proto_checked == len(ids)) and
                len(contract_failures) == 0 and len(ok_sels) == len(ids) and
                (anchor_only_identity_ok is not False))
    acceptance_pass = bool(all(bool(v) for v in checks.values()))
    acceptance_failed_checks = [k for k, v in checks.items() if not bool(v)]
    input_fingerprints = {}
    for key, path in [('anchor_file', a.anchor_file), ('sp_candidates', a.sp_candidates),
                      ('d4_candidates', a.d4_candidates if include_d4 else None),
                      ('baseline_compare_json', a.baseline_compare_json)]:
        if path:
            try:
                input_fingerprints[key] = _sha256_file(ROOT / path if not os.path.isabs(path) else path)
            except Exception as e:
                input_fingerprints[key] = dict(error=repr(e), path=path)
    meta = dict(
        dataset=a.dataset, pairs_file=a.pairs_file, n=len(ids), n_scenes=len(set(scenes.values())),
        scenes=dict(Counter(scenes.values())), variant=a.variant,
        sp_spec=dict(source_rep=srep, target_rep=trep, source_proxy_contract=proxy,
                     expected_proxy=expected_proxy),
        sp_candidates=a.sp_candidates, anchor_file=a.anchor_file,
        d4_candidates=a.d4_candidates if a.include_d4 else None,
        include_anchor=include_anchor, include_d4=include_d4, include_sp=bool(include_sp_flag),
        anchor_only=bool(a.anchor_only),
        anchor_only_identity_ok=anchor_only_identity_ok,
        anchor_meta=anchor_meta,
        anchor_provenance_note=('anchor is frozen TF-Global V2 default branch top1 output; '
                                'config/target_dir/complete/n_pairs validated; not GT'),
        input_fingerprints=input_fingerprints,
        min_sp_slots_contract=MIN_SP_SLOTS,
        baseline_compare_json=a.baseline_compare_json,
        baseline_compare_status=('not_run' if compare_map is None else
                                 ('passed' if proto_bad == 0 and proto_checked == len(ids) else 'failed')),
        baseline_compare_checked=proto_checked, baseline_compare_passed=proto_passed,
        baseline_protocol_mismatches=proto_bad, baseline_compare_failures=proto_failures,
        evaluation_complete=bool(complete), n_eval_errors=len(eval_errors),
        selector=('anchor_only_identity_control' if a.anchor_only else
                  ('anchor_d5_common_tfglobal_v2' if not a.no_anchor else 'sp_d5_only_ablation')),
        acceptance_pass=acceptance_pass, acceptance_failed_checks=acceptance_failed_checks,
        selector_contract=dict(scorer_version=D5_SCORER_VERSION,
                               obj_sel=D5_OBJ_SEL, obj_search=D5_OBJ_SEARCH,
                               search_weight=D5_SEARCH_WEIGHT, sg=D5_SG, st=D5_ST,
                               representation='D5 declared: source point_cache_2500 + target filled_target_field',
                               tie_break='candidate order (anchor first)',
                               min_sp_slots=MIN_SP_SLOTS,
                               nonfinite_candidate_score='fails pair (never silently dropped)',
                               candidate_se3_check='strict finite SE(3) per candidate',
                               extra_refinement=False, threshold=False, GT_in_selection=False),
        anchor_note=('anchor = TF-Global V2 default branch top1 output loaded from frozen baseline file; '
                     'not ground truth; kept as mandatory first candidate in main config'),
        protocol_note='AGENTS.md unified v2; pose-only IR/FMR=N/A; fixed manifest denominator; GT only offline',
        full_mode=bool(full_mode), smoke_mode=bool(a.smoke),
        selection_wall_sec=float(sel_wall), jobs=int(a.jobs),
        environment=environment_fingerprint(),
    )
    out = dict(meta=meta, summary=dict(tf_global_v2_d5_top1=summary_base,
                                       anchor_d5=summary_new),
               selection_stats=dict(role_counts=dict(role_counts), n_underfill=n_underfill,
                                    sp_candidates_min=summary_new['n_sp_candidates_min'],
                                    sp_candidates_max=summary_new['n_sp_candidates_max'],
                                    anchor_chosen=n_anchor_chosen, sp_chosen=n_sp_chosen,
                                    d4_chosen=n_d4_chosen),
               checks=checks, acceptance=dict(passed=acceptance_pass,
                                              failed_checks=acceptance_failed_checks),
               comparisons=comparisons,
               timing=dict(selection_wall_sec=float(sel_wall), jobs=int(a.jobs),
                           selection_sec_mean=summary_new['selection_sec_mean'],
                           selection_sec_median=summary_new['selection_sec_median'],
                           note='selection scoring only (parallel wall/mean per pair); excludes DA3 cache build/offline eval; not end-to-end FPS'),
               rows=out_rows)
    outp = ROOT / a.out
    outp.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = outp.with_name(outp.name + '.tmp')
    with open(tmp_out, 'w') as f:
        json.dump(out, f, indent=1, allow_nan=False)
    os.replace(tmp_out, outp)
    brief = {k: {kk: v.get(kk) for kk in
                 ('n', 'n_valid_pairs', 'RR', 'bad_pose_total', 'RRE_mean', 'RRE_median',
                  'RTE_mean', 'RTE_median', 'RRE_lt5_count', 'RRE_lt10_count',
                  'RRE_lt5_rate', 'RRE_lt10_rate', 'n_anchor_chosen', 'n_sp_chosen',
                  'n_d4_chosen', 'n_contract_failures', 'n_pool_underfills',
                  'n_sp_candidates_min', 'n_sp_candidates_max') if kk in v}
             for k, v in out['summary'].items()}
    print(json.dumps(dict(evaluation_complete=complete, n_eval_errors=len(eval_errors),
                          protocol_bad=proto_bad, summary=brief,
                          selection_stats=out['selection_stats'], checks=checks,
                          acceptance_pass=acceptance_pass,
                          acceptance_failed_checks=acceptance_failed_checks,
                          anchor_only_identity_ok=anchor_only_identity_ok,
                          comparisons=comparisons, selection_wall_sec=sel_wall), indent=1), flush=True)
    print('SAVED', outp, flush=True)
    raise SystemExit(0 if complete else 3)


if __name__ == '__main__':
    main()
