"""Full 7Scenes/ScanNet comparison: three structural representations vs TF-Global V2.

Protocol follows AGENTS.md:
- canonical full manifest, fixed denominator, all manifest pairs;
- each variant = D4 13 candidates + representation SP candidates (actual frozen
  count 1..13, normally 12/13), rotation consensus sigma=10 selected without GT;
- GT evaluation offline only, per-pair isolated; pose-only IR/FMR=N/A;
- TF-Global V2 baseline poses from TF_GLOBAL_CONF_ADAP_V2.json evaluated in the
  same evaluator and cross-checked against historical compare JSON;
- no training/GT in selection.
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
# tag -> source_rep, target_rep, proxy_contract, expected proxy rep
VARIANT_SPECS = {
    'dense_grid+raw': ('dense_source_grid', 'raw_target_field', 'representation', 'dense_source_grid'),
    'dense_grid+filled': ('dense_source_grid', 'filled_target_field', 'representation', 'dense_source_grid'),
    'point2500+raw': ('point_cache_2500', 'raw_target_field', 'representation', 'point_cache_2500'),
}


def invalid_metric(reason):
    return dict(num_corr=None, IR=None, FMR=None, RR=0, pose_valid=False,
                RRE=None, RTE=None, bad_pose=True, rmse=None, error=str(reason))


def valid_metric(m):
    if not isinstance(m, dict) or not bool(m.get('pose_valid')):
        return False
    if int(m.get('RR', -1)) not in (0, 1) or not isinstance(m.get('bad_pose'), bool):
        return False
    for k in ('RRE', 'RTE', 'rmse'):
        try:
            v = float(m[k])
        except Exception:
            return False
        if not math.isfinite(v):
            return False
    return True


def load_rows(path, name):
    p = ROOT / path
    if not p.is_file():
        raise SystemExit(f'missing {name}: {path}')
    d = json.load(open(p))
    rows = d.get('rows')
    if rows is None:
        rows = d.get('records')
    if not isinstance(rows, list):
        raise SystemExit(f'no rows/records in {name}: {path}')
    out = {}
    for r in rows:
        pid = r.get('pair_id')
        if pid in out:
            raise SystemExit(f'duplicate pair_id in {name}: {pid}')
        out[pid] = r
    return out, {k: v for k, v in d.items() if k not in ('rows', 'records')}


def check_d4(d4, d4meta, dataset, ids):
    errs = []
    if not isinstance(d4meta, dict) or d4meta.get('dataset') != dataset or \
            list(d4meta.get('seeds', [])) != [0, 1] or int(d4meta.get('stage2_top', -1)) != 4 or \
            int(d4meta.get('n_cand_top', -1)) != 20:
        errs.append('D4 top meta config mismatch')
    if set(d4) != set(ids):
        errs.append(f'D4 id set mismatch {len(d4)} vs {len(ids)}')
    for pid in ids:
        r = d4.get(pid)
        if not isinstance(r, dict) or r.get('error'):
            errs.append(f'D4 row error/missing {pid}'); continue
        cs = r.get('candidates')
        if not isinstance(cs, list) or len(cs) != 13 or \
                [c.get('rank') for c in cs if isinstance(c, dict)] != list(range(13)) or \
                not all(isinstance(c, dict) and valid_T(c.get('T')) for c in cs):
            errs.append(f'D4 candidate contract failure {pid}')
    return errs


def check_rep_meta_top(top, dataset, srep, trep, proxy, ids):
    errs = []
    m = top.get('meta') if isinstance(top.get('meta'), dict) else {}
    req = dict(dataset=dataset, algorithm_version=REP_ALG_VERSION,
               representation_system=REP_SYSTEM_VERSION, source_representation=srep,
               target_representation=trep, source_proxy_contract=proxy,
               rng_mode='independent')
    for k, v in req.items():
        if m.get(k) != v:
            errs.append(f'top_{k}={m.get(k)!r}!={v!r}')
    if int(m.get('n', -1)) != len(ids):
        errs.append(f'top_n={m.get("n")}!={len(ids)}')
    env = m.get('environment')
    if not isinstance(env, dict):
        errs.append('missing environment')
    else:
        for k, v in EXPECTED_ENV.items():
            if str(env.get(k)) != str(v):
                errs.append(f'env_{k}={env.get(k)}!={v}')
    return errs


def check_rep_row(row, srep, trep, proxy, expected_proxy):
    errs = []
    if not isinstance(row, dict):
        return ['row_not_dict']
    if row.get('error'):
        return ['row_error']
    cands = row.get('candidates')
    if not isinstance(cands, list) or not (1 <= len(cands) <= 13):
        return ['n_candidates_out_of_range']
    if not all(isinstance(c, dict) for c in cands):
        return ['candidate_not_dict']
    if [c.get('rank') for c in cands] != list(range(len(cands))):
        errs.append('rank_order')
    for i, c in enumerate(cands):
        if not valid_T(c.get('T')):
            errs.append(f'invalid_T_{i}'); break
        try:
            if not math.isfinite(float(c.get('score'))):
                errs.append(f'nonfinite_score_{i}'); break
        except Exception:
            errs.append(f'missing_score_{i}'); break
    m = row.get('meta')
    if not isinstance(m, dict):
        return errs + ['missing_meta']
    for k, v in EXPECTED_ROW_META.items():
        if m.get(k) != v:
            errs.append(f'meta_{k}_mismatch'); break
    pc = m.get('pool_counts')
    quotas = dict(refined=5, init_proxy=4, init_corr=4)
    if not isinstance(pc, dict) or set(pc) != set(quotas) or \
            not all(isinstance(pc.get(k), int) and 0 <= pc.get(k) <= quotas[k] for k in quotas):
        errs.append('pool_counts_invalid')
    else:
        ag = Counter(c.get('group') for c in cands)
        ak = Counter(c.get('kind') for c in cands)
        if dict(ag) != dict(pc) or dict(ak) != dict(pc) or len(cands) != sum(pc.values()):
            errs.append('actual_candidate_quota_mismatch')
    dm = m.get('data_meta')
    if not isinstance(dm, dict):
        errs.append('missing_data_meta'); return errs
    req = dict(representation_system=REP_SYSTEM_VERSION, source_representation=srep,
               proposal_source_representation=srep, target_representation=trep,
               source_proxy_contract=proxy, proxy_source_representation=expected_proxy)
    for k, v in req.items():
        if dm.get(k) != v:
            errs.append(f'data_meta_{k}_mismatch'); break
    if not str(dm.get('d1d3_impl', '')).startswith('d1d3_core.'):
        errs.append('missing_shared_core')
    return errs


def _scene_macro(vals):
    vals = [float(x) for x in vals if x is not None and np.isfinite(x)]
    return float(np.mean(vals)) if vals else None


def summarize(metrics_by_id, ids, scenes):
    per_scene = []
    for sc in sorted(set(scenes[p] for p in ids)):
        sub = [metrics_by_id.get(p) or invalid_metric('missing') for p in ids if scenes[p] == sc]
        n = len(sub)
        rr = [int(m.get('RR', 0)) for m in sub]
        bad = [bool(m.get('bad_pose', True)) for m in sub]
        pv = [valid_metric(m) for m in sub]
        rre = [float(m['RRE']) for m, ok in zip(sub, pv) if ok]
        rte = [float(m['RTE']) for m, ok in zip(sub, pv) if ok]
        per_scene.append(dict(
            scene=sc, n=n, n_valid=int(sum(pv)), RR=float(np.mean(rr)) if n else None,
            RRE_mean=float(np.mean(rre)) if rre else None,
            RRE_median=float(np.median(rre)) if rre else None,
            RTE_mean=float(np.mean(rte)) if rte else None,
            RTE_median=float(np.median(rte)) if rte else None,
            bad_pose=int(sum(bad)),
            bad_pose_rate=float(np.mean([int(x) for x in bad])) if n else None,
            RRE_lt5_count=int(sum(x < 5 for x in rre)),
            RRE_lt10_count=int(sum(x < 10 for x in rre)),
            RRE_lt5_rate=float(sum(x < 5 for x in rre) / n) if n else None,
            RRE_lt10_rate=float(sum(x < 10 for x in rre) / n) if n else None))
    def mac(k): return _scene_macro([s[k] for s in per_scene])
    return dict(
        n=len(ids), n_scenes=len(per_scene), n_valid_pairs=int(sum(s['n_valid'] for s in per_scene)),
        IR=None, FMR=None, RR=mac('RR'), RRE_mean=mac('RRE_mean'), RRE_median=mac('RRE_median'),
        RTE_mean=mac('RTE_mean'), RTE_median=mac('RTE_median'),
        bad_pose_rate=mac('bad_pose_rate'), bad_pose_total=int(sum(s['bad_pose'] for s in per_scene)),
        RRE_lt5_count=int(sum(s['RRE_lt5_count'] for s in per_scene)),
        RRE_lt10_count=int(sum(s['RRE_lt10_count'] for s in per_scene)),
        RRE_lt5_rate=mac('RRE_lt5_rate'), RRE_lt10_rate=mac('RRE_lt10_rate'),
        per_scene=per_scene)


def wl(ma, mb, ids, pred):
    w = l = tie = 0
    for p in ids:
        a = pred(ma.get(p) or invalid_metric('missing'))
        b = pred(mb.get(p) or invalid_metric('missing'))
        if a and not b: w += 1
        elif b and not a: l += 1
        else: tie += 1
    return dict(W=w, L=l, tie=tie)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=['7scenes', 'scannet'])
    ap.add_argument('--pairs-file', required=True)
    ap.add_argument('--d4-candidates', required=True)
    ap.add_argument('--variant', action='append', required=True,
                    help='tag=path (tag in dense_grid+raw, dense_grid+filled, point2500+raw)')
    ap.add_argument('--baseline-file', default=None)
    ap.add_argument('--baseline-compare-json', default=None)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    full_mode = not a.smoke
    if full_mode and (not a.baseline_file or not a.baseline_compare_json):
        raise SystemExit('full mode requires baseline-file and baseline-compare-json')
    variants = []
    for spec in a.variant:
        if '=' not in spec:
            raise SystemExit('bad --variant: ' + spec)
        tag, path = spec.split('=', 1)
        if tag not in VARIANT_SPECS:
            raise SystemExit('unknown variant tag: ' + tag)
        variants.append((tag, path.strip()))
    tags = [t for t, _ in variants]
    if len(tags) != len(set(tags)):
        raise SystemExit('duplicate variant tag')
    man = load_manifest(a.dataset)
    pf = json.load(open(ROOT / a.pairs_file))
    ids = [r['pair_id'] for r in pf['pairs']]
    if len(ids) != len(set(ids)):
        raise SystemExit('duplicate manifest pair ids')
    if full_mode and (set(ids) != set(man.keys()) or len(ids) != len(man)):
        raise SystemExit('full mode requires canonical full manifest')
    missing = [p for p in ids if p not in man]
    if missing:
        raise SystemExit('manifest ids missing from canonical manifest')
    scenes = {p: man[p]['scene'] for p in ids}
    global_failures = []
    d4, d4meta = load_rows(a.d4_candidates, 'd4')
    ge = check_d4(d4, d4meta, a.dataset, ids)
    if ge: global_failures += ge
    var_data = {}
    for tag, path in variants:
        rows, top = load_rows(path, 'variant ' + tag)
        srep, trep, proxy, ep = VARIANT_SPECS[tag]
        te = check_rep_meta_top(top, a.dataset, srep, trep, proxy, ids)
        if te: global_failures += [tag + ': ' + x for x in te]
        if set(rows) != set(ids):
            global_failures.append(f'{tag}: pair set mismatch {len(rows)} vs {len(ids)}')
        contract = {}
        for pid in ids:
            errs = check_rep_row(rows.get(pid), srep, trep, proxy, ep) if pid in rows else ['missing_row']
            if errs:
                contract[pid] = errs
        var_data[tag] = dict(rows=rows, top=top, contract=contract,
                             spec=dict(source_rep=srep, target_rep=trep,
                                       source_proxy_contract=proxy))
    if global_failures:
        outp = ROOT / a.out; outp.parent.mkdir(parents=True, exist_ok=True)
        json.dump(dict(meta=dict(result='BLOCKED_CONFIGURATION_FAILURE', global_failures=global_failures),
                       rows=[]), open(outp, 'w'), indent=1)
        print('BLOCKED', json.dumps(global_failures, indent=1)); raise SystemExit(2)

    basem = base_meta = None
    if a.baseline_file:
        basem, base_meta = load_rows(a.baseline_file, 'baseline')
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
    # phase 1: selection only (no GT)
    selections = {tag: {} for tag in tags}
    sel_times = {tag: [] for tag in tags}
    contract_fail = {tag: {p: v for p, v in var_data[tag]['contract'].items()} for tag in tags}
    for tag in tags:
        rows = var_data[tag]['rows']
        for pid in ids:
            if contract_fail[tag].get(pid):
                selections[tag][pid] = dict(ok=False, error='contract_failure',
                                            contract_errors=contract_fail[tag][pid])
                continue
            d4Ts = [np.asarray(c['T'], float) for c in d4[pid]['candidates']]
            spTs = [np.asarray(c['T'], float) for c in rows[pid]['candidates']]
            Ts = d4Ts + spTs
            t0 = time.perf_counter()
            try:
                score, _ang = rotation_cluster_scores(Ts, CLUSTER_SIGMA)
            except Exception as e:
                selections[tag][pid] = dict(ok=False, error='selection_exception:' + repr(e)); continue
            sel_times[tag].append(float(time.perf_counter() - t0))
            sc = np.asarray(score, float)
            fin = np.isfinite(sc)
            if not fin.any():
                selections[tag][pid] = dict(ok=False, error='no_finite_score'); continue
            bi = int(np.argmax(np.where(fin, sc, -np.inf)))
            selections[tag][pid] = dict(
                ok=True, error=None, pool_index=bi,
                source=('d4' if bi < 13 else 'struct'),
                source_index=(int(bi) if bi < 13 else int(bi - 13)),
                n_d4_candidates=13, n_sp_candidates=int(len(spTs)),
                pool_underfill=bool(len(spTs) < 13),
                n_valid_candidates=int(len(Ts)),
                T=np.asarray(Ts[bi], float).tolist())
    # phase 2: GT offline evaluation with isolation
    metrics = {tag: {} for tag in tags}
    oracle = {tag: {} for tag in tags}
    base_metrics = {}
    protocol_bad = 0; proto_checked = 0; proto_passed = 0; proto_failures = []
    eval_errors = []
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
            for tag in tags:
                metrics[tag][pid] = invalid_metric(err); oracle[tag][pid] = None
                o[tag] = dict(selection=selections[tag][pid],
                              contract_ok=(pid not in contract_fail[tag]),
                              oracle=None, metric=invalid_metric(err))
            base_metrics[pid] = invalid_metric(err)
            out_rows.append(o)
            continue
        # baseline
        bm = invalid_metric('missing_baseline')
        if basem is not None:
            try:
                br = basem.get(pid)
                if br is None or br.get('error') or br.get('T') is None:
                    raise ValueError('missing/error baseline record')
                Tb = np.asarray(br['T'], float)
                if not valid_T(Tb): raise ValueError('invalid baseline T')
                bm = eval_ours_pair(Tb, T_c2i, Q)
                if not valid_metric(bm): raise ValueError('nonfinite baseline metric')
            except Exception as e:
                bm = invalid_metric('baseline_eval_exception:' + repr(e))
                eval_errors.append((pid, bm['error']))
        base_metrics[pid] = bm
        o['tf_global_v2_d5_top1'] = bm
        # baseline protocol cross-check
        if compare_map is not None:
            proto_checked += 1
            ref = (compare_map.get(pid) or {}).get('ours')
            probs = []
            if not isinstance(ref, dict):
                probs.append('missing ref ours')
            else:
                for key in ('RR', 'pose_valid', 'bad_pose', 'RRE', 'RTE', 'rmse'):
                    if key not in ref: probs.append('missing_ref_' + key)
                if not probs:
                    for key in ('RR', 'pose_valid', 'bad_pose'):
                        if ref.get(key) is None or bm.get(key) is None or bool(ref[key]) != bool(bm[key]):
                            probs.append(f'{key}_mismatch')
                    for key in ('RRE', 'RTE', 'rmse'):
                        rv, mv = ref.get(key), bm.get(key)
                        if (rv is None) != (mv is None):
                            probs.append(f'{key}_null_asymmetry')
                        elif rv is not None:
                            try:
                                if not (np.isfinite(float(rv)) and np.isfinite(float(mv))) or \
                                        abs(float(rv) - float(mv)) > 1e-6:
                                    probs.append(f'{key}_value_mismatch')
                            except Exception:
                                probs.append(f'{key}_non_numeric')
            if probs:
                protocol_bad += 1
                if len(proto_failures) < 50:
                    proto_failures.append(dict(pair_id=pid, problems=probs))
            else:
                proto_passed += 1
        for tag in tags:
            sel = selections[tag][pid]
            rec = dict(contract_ok=(pid not in contract_fail[tag]),
                       contract_errors=contract_fail[tag].get(pid, []),
                       selection=sel)
            # oracle valid candidates
            allT = []
            try:
                allT = [np.asarray(c['T'], float) for c in d4[pid]['candidates']] + \
                       [np.asarray(c['T'], float) for c in var_data[tag]['rows'][pid]['candidates']]
                validTs = [T for T in allT if valid_T(T)]
                if pid not in contract_fail[tag] and len(validTs) == len(allT) and len(allTs := allT) >= 1:
                    cm = _cand_metrics(np.asarray(validTs, float), T_c2i, S)
                    rec['oracle'] = dict(ok=True, n_valid_candidates=int(len(validTs)),
                                         min_RRE=float(np.min(cm['RRE'])),
                                         has_lt5=bool((cm['RRE'] < 5).any()),
                                         has_lt10=bool((cm['RRE'] < 10).any()))
                    oracle[tag][pid] = rec['oracle']
                else:
                    rec['oracle'] = dict(ok=False, n_valid_candidates=int(len(validTs)))
                    oracle[tag][pid] = None
            except Exception as e:
                rec['oracle'] = dict(ok=False, n_valid_candidates=None,
                                     error='oracle_exception:' + repr(e))
                oracle[tag][pid] = None
            if not sel.get('ok'):
                m = invalid_metric('selection_error:' + str(sel.get('error')))
            else:
                try:
                    m = eval_ours_pair(np.asarray(sel['T'], float), T_c2i, Q)
                    if not valid_metric(m):
                        m = invalid_metric('nonfinite_metric')
                except Exception as e:
                    m = invalid_metric('metric_exception:' + repr(e))
                    eval_errors.append((pid, tag + ':' + repr(e)))
            metrics[tag][pid] = m
            rec['metric'] = m
            o[tag] = rec
        out_rows.append(o)
        if (k + 1) % 200 == 0 or (k + 1) == len(ids):
            print(f'{a.dataset} eval {k+1}/{len(ids)} elapsed={time.time()-t_all:.1f}s', flush=True)

    summaries = {tag: summarize(metrics[tag], ids, scenes) for tag in tags}
    base_summary = summarize(base_metrics, ids, scenes) if basem is not None else None
    comparisons = {}
    for tag in tags:
        comparisons[f'{tag}_vs_tf_global_v2'] = dict(
            RRE_lt5=wl(metrics[tag], base_metrics, ids,
                       lambda m: m.get('RRE') is not None and m['RRE'] < 5),
            RRE_lt10=wl(metrics[tag], base_metrics, ids,
                        lambda m: m.get('RRE') is not None and m['RRE'] < 10),
            RR=wl(metrics[tag], base_metrics, ids, lambda m: int(m.get('RR', 0)) == 1))
    for tag in tags:
        summaries[tag]['n_contract_failures'] = int(len(contract_fail[tag]))
        summaries[tag]['n_pool_underfills'] = int(sum(
            1 for p in ids if selections[tag][p].get('ok') and selections[tag][p].get('pool_underfill')))
        summaries[tag]['n_sp_candidates_min'] = int(min(
            len(var_data[tag]['rows'][p]['candidates']) for p in ids))
        summaries[tag]['n_sp_candidates_max'] = int(max(
            len(var_data[tag]['rows'][p]['candidates']) for p in ids))
    oracle_sum = {}
    for tag in tags:
        vals = [oracle[tag][p] for p in ids if oracle[tag].get(p) and oracle[tag][p].get('ok')]
        oracle_sum[tag] = dict(
            n_pairs_with_oracle=len(vals),
            n_valid_candidates_min=min((v['n_valid_candidates'] for v in vals), default=None),
            n_valid_candidates_max=max((v['n_valid_candidates'] for v in vals), default=None),
            mean_min_RRE_pooled=float(np.mean([v['min_RRE'] for v in vals])) if vals else None,
            median_min_RRE_pooled=float(np.median([v['min_RRE'] for v in vals])) if vals else None,
            n_lt5=int(sum(v['has_lt5'] for v in vals)),
            n_lt10=int(sum(v['has_lt10'] for v in vals)))
    timing = {}
    for tag in tags:
        secs = [var_data[tag]['rows'][p].get('sec') for p in ids
                if isinstance(var_data[tag]['rows'].get(p), dict)]
        secs = [float(x) for x in secs if isinstance(x, (int, float)) and math.isfinite(float(x))]
        timing[tag] = dict(
            jobs=var_data[tag]['top'].get('meta', {}).get('jobs'),
            struct_sec_mean=float(np.mean(secs)) if secs else None,
            struct_sec_median=float(np.median(secs)) if secs else None,
            selection_sec_mean=float(np.mean(sel_times[tag])) if sel_times[tag] else None,
            note='archived per-pair proposal sec + selector; excludes DA3/prebuild/offline eval; not measured end-to-end FPS')
    complete = (len(eval_errors) == 0 and protocol_bad == 0 and
                (a.baseline_file is None or proto_checked == len(ids)) and
                all(len(contract_fail[t]) == 0 for t in tags) and
                all(oracle_sum[t]['n_pairs_with_oracle'] == len(ids) and
                    oracle_sum[t]['n_valid_candidates_min'] is not None for t in tags))
    meta = dict(dataset=a.dataset, pairs_file=a.pairs_file, n=len(ids),
                n_scenes=len(set(scenes.values())), scenes=dict(Counter(scenes.values())),
                variant_files={tag: path for tag, path in variants},
                variant_specs={tag: var_data[tag]['spec'] for tag in tags},
                d4_candidates=a.d4_candidates, baseline_file=a.baseline_file,
                baseline_compare_json=a.baseline_compare_json,
                baseline_compare_status=('not_run' if compare_map is None else
                                         ('passed' if protocol_bad == 0 and proto_checked == len(ids) else 'failed')),
                baseline_compare_checked=proto_checked, baseline_compare_passed=proto_passed,
                baseline_protocol_mismatches=protocol_bad, baseline_compare_failures=proto_failures,
                evaluation_complete=bool(complete), n_eval_errors=len(eval_errors),
                selector='rot_cluster10 sigma=10deg over D4 13 + actual SP slots; all valid',
                protocol_note='AGENTS.md unified v2; pose-only IR/FMR=N/A; fixed manifest denominator; GT offline only',
                environment_note='candidate generation locked to return-freereg py3.8.5; verified via per-file meta',
                full_mode=bool(full_mode), smoke_mode=bool(a.smoke))
    out = dict(meta=meta, summary=dict(
        tf_global_v2_d5_top1=base_summary,
        **summaries), oracle=oracle_sum, comparisons=comparisons,
        timing=timing, rows=out_rows)
    outp = ROOT / a.out; outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(outp, 'w'), indent=1, allow_nan=False)
    print(json.dumps(dict(evaluation_complete=complete, n_eval_errors=len(eval_errors),
                          protocol_bad=protocol_bad,
                          summary={k: {kk: v.get(kk) for kk in
                                       ('n','n_valid_pairs','RR','bad_pose_total',
                                        'RRE_mean','RRE_median','RRE_lt5_count','RRE_lt10_count',
                                        'RRE_lt5_rate','RRE_lt10_rate','RTE_mean','RTE_median',
                                        'n_contract_failures','n_pool_underfills') if kk in v}
                                   for k, v in out['summary'].items()},
                          oracle=oracle_sum, comparisons=comparisons, timing=timing), indent=1), flush=True)
    print('SAVED', outp, flush=True)
    raise SystemExit(0 if complete else 3)

if __name__ == '__main__':
    main()
