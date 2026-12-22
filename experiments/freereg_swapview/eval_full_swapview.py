"""Full 7Scenes/ScanNet evaluation of current SwapView config integrated with TF-Global.

Current config: TF-Global D4 13 candidates + Structural-prior v2 13 candidates =
26 candidate slots; RRE-only rotation-candidate consensus selector (sigma=10 deg)
picks top-1 coarse pose (pose-only output; no translation refinement).

Evaluation strictly follows AGENTS.md unified v2 protocol:
  T_gt_c2i = inv(source_pose) @ target_pose; candidate T is T_s2t and eval_ours_pair
  computes RR (target-cloud RMSE < 0.1m using output pose as T_est), RRE/RTE over all
  pose-valid pairs, bad_pose = RRE>=5 or RTE>=0.1 or invalid; per-scene then equal-weight
  macro across scenes; all manifest pairs fixed denominator; IR/FMR N/A for pose-only.
GT only used offline here; candidate selection/consensus reads no GT.
"""
from __future__ import annotations
import argparse, json, os, sys, time, traceback
from collections import Counter
from pathlib import Path
import numpy as np
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1'); os.environ.setdefault('MKL_NUM_THREADS', '1')
ROOT = Path('/home/data/return/paper_exam/FreeReg'); sys.path.insert(0, str(ROOT))
from experiments.freereg_swapview.swapview_common import load_manifest, get_K, T_gt_s2t
from experiments.freereg_coarsepose.eval_agreement_v2 import eval_ours_pair, valid_T
from experiments.freereg_swapview.eval_rre_coarse_fine import _json_default

CLUSTER_SIGMA_DEG = 10.0
NEW_METHOD = 'ours_swapview_rot_cluster10'
BASELINE_METHOD = 'tf_global_conf_adap_v2'

PROTOCOL = dict(
    IR_radius=0.05, depth_limit=6.0, IR_FMR_thr=0.1, RMSE_thr=0.1,
    RRE_bad=5.0, RTE_bad=0.1,
    PnP='cv2.solvePnPRansac SOLVEPNP_P3P iters=50000 reproj=8.0 (not needed: pose-only output)',
    GT='cloud_to_image = inv(image_pose) @ cloud_pose; source->target T_s2t evaluated via inverse',
    aggregation='per-scene then equal-weight macro across scenes; full manifest fixed denominator')


def invalid_metrics():
    return dict(num_corr=None, IR=None, FMR=None, RR=0, pose_valid=False,
                RRE=None, RTE=None, bad_pose=True, rmse=None)


def load_rows_unique(path, name):
    if not path:
        return None, None
    p = ROOT / path
    if not p.is_file():
        raise SystemExit(f'missing {name}: {path}')
    d = json.load(open(p))
    rows = d.get('rows', d.get('records'))
    if rows is None:
        raise SystemExit(f'no rows/records in {name}: {path}')
    ids = [r['pair_id'] for r in rows]
    if len(ids) != len(set(ids)):
        raise SystemExit(f'duplicate pair_id in {name}')
    top_meta = {k: v for k, v in d.items() if k not in ('rows', 'records', 'pairs')}
    return {r['pair_id']: r for r in rows}, top_meta


def validate_candidate_meta(dataset, d4_meta, st_meta):
    """Refuse wrong-ablation / wrong-version candidate files (global config)."""
    if not isinstance(d4_meta, dict) or d4_meta.get('dataset') != dataset or \
            list(d4_meta.get('seeds', [])) != [0, 1] or int(d4_meta.get('stage2_top', -1)) != 4 or \
            int(d4_meta.get('n_cand_top', -1)) != 20:
        raise SystemExit('D4 candidate config contract mismatch: ' + json.dumps(d4_meta, default=str)[:500])
    # structural row meta checked per pair; top-level dataset if present must match
    if isinstance(st_meta, dict) and st_meta.get('dataset') not in (None, dataset):
        raise SystemExit('Structural candidate top-level dataset mismatch')
    if isinstance(st_meta, dict) and st_meta.get('algorithm_version') not in (None, 'structural_prior_v2_fixed_20261219'):
        raise SystemExit('Structural candidate algorithm_version mismatch: ' + str(st_meta.get('algorithm_version')))


def check_struct_row_contract(row):
    if not isinstance(row, dict) or row.get('error'):
        return 'missing/error structural row'
    m = row.get('meta')
    if not isinstance(m, dict):
        return 'missing structural row meta'
    req = dict(version='structural_prior_v2_fixed', n_rot_starts=64, normal_samples=200,
               normal_kappa=10.0, normal_uniform_sample=True, rotation_opt=True,
               translation_prior='corr', pool_n=13, corr_trans_bound=2.0)
    for k, v in req.items():
        if m.get(k) != v:
            return f'structural meta contract mismatch {k}={m.get(k)!r} expected {v!r}'
    if m.get('normal_seed') != 0 or m.get('corr_voxel') != 0.10 or m.get('corr_smooth') != 0.8:
        return f'structural meta frozen scalar mismatch'
    return None


def check_slots(cands, label):
    if not isinstance(cands, list) or len(cands) != 13:
        return f'{label} slot count {len(cands) if isinstance(cands, list) else None} != 13'
    for i, c in enumerate(cands):
        if not isinstance(c, dict) or 'T' not in c:
            return f'{label} slot {i} missing T'
        if c.get('rank') != i:
            return f'{label} slot {i} rank {c.get("rank")!r} != {i}'
    return None


def cluster_scores(Ts, sigma_deg=CLUSTER_SIGMA_DEG):
    R = np.stack([np.asarray(T, float)[:3, :3] for T in Ts], 0)
    tr = np.einsum('aij,bij->ab', R, R)
    ang = np.degrees(np.arccos(np.clip((tr - 1.0) / 2.0, -1.0, 1.0)))
    K = np.exp(-0.5 * (ang / float(sigma_deg)) ** 2)
    return K.sum(axis=1)


def select_cluster(d4_Ts, st_Ts, sigma_deg=CLUSTER_SIGMA_DEG):
    Ts = list(d4_Ts) + list(st_Ts)
    ok = [valid_T(T) for T in Ts]
    if not any(ok):
        return None
    idx_ok = [i for i, x in enumerate(ok) if x]
    Ts_ok = [np.asarray(Ts[i], float) for i in idx_ok]
    sc = cluster_scores(Ts_ok, sigma_deg)
    finite = np.isfinite(sc)
    if not finite.any():
        return None
    sc = np.where(finite, sc, -np.inf)
    bi = int(np.argmax(sc))
    pool_i = int(idx_ok[bi])
    return dict(T=np.asarray(Ts[pool_i], float), pool_index=pool_i,
                source='d4' if pool_i < len(d4_Ts) else 'struct',
                score=float(sc[bi]), n_valid_candidates=len(idx_ok))


def _scene_macro(vals):
    vals = [float(x) for x in vals if x is not None and np.isfinite(x)]
    return float(np.mean(vals)) if vals else None


def summarize_method(rows, method):
    scenes = sorted({r['scene'] for r in rows})
    per_scene = []
    # fixed denominator per scene
    for sc in scenes:
        sub = [r for r in rows if r['scene'] == sc]
        mets = [r[method]['metrics'] for r in sub]
        n = len(sub)
        rr = [int(m.get('RR', 0)) for m in mets]
        bad = [bool(m.get('bad_pose', True)) for m in mets]
        pv = [bool(m.get('pose_valid')) and m.get('RRE') is not None and m.get('RTE') is not None
              and np.isfinite(m['RRE']) and np.isfinite(m['RTE']) for m in mets]
        rre = [float(m['RRE']) for m, ok in zip(mets, pv) if ok]
        rte = [float(m['RTE']) for m, ok in zip(mets, pv) if ok]
        per_scene.append(dict(
            scene=sc, n=n, n_valid=int(sum(pv)),
            RR=float(np.mean(rr)) if n else None,
            RRE_mean=float(np.mean(rre)) if rre else None,
            RRE_median=float(np.median(rre)) if rre else None,
            RTE_mean=float(np.mean(rte)) if rte else None,
            RTE_median=float(np.median(rte)) if rte else None,
            bad_pose=int(sum(bad)),
            bad_pose_rate=float(np.mean([int(x) for x in bad])) if n else None,
            RRE_lt5_count=int(sum(1 for x in rre if x < 5.0)),
            RRE_lt10_count=int(sum(1 for x in rre if x < 10.0)),
            RRE_lt5_rate=(float(sum(1 for x in rre if x < 5.0) / n) if n else None),
            RRE_lt10_rate=(float(sum(1 for x in rre if x < 10.0) / n) if n else None)))
    def macro(key):
        return _scene_macro([s[key] for s in per_scene])
    return dict(
        n=len(rows), n_scenes=len(scenes), n_valid_pairs=int(sum(s['n_valid'] for s in per_scene)),
        IR=None, FMR=None,
        RR=macro('RR'), RRE_mean=macro('RRE_mean'), RRE_median=macro('RRE_median'),
        RTE_mean=macro('RTE_mean'), RTE_median=macro('RTE_median'),
        bad_pose_rate=macro('bad_pose_rate'), bad_pose_total=int(sum(s['bad_pose'] for s in per_scene)),
        RRE_lt5_count=int(sum(s['RRE_lt5_count'] for s in per_scene)),
        RRE_lt10_count=int(sum(s['RRE_lt10_count'] for s in per_scene)),
        RRE_lt5_rate=macro('RRE_lt5_rate'), RRE_lt10_rate=macro('RRE_lt10_rate'),
        per_scene=per_scene)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=['7scenes', 'scannet'])
    ap.add_argument('--pairs-file', required=True, help='full manifest JSON (pairs with pair_id)')
    ap.add_argument('--d4-candidates', required=True)
    ap.add_argument('--struct-candidates', required=True)
    ap.add_argument('--baseline-file', default=None, help='TF_GLOBAL_CONF_ADAP_V2.json records')
    ap.add_argument('--baseline-compare-json', default=None)
    ap.add_argument('--smoke', action='store_true', help='allow subset/non-full smoke evaluation')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    full_mode = not a.smoke
    if full_mode and (not a.baseline_file or not a.baseline_compare_json):
        raise SystemExit('full mode requires --baseline-file and --baseline-compare-json')
    man = load_manifest(a.dataset)
    pf = json.load(open(ROOT / a.pairs_file))
    ids = [r['pair_id'] for r in pf['pairs']]
    if len(ids) != len(set(ids)):
        raise SystemExit('duplicate pair ids in manifest')
    missing_man = [p for p in ids if p not in man]
    if missing_man:
        raise SystemExit('manifest ids missing from canonical manifest: ' + str(missing_man[:5]))
    if full_mode:
        if set(ids) != set(man.keys()) or len(ids) != len(man):
            raise SystemExit('full mode requires canonical manifest full coverage')
    scenes = {p: man[p]['scene'] for p in ids}
    d4m, d4_meta = load_rows_unique(a.d4_candidates, 'd4 candidates')
    stm, st_meta = load_rows_unique(a.struct_candidates, 'struct candidates')
    validate_candidate_meta(a.dataset, d4_meta, st_meta)
    basem, base_meta = (load_rows_unique(a.baseline_file, 'baseline file') if a.baseline_file else (None, None))
    compare_map = None
    if a.baseline_compare_json:
        cj = json.load(open(ROOT / a.baseline_compare_json))
        crows = cj.get('pairs', [])
        cids = [r['pair_id'] for r in crows]
        if len(cids) != len(set(cids)):
            raise SystemExit('duplicate pair ids in baseline compare JSON')
        compare_map = {r['pair_id']: r for r in crows}
        if full_mode and set(compare_map.keys()) != set(ids):
            raise SystemExit('baseline compare JSON coverage does not equal full manifest ids')
    t_all = time.time()
    rows = []
    protocol_mismatch = 0; compare_checked = 0; compare_passed = 0; compare_failures = []
    contract_failures = 0
    for k, pid in enumerate(ids):
        row = man[pid]
        Q = None; Tgt_c2i = None
        base_err = None; ours_err = None
        try:
            from experiments.freereg_swapview.swapview_common import paths
            pp = paths(a.dataset, row)
            Q = np.load(pp['target_cloud']).astype(np.float64)
            Tgt_c2i = np.linalg.inv(T_gt_s2t(row))
        except Exception:
            base_err = ours_err = traceback.format_exc()
        t_sel0 = time.perf_counter()
        d4row = d4m.get(pid); strow = stm.get(pid)
        contract_err = None
        sel = None; d4c = None; stc = None
        try:
            if d4row is None or strow is None:
                raise ValueError('missing candidate row')
            if d4row.get('error'):
                raise ValueError('D4 row error: ' + str(d4row.get('error'))[:300])
            st_err = check_struct_row_contract(strow)
            if st_err is not None:
                raise ValueError(st_err)
            d4c = d4row.get('candidates', []); stc = strow.get('candidates', [])
            e1 = check_slots(d4c, 'd4'); e2 = check_slots(stc, 'struct')
            if e1 or e2:
                raise ValueError('; '.join(x for x in (e1, e2) if x))
            d4_Ts = [np.asarray(c['T'], float) for c in d4c]
            st_Ts = [np.asarray(c['T'], float) for c in stc]
            sel = select_cluster(d4_Ts, st_Ts)
            if sel is None:
                raise ValueError('no valid candidate for rotation consensus')
        except Exception as ex:
            contract_err = 'contract/selection failure: ' + str(ex)
            contract_failures += 1
            ours_err = traceback.format_exc() if traceback.format_exc().strip() not in ('NoneType: None',) else str(ex)
            sel = None
        sel_s = time.perf_counter() - t_sel0
        ours_met = invalid_metrics(); base_met = invalid_metrics()
        if Q is not None and Tgt_c2i is not None and sel is not None:
            try:
                ours_met = eval_ours_pair(sel['T'], Tgt_c2i, Q)
            except Exception:
                ours_err = traceback.format_exc(); ours_met = invalid_metrics()
        if Q is not None and Tgt_c2i is not None and basem is not None:
            brec = basem.get(pid)
            try:
                if brec is None or brec.get('error') or brec.get('T') is None:
                    raise ValueError('missing/error baseline record')
                Tb = np.asarray(brec['T'], float)
                if not valid_T(Tb):
                    raise ValueError('invalid baseline T')
                base_met = eval_ours_pair(Tb, Tgt_c2i, Q)
            except Exception:
                base_err = traceback.format_exc(); base_met = invalid_metrics()
        if compare_map is not None:
            ref_row = compare_map.get(pid)
            ref = ref_row.get('ours') if isinstance(ref_row, dict) else None
            ok_ref = True
            problems = []
            if not isinstance(ref, dict):
                ok_ref = False; problems.append('missing ours dict')
            else:
                for key in ('RR', 'pose_valid', 'bad_pose', 'RRE', 'RTE', 'rmse'):
                    if key not in ref:
                        ok_ref = False; problems.append('missing field ' + key)
                if not ok_ref:
                    pass
                else:
                    for key in ('RR', 'pose_valid', 'bad_pose'):
                        rv = ref.get(key); mv = base_met.get(key)
                        if rv is None or mv is None:
                            ok_ref = False; problems.append(f'{key}: null reference/computed')
                        elif bool(rv) != bool(mv):
                            ok_ref = False; problems.append(f'{key}: computed {mv} vs ref {rv}')
                    for key in ('RRE', 'RTE', 'rmse'):
                        rv = ref.get(key); mv = base_met.get(key)
                        if (rv is None) != (mv is None):
                            ok_ref = False; problems.append(f'{key}: null asymmetry computed {mv} ref {rv}')
                        elif rv is not None:
                            try:
                                if not (np.isfinite(float(rv)) and np.isfinite(float(mv))) or abs(float(rv) - float(mv)) > 1e-6:
                                    ok_ref = False; problems.append(f'{key}: computed {mv} vs ref {rv}')
                            except Exception:
                                ok_ref = False; problems.append(f'{key}: non-numeric computed {mv} ref {rv}')
                if base_err is not None:
                    ok_ref = False; problems.append('baseline eval error: ' + str(base_err)[:200])
            compare_checked += 1
            if ok_ref:
                compare_passed += 1
            else:
                protocol_mismatch += 1
                if len(compare_failures) < 50:
                    compare_failures.append(dict(pair_id=pid, problems=problems))
        # timing: D4 candidate generation + Structural proposal + selector
        d4_t = d4row.get('time_s') if isinstance(d4row, dict) else None
        st_t = strow.get('sec') if isinstance(strow, dict) else None
        d4_t = float(d4_t) if d4_t is not None and np.isfinite(d4_t) else None
        st_t = float(st_t) if st_t is not None and np.isfinite(st_t) else None
        base_t = None
        if basem is not None and basem.get(pid) is not None:
            bt = basem[pid].get('time_s')
            base_t = float(bt) if bt is not None and np.isfinite(bt) else None
        rows.append(dict(
            pair_id=pid, scene=scenes[pid],
            ours=dict(metrics=ours_met, selection=sel, error=ours_err,
                      contract_error=contract_err,
                      sel_s=float(sel_s),
                      total_infer_s=(None if (d4_t is None or st_t is None) else float(d4_t + st_t + sel_s)),
                      components=dict(d4_s=d4_t, struct_s=st_t, selector_s=float(sel_s))),
            baseline=dict(metrics=base_met, error=base_err, time_s=base_t)))
        if (k + 1) % 200 == 0 or (k + 1) == len(ids):
            print(f"{k+1}/{len(ids)} protocol_mismatch={protocol_mismatch} elapsed={time.time()-t_all:.1f}s", flush=True)

    # summaries
    def build_summary(method):
        s = summarize_method(rows, method)
        if method == 'ours':
            # rename to new method key in final summary
            pass
        return s
    ours_sum = summarize_method(rows, 'ours')
    base_sum = summarize_method(rows, 'baseline') if basem is not None else None
    # timing summaries
    def tstats(vals):
        v = [float(x) for x in vals if x is not None and np.isfinite(x)]
        if not v:
            return dict(n=0, mean_s=None, median_s=None, max_s=None, reciprocal_mean_s=None)
        mean = float(np.mean(v))
        return dict(n=len(v), mean_s=mean, median_s=float(np.median(v)), max_s=float(np.max(v)),
                    reciprocal_mean_s=float(1.0 / mean) if mean > 0 else None)
    ours_times = [r['ours']['total_infer_s'] for r in rows]
    ours_comp = {k: tstats([r['ours']['components'][k] for r in rows]) for k in ('d4_s', 'struct_s', 'selector_s')}
    timing = dict(
        ours=dict(total=tstats(ours_times), components=ours_comp,
                  note='ARCHIVED COMPONENT TIME PROXY only (not measured single-process FPS): D4 archive time_s + Structural archive sec + consensus selector; timing boundaries differ and exclude DA3 depth inference, TF structural cache prebuild, and offline GT eval; reciprocal_mean_s is 1/mean_s'),
        baseline=dict(total=tstats([r['baseline']['time_s'] for r in rows]) if basem is not None else None,
                      note='historical TF-Global archive per-pair time_s; reciprocal_mean_s=1/mean_s; archive hardware/parallel caveat, not measured FPS'))
    meta = dict(
        dataset=a.dataset, pairs_file=a.pairs_file, n=len(rows), n_unique_ids=len(set(ids)),
        n_scenes=len(set(scenes.values())), scenes={k: int(v) for k, v in Counter(scenes.values()).items()},
        d4_candidates=a.d4_candidates, struct_candidates=a.struct_candidates,
        baseline_file=a.baseline_file, baseline_compare_json=a.baseline_compare_json,
        cluster_sigma_deg=CLUSTER_SIGMA_DEG,
        ours_method=NEW_METHOD, baseline_method=BASELINE_METHOD,
        protocol=PROTOCOL,
        pose_only_ir_fmr_none=True,
        smoke_mode=bool(a.smoke), full_mode=bool(full_mode),
        baseline_source='historical_archive TF_GLOBAL_CONF_ADAP_V2 (not re-generated by current candidate pipeline)',
        baseline_candidate_generator_caveat='archived TF-Global baseline poses come from historical environment/candidate runs; differences vs current D4+Structural config are not solely attributable to the new selection head',
        baseline_compare_status=('not_run' if compare_map is None else ('passed' if protocol_mismatch == 0 and compare_checked == len(ids) else 'failed')),
        baseline_compare_checked=int(compare_checked), baseline_compare_passed=int(compare_passed),
        baseline_protocol_mismatches=int(protocol_mismatch),
        baseline_compare_failures=compare_failures,
        contract_failures=int(contract_failures),
        no_extra_translation_refinement_after_consensus=True,
        candidate_generation_note='TF-Global D4 candidates include existing Stage-2 translation optimization and D5 ordering; Structural candidates include fixed pattern search updating rotation+translation; consensus selector adds no further translation refinement and keeps selected candidate translation unchanged',
        dev_exposure_note='dev56 (56 pairs) is contained in the 7Scenes full test manifest; full results are NOT independent confirmation; config frozen this round, no further test-time tuning',
        note='Full evaluation of current config: D4 13 + Structural v2 13 -> rotation-consensus top1 coarse pose; no training/GT in selection; pose-only IR/FMR N/A; fixed manifest denominator')
    outp = ROOT / a.out; outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(meta=meta,
                   summary={k: v for k, v in dict(dataset=a.dataset, n=len(rows),
                                                  n_scenes=len(set(scenes.values())),
                                                  protocol=PROTOCOL,
                                                  tf_global_conf_adap_v2=base_sum,
                                                  ours_swapview_rot_cluster10=ours_sum).items()},
                   timing=timing, rows=rows), open(outp, 'w'), indent=1, default=_json_default)
    print('OURS', json.dumps(ours_sum, indent=1)[:3000])
    if base_sum is not None:
        print('BASELINE', json.dumps({k: v for k, v in base_sum.items() if k != 'per_scene'}, indent=1))
    print('TIMING', json.dumps(timing, indent=1)[:2000])
    print('SAVED', outp, 'protocol_mismatch', protocol_mismatch)


if __name__ == '__main__':
    main()
