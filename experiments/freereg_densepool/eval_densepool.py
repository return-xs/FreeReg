"""Phase-2 GT-only AGENTS v2 evaluator for dense-pool x M_dual.

Before loading any GT manifest, validates selection meta/bindings and replays
the deterministic pool_dense + M_dual rule from frozen inference-side context.
Then evaluates the selected original T_i2c and the frozen default T with
eval_agreement_v2.eval_ours_pair(T_i2c, inv(source_pose)@target_pose, cloud)
(fixed manifest denominator; pose-only IR/FMR=N/A).
"""
from __future__ import annotations
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import argparse, json, platform, sys, time
from pathlib import Path
import numpy as np

ROOT = Path('/home/data/return/paper_exam/FreeReg')
EXP = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(EXP))
from densepool_common import (
    OUT, DATASET_KEYS, DATASET_FILE_PREFIX, SPECS, SELECTOR_VERSION, RULE_SPEC,
    NONWORSE_TOL, EXPECTED_PINNED_SHA256, ensure_output_path, read_json,
    write_json, to_builtin, sha256_file, require_int, verify_pinned_hash,
    load_dataset_context, dense_selection_from_row, pose_sha256,
)
from experiments.freereg_coarsepose.eval_agreement_v2 import eval_ours_pair
from experiments.freereg_rgbdv2.eval_rgbdv2 import _summarize, _paired

DEFAULT_REPRO_TOL = 1e-6
SUMMARY_KEYS = ('RR', 'RRE_mean', 'RRE_median', 'RTE_mean', 'RTE_median',
                'bad_pose_rate', 'bad_pose_total', 'n_valid_pairs')
FINITE_KEYS = ('RR', 'RRE_mean', 'RRE_median', 'RTE_mean', 'RTE_median',
               'bad_pose_rate')


def _finite_metrics(d, label):
    for k in FINITE_KEYS:
        v = d.get(k)
        if v is None or not np.isfinite(float(v)):
            raise ValueError(f'{label}: missing/nonfinite {k}')
    for k in ('bad_pose_total', 'n_valid_pairs'):
        if d.get(k) is None:
            raise ValueError(f'{label}: missing {k}')


def _compare_rows_for_replay(sel_doc, ctx, dataset):
    meta = sel_doc.get('meta') or {}
    if meta.get('stage') != 'phase1_densepool_selection' or meta.get('dataset') != dataset:
        raise ValueError('selection meta stage/dataset mismatch')
    if meta.get('complete') is not True or meta.get('subset') is not False:
        raise ValueError('selection is not complete official')
    if meta.get('rule') != RULE_SPEC:
        raise ValueError('selection rule metadata mismatch')
    if require_int(meta.get('n_errors', -1), 'meta.n_errors') != 0:
        raise ValueError('selection meta n_errors != 0')
    n = require_int(meta.get('n'), 'meta.n')
    nm = require_int(meta.get('n_manifest'), 'meta.n_manifest')
    if n != ctx['meta']['n_pairs'] or nm != ctx['meta']['n_pairs']:
        raise ValueError('selection n/n_manifest mismatch')
    if meta.get('binding') != ctx['meta']:
        raise ValueError('selection binding does not match current inference-side context')
    rows = sel_doc.get('rows')
    if not isinstance(rows, list) or len(rows) != len(ctx['rows']):
        raise ValueError('selection rows length mismatch')
    for saved, cx in zip(rows, ctx['rows']):
        if not isinstance(saved, dict) or saved.get('pair_id') != cx['pair_id'] or saved.get('scene') != cx['scene']:
            raise ValueError(f"selection pair order mismatch {cx['pair_id']}")
        sel = dense_selection_from_row(cx['row'], dataset)
        for field in ('pool_unique_indices', 'pool_dense_indices'):
            got = saved.get(field)
            if not isinstance(got, list) or any(isinstance(x, bool) or not isinstance(x, int) for x in got):
                raise ValueError(f"{field} must be list of strict ints {cx['pair_id']}")
            if [require_int(x, field) for x in got] != sel[field]:
                raise ValueError(f"{field} replay mismatch {cx['pair_id']}")
        if require_int(saved.get('n_pool_dense'), 'n_pool_dense') != len(sel['pool_dense_indices']):
            raise ValueError(f"n_pool_dense mismatch {cx['pair_id']}")
        sv = saved.get('scores')
        if not isinstance(sv, list) or not np.array_equal(
                np.asarray(sv, dtype=np.float64), np.asarray(sel['scores'], dtype=np.float64)):
            raise ValueError(f"scores replay mismatch {cx['pair_id']}")
        j = sel['selected_pool_index']; Ts = cx['Ts']; T = Ts[j]
        cid = cx['row']['candidate_ids'][j]
        st = saved.get('selected') or {}
        if (require_int(st.get('pool_index'), 'selected.pool_index') != j or
                st.get('candidate_id') != cid or
                st.get('source') != sel['selected_source'] or
                require_int(st.get('rank'), 'selected.rank') != int(sel['selected_rank']) or
                float(st.get('score')) != float(sel['selected_score']) or
                st.get('pose_sha256') != pose_sha256(T) or
                not np.array_equal(np.asarray(st.get('T'), dtype=np.float64), T)):
            raise ValueError(f"selected replay mismatch {cx['pair_id']}")
        d = saved.get('default_selected') or {}
        Td = cx['default_T']
        if (require_int(d.get('pool_index'), 'default.pool_index') != int(cx['default_pool_index']) or
                d.get('candidate_id') != cx['default_candidate_id'] or
                d.get('source') != cx['default_source'] or
                require_int(d.get('rank'), 'default.rank') != int(cx['default_rank']) or
                d.get('pose_sha256') != pose_sha256(Td) or
                not np.array_equal(np.asarray(d.get('T'), dtype=np.float64), Td)):
            raise ValueError(f"default_selected replay mismatch {cx['pair_id']}")
    return rows


def _validate_summary_reference_file(dataset, spec, ctx):
    """Validate frozen 7S/ScanNet summary provenance and return refs."""
    verify_pinned_hash(dataset, 'reference_summary')
    path = spec['reference_summary']
    doc = read_json(path)
    meta = doc.get('meta') or {}
    if doc.get('dataset') != dataset or require_int(doc.get('n_pairs', -1), 'ref.n_pairs') != spec['n_pairs']:
        raise ValueError(f'{dataset}: summary reference dataset/n mismatch')
    if meta.get('dataset') != dataset or require_int(meta.get('n', -1), 'ref.meta.n') != spec['n_pairs']:
        raise ValueError(f'{dataset}: summary reference meta dataset/n mismatch')
    if meta.get('selector_version') != 'multirep_diag_control_scannet_20261221':
        raise ValueError(f'{dataset}: summary reference selector_version mismatch')
    gt_sha = verify_pinned_hash(dataset, 'gt_manifest')
    if (meta.get('manifest_hash') or {}).get('sha256') != gt_sha:
        raise ValueError(f'{dataset}: summary reference GT manifest SHA mismatch')
    if meta.get('inference_manifest_source_manifest_sha256') != gt_sha:
        raise ValueError(f'{dataset}: summary reference source manifest SHA mismatch')
    if (meta.get('inference_manifest_hash') or {}).get('sha256') != sha256_file(spec['inference_manifest']):
        raise ValueError(f'{dataset}: summary reference inference manifest SHA mismatch')
    ph = meta.get('proposal_hashes') or {}
    if set(ph.keys()) != set(ctx['proposal_digests'].keys()):
        raise ValueError(f'{dataset}: summary reference proposal hash set mismatch')
    for k, expected in ctx['proposal_digests'].items():
        if ph[k].get('sha256') != expected:
            raise ValueError(f'{dataset}: summary reference proposal hash mismatch {k}')
        if Path(ph[k].get('path', '')).resolve() != Path(spec['proposal_files'][k]).resolve():
            raise ValueError(f'{dataset}: summary reference proposal path mismatch {k}')
    default_ref = doc.get('default_reproduced')
    da3_ref = doc.get('da3_reference')
    if not isinstance(default_ref, dict) or not isinstance(da3_ref, dict):
        raise ValueError(f'{dataset}: summary reference sections missing')
    _finite_metrics(default_ref, f'{dataset}.default_reference')
    _finite_metrics(da3_ref, f'{dataset}.da3_reference')
    if meta.get('target_da3_RR') is not None and abs(float(meta['target_da3_RR']) - float(da3_ref['RR'])) > 1e-12:
        raise ValueError(f'{dataset}: summary reference target_da3_RR mismatch')
    out_default = {k: default_ref.get(k) for k in SUMMARY_KEYS}
    out_da3 = {k: da3_ref.get(k) for k in SUMMARY_KEYS}
    if any(v is None for v in out_default.values()) or any(v is None for v in out_da3.values()):
        raise ValueError(f'{dataset}: summary reference missing metrics')
    _finite_metrics(out_default, f'{dataset}.default'); _finite_metrics(out_da3, f'{dataset}.da3')
    return out_default, out_da3, str(path), sha256_file(path)


def _validate_rgbd_default_reference(spec, ctx):
    verify_pinned_hash('rgbdv2', 'reference_summary')
    path = spec['reference_summary']; doc = read_json(path)
    if doc.get('dataset') != 'rgbdv2' or require_int(doc.get('n', -1), 'r0_eval.n') != spec['n_pairs']:
        raise ValueError('rgbdv2 default reference dataset/n mismatch')
    proto = doc.get('protocol')
    if not isinstance(proto, str) or 'AGENTS v2' not in proto or 'fixed manifest 231' not in proto:
        raise ValueError('rgbdv2 default reference protocol mismatch')
    sel_path = Path(doc.get('selection_file', ''))
    if not sel_path.is_absolute():
        sel_path = ROOT / sel_path
    bind = doc.get('binding') or {}
    inf_sha = sha256_file(spec['inference_manifest'])
    if bind.get('inference_manifest_sha256') != inf_sha or bind.get('gt_manifest_inference_sha256') != inf_sha:
        raise ValueError('rgbdv2 default reference manifest binding mismatch')
    if bind.get('proposal_file_sha256') != ctx['proposal_digests']:
        raise ValueError('rgbdv2 default reference proposal binding mismatch')
    if sel_path.resolve() != Path(spec['evidence']).resolve():
        raise ValueError('rgbdv2 default reference selection path mismatch')
    if sha256_file(sel_path) != EXPECTED_PINNED_SHA256['rgbdv2']['evidence']:
        raise ValueError('rgbdv2 default reference selection SHA mismatch')
    ref = doc.get('methods', {}).get('default')
    if not isinstance(ref, dict):
        raise ValueError('rgbdv2 default reference methods.default missing')
    _finite_metrics(ref, 'rgbdv2.default_reference')
    out = {k: ref.get(k) for k in SUMMARY_KEYS}
    if any(v is None for v in out.values()):
        raise ValueError('rgbdv2 default reference missing metrics')
    return out, str(path), sha256_file(path)


def _validate_rgbd_da3_reference(spec):
    verify_pinned_hash('rgbdv2', 'da3_reference')
    path = spec['da3_reference']; doc = read_json(path)
    if doc.get('dataset') != 'rgbdv2':
        raise ValueError('rgbdv2 DA3 reference dataset mismatch')
    meta = doc.get('meta') or {}
    if meta.get('complete') is not True:
        raise ValueError('rgbdv2 DA3 reference meta not complete')
    proto = doc.get('protocol') or {}
    if require_int(proto.get('n', -1), 'da3.protocol.n') != spec['n_pairs'] or \
            require_int(proto.get('fixed_denominator', -1), 'da3.fixed_denominator') != spec['n_pairs']:
        raise ValueError('rgbdv2 DA3 reference fixed denominator mismatch')
    if meta.get('manifest_sha256') != verify_pinned_hash('rgbdv2', 'gt_manifest'):
        raise ValueError('rgbdv2 DA3 reference GT manifest SHA mismatch')
    if meta.get('inference_manifest_sha256') != sha256_file(spec['inference_manifest']):
        raise ValueError('rgbdv2 DA3 reference inference manifest SHA mismatch')
    vl = meta.get('variant_layers')
    if not isinstance(vl, dict) or vl.get('l246') != [2, 4, 6] or vl.get('l046') != [0, 4, 6]:
        raise ValueError('rgbdv2 DA3 reference variant layers mismatch')
    out = {}
    for key in ('da3_prune_l246', 'da3_prune_l046'):
        v = (doc.get('methods') or {}).get(key)
        if not isinstance(v, dict):
            raise ValueError(f'rgbdv2 DA3 reference missing {key}')
        if require_int(v.get('n', -1), f'{key}.n') != spec['n_pairs'] or \
                require_int(v.get('n_scenes', -1), f'{key}.n_scenes') != 4 or \
                require_int(v.get('n_valid_pairs', -1), f'{key}.n_valid_pairs') != spec['n_pairs']:
            raise ValueError(f'rgbdv2 DA3 reference incomplete summary {key}')
        _finite_metrics(v, f'rgbdv2.{key}')
        o = {k: v.get(k) for k in SUMMARY_KEYS}
        if any(x is None for x in o.values()):
            raise ValueError(f'rgbdv2 DA3 reference missing metric {key}')
        _finite_metrics(o, f'rgbdv2.{key}.subset')
        out[key.replace('da3_prune_', '')] = o
    return out, str(path), sha256_file(path)


def _write_result(out_path, out):
    outp = ensure_output_path(out_path)
    write_json(outp, to_builtin(out))
    return outp


def _delta(new, ref):
    out = {}
    for k in SUMMARY_KEYS:
        a = new.get(k); b = ref.get(k)
        out[k] = None if (a is None or b is None) else float(a) - float(b)
    return out


def _checks(new, default, da3, dataset):
    nonworse = {}
    for k in ('RRE_mean', 'RRE_median', 'RTE_mean', 'RTE_median',
              'bad_pose_rate', 'bad_pose_total'):
        nonworse[k] = bool(new[k] is not None and default[k] is not None and
                           float(new[k]) <= float(default[k]) + NONWORSE_TOL)
    nonworse['n_valid_pairs'] = bool(int(new['n_valid_pairs']) >= int(default['n_valid_pairs']))
    required_defined = all(new.get(k) is not None for k in SUMMARY_KEYS) and \
        all(default.get(k) is not None for k in SUMMARY_KEYS)
    no_zero_valid = all(int(s['n_valid']) > 0 for s in new['per_scene']) and \
        all(int(s['n_valid']) > 0 for s in default['per_scene'])
    if dataset == 'rgbdv2':
        rr_l246 = bool(float(new['RR']) > float(da3['l246']['RR']))
        rr_l046 = bool(float(new['RR']) > float(da3['l046']['RR']))
        rr_gt_da3 = bool(rr_l246 and rr_l046)
        checks = dict(
            RR_gt_DA3_l246=rr_l246, RR_gt_DA3_l046=rr_l046, RR_gt_both_DA3=rr_gt_da3,
            nonworse_default=nonworse, all_nonworse_default=bool(all(nonworse.values())),
            required_metrics_defined=bool(required_defined),
            no_scene_without_valid_pose=bool(no_zero_valid))
    else:
        rr_gt = bool(float(new['RR']) > float(da3['RR']))
        checks = dict(
            RR_gt_DA3=rr_gt, nonworse_default=nonworse,
            all_nonworse_default=bool(all(nonworse.values())),
            required_metrics_defined=bool(required_defined),
            no_scene_without_valid_pose=bool(no_zero_valid))
    checks['all_required_and_regression_checks_pass'] = bool(
        checks.get('RR_gt_both_DA3', checks.get('RR_gt_DA3')) and
        checks['all_nonworse_default'] and checks['required_metrics_defined'] and
        checks['no_scene_without_valid_pose'])
    return checks


def _load_references(dataset, spec, ctx):
    """Return (default_ref, da3_ref, ref_path, ref_sha, da3_path, da3_sha)."""
    if dataset != 'rgbdv2':
        default_ref, da3_ref, ref_path, ref_sha = \
            _validate_summary_reference_file(dataset, spec, ctx)
        return default_ref, da3_ref, ref_path, ref_sha, ref_path, ref_sha
    default_ref, ref_path, ref_sha = _validate_rgbd_default_reference(spec, ctx)
    da3_ref, da3_path, da3_sha = _validate_rgbd_da3_reference(spec)
    return default_ref, da3_ref, ref_path, ref_sha, da3_path, da3_sha


def run_one(dataset, selection_path, out_path):
    t0 = time.time()
    spec = SPECS[dataset]
    sel_doc = read_json(selection_path)
    # ---- Phase-1 replay/validation BEFORE GT ----
    ctx = load_dataset_context(dataset)
    rows = _compare_rows_for_replay(sel_doc, ctx, dataset)
    inf_rows = ctx['inference_rows']
    rows_by_id = {r['pair_id']: r for r in rows}
    ids = [r['pair_id'] for r in inf_rows]
    default_ref, da3_ref, ref_path, ref_sha, da3_path, da3_sha = \
        _load_references(dataset, spec, ctx)

    # ---- GT-only boundary ----
    verify_pinned_hash(dataset, 'gt_manifest')
    gt_doc = json.load(open(spec['gt_manifest']))
    if dataset == 'rgbdv2' and gt_doc.get('inference_manifest_sha256') != sha256_file(spec['inference_manifest']):
        raise ValueError('rgbdv2 GT manifest inference manifest SHA mismatch')
    gt_rows = gt_doc.get('pairs')
    if not isinstance(gt_rows, list) or len(gt_rows) != spec['n_pairs']:
        raise ValueError('GT manifest pair count mismatch')
    if [r.get('pair_id') for r in gt_rows] != ids:
        raise ValueError('GT manifest pair order/set mismatch')
    for gr, ir in zip(gt_rows, inf_rows):
        for k, v in ir.items():
            if k not in gr or gr[k] != v:
                raise ValueError(f"GT whitelist field {k} missing/mismatch {gr.get('pair_id')}")
        for k in ('pair_id', 'scene', 'image_file', 'cloud_file', 'target_cloud'):
            if k not in gr:
                raise ValueError(f"GT required field {k} missing {ir.get('pair_id')}")
    scene_map = {gr['pair_id']: gr['scene'] for gr in gt_rows}
    new_met = {}; def_met = {}; pair_out = []
    cloud_cache = {}
    for gr in gt_rows:
        pid = gr['pair_id']
        if gr['target_cloud'] not in cloud_cache:
            cloud_cache[gr['target_cloud']] = np.load(gr['target_cloud']).astype(np.float64)
        pcd = cloud_cache[gr['target_cloud']]
        T_gt = np.linalg.inv(np.asarray(gr['source_pose'], dtype=np.float64)) @ \
            np.asarray(gr['target_pose'], dtype=np.float64)
        if 'T_gt_c2i' in gr and not np.allclose(T_gt, np.asarray(gr['T_gt_c2i'], dtype=np.float64), atol=1e-9):
            raise ValueError(f'T_gt convention mismatch {pid}')
        sr = rows_by_id[pid]
        T_new = np.asarray(sr['selected']['T'], dtype=np.float64)
        T_def = np.asarray(sr['default_selected']['T'], dtype=np.float64)
        mn = eval_ours_pair(T_new, T_gt, pcd)
        md = eval_ours_pair(T_def, T_gt, pcd)
        new_met[pid] = mn; def_met[pid] = md
        pair_out.append(dict(pair_id=pid, scene=gr['scene'], new=to_builtin(mn), default=to_builtin(md)))
    new_sum = _summarize(new_met, ids, scene_map)
    def_sum = _summarize(def_met, ids, scene_map)
    repro_diffs = {}
    for k in SUMMARY_KEYS:
        a = def_sum.get(k); b = default_ref.get(k)
        if a is None or b is None:
            raise ValueError(f'default reproduction metric missing {k}')
        d = abs(float(a) - float(b))
        repro_diffs[k] = float(d)
        if d > DEFAULT_REPRO_TOL:
            raise ValueError(f'default summary reproduction mismatch {dataset} {k}: {a} vs {b}')
    checks = _checks(new_sum, def_sum, da3_ref, dataset)
    paired = _paired(def_met, new_met, scene_map, ids)
    ident_err = abs(float(paired['delta_RR_macro']) - (float(new_sum['RR']) - float(def_sum['RR'])))
    if ident_err > 1e-9:
        raise ValueError(f'paired RR identity mismatch {dataset}: {ident_err}')
    if dataset == 'rgbdv2':
        deltas_da3 = {v: _delta(new_sum, da3_ref[v]) for v in ('l246', 'l046')}
    else:
        deltas_da3 = _delta(new_sum, da3_ref)
    out = dict(
        dataset=dataset,
        protocol=dict(
            n=spec['n_pairs'], fixed_denominator=spec['n_pairs'],
            evaluator='eval_agreement_v2.eval_ours_pair(T_i2c, inv(source_pose)@target_pose, target_cloud)',
            pose_only=True, IR='N/A', FMR='N/A', num_corr='N/A',
            aggregation='per-scene mean/median then equal-weight scene macro; bad_pose_total summed; invalid pose keeps denominator (RR=0,bad=true,RRE/RTE=null)',
            paired_identity='delta_RR_macro = mean_s (repairs_s-regressions_s)/N_s',
        ),
        method=new_sum,
        default=def_sum,
        default_reference=default_ref,
        da3_reference=da3_ref,
        deltas_vs_default=_delta(new_sum, def_sum),
        deltas_vs_da3=deltas_da3,
        paired_vs_default=paired,
        checks=checks,
        pairs=pair_out,
        meta=dict(
            complete=True, dataset=dataset,
            selection=str(Path(selection_path).resolve()), selection_sha256=sha256_file(selection_path),
            binding=sel_doc['meta']['binding'],
            gt_manifest=str(spec['gt_manifest']), gt_manifest_sha256=sha256_file(spec['gt_manifest']),
            default_reference_path=ref_path, default_reference_sha256=ref_sha,
            default_reproduction_tolerance=DEFAULT_REPRO_TOL,
            default_reproduction_abs_diff=repro_diffs,
            da3_reference_path=da3_path, da3_reference_sha256=da3_sha,
            paired_identity_abs_error=float(ident_err),
            nonworse_tolerance=NONWORSE_TOL,
            exploratory_disclosure='Architecture selected after screening three test datasets; frozen post-hoc exploratory evaluation, not blind confirmation; per-pair selection uses no GT.',
            no_new_refinement=True,
            wall_s=float(time.time() - t0),
            env=dict(platform=platform.platform(), cpu_count=os.cpu_count()),
        ),
    )
    outp = _write_result(out_path, out)
    print('DONE eval', dataset, 'RR %.6f RRE %.4f/%.4f RTE %.4f/%.4f bad %d valid %d checks_pass %s wall %.1fs' %
          (new_sum['RR'], new_sum['RRE_mean'], new_sum['RRE_median'], new_sum['RTE_mean'],
           new_sum['RTE_median'], new_sum['bad_pose_total'], new_sum['n_valid_pairs'],
           checks['all_required_and_regression_checks_pass'], out['meta']['wall_s']), flush=True)
    print('  default_repro max_diff %.3g' % max(repro_diffs.values()), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', choices=list(DATASET_KEYS), required=True)
    ap.add_argument('--selection', default=None)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    prefix = DATASET_FILE_PREFIX[a.dataset]
    sel = a.selection or str(OUT / f'{prefix}_selection.json')
    out = a.out or str(OUT / f'{prefix}_eval.json')
    run_one(a.dataset, sel, out)


if __name__ == '__main__':
    main()
