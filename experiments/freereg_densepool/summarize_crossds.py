"""Aggregate the three fixed-dataset dense-pool evaluations (Phase-2 only).

Validates each eval artifact against current GT-free context and pinned
reference files, replays all selection rows, reconstructs summaries/paired
results from per-pair metrics, validates embedded reference values and
default reproduction, recomputes strict checks, and compares stored checks
exactly before emitting the cross-dataset summary.
"""
from __future__ import annotations
import json, os, sys
from pathlib import Path
ROOT = Path('/home/data/return/paper_exam/FreeReg')
EXP = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(EXP))
from densepool_common import (
    OUT, SPECS, DATASET_FILE_PREFIX, DATASET_KEYS, write_json, to_builtin,
    sha256_file, read_json, require_int, verify_pinned_hash, load_dataset_context,
)
from eval_densepool import (
    _checks, _finite_metrics, SUMMARY_KEYS, DEFAULT_REPRO_TOL,
    _compare_rows_for_replay, _load_references,
)
from experiments.freereg_rgbdv2.eval_rgbdv2 import _summarize, _paired


def _assert_close(a, b, label, tol=1e-9):
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a.keys()) != set(b.keys()):
            raise ValueError(f'{label}: dict keys mismatch {set(a) ^ set(b)}')
        for k in a:
            _assert_close(a[k], b[k], f'{label}.{k}', tol)
        return
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            raise ValueError(f'{label}: list length mismatch')
        for i, (x, y) in enumerate(zip(a, b)):
            _assert_close(x, y, f'{label}[{i}]', tol)
        return
    if a is None or b is None:
        if a is not b:
            raise ValueError(f'{label}: null mismatch {a} vs {b}')
        return
    if isinstance(a, bool) or isinstance(b, bool):
        if a is not b:
            raise ValueError(f'{label}: bool mismatch {a} vs {b}')
        return
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        fa, fb = float(a), float(b)
        if not (fa == fa and fb == fb) or abs(fa - fb) > tol:
            raise ValueError(f'{label}: numeric mismatch {a} vs {b}')
        return
    if a != b:
        raise ValueError(f'{label}: value mismatch {a} vs {b}')


def _validate(ds, path, ctx):
    spec = SPECS[ds]
    if not path.exists():
        raise ValueError(f'{ds}: eval missing {path}')
    d = read_json(path)
    if d.get('dataset') != ds:
        raise ValueError(f'{ds}: eval dataset mismatch')
    meta = d.get('meta') or {}
    if meta.get('complete') is not True:
        raise ValueError(f'{ds}: eval meta complete not true')
    proto = d.get('protocol') or {}
    if require_int(proto.get('n'), f'{ds}.protocol.n') != spec['n_pairs'] or \
            require_int(proto.get('fixed_denominator'), f'{ds}.protocol.fixed_denominator') != spec['n_pairs']:
        raise ValueError(f'{ds}: eval fixed denominator mismatch')
    if meta.get('gt_manifest_sha256') != verify_pinned_hash(ds, 'gt_manifest'):
        raise ValueError(f'{ds}: eval GT manifest SHA mismatch')
    if meta.get('binding') != ctx['meta']:
        raise ValueError(f'{ds}: eval binding mismatch current context')
    sel_expected = (OUT / f'{DATASET_FILE_PREFIX[ds]}_selection.json').resolve()
    sel_path = Path(meta.get('selection', ''))
    if not sel_path.is_absolute():
        sel_path = ROOT / sel_path
    if sel_path.resolve() != sel_expected:
        raise ValueError(f'{ds}: eval selection path mismatch')
    if meta.get('selection_sha256') != sha256_file(sel_path):
        raise ValueError(f'{ds}: eval selection SHA mismatch')
    sel_doc = read_json(sel_path)
    srows = _compare_rows_for_replay(sel_doc, ctx, ds)
    if [r.get('pair_id') for r in srows] != [r['pair_id'] for r in ctx['inference_rows']]:
        raise ValueError(f'{ds}: selection row IDs/order mismatch')

    expected_default, expected_da3, ref_path, ref_sha, da3_path, da3_sha = \
        _load_references(ds, spec, ctx)
    exp_ref_path = Path(ref_path)
    if not exp_ref_path.is_absolute():
        exp_ref_path = ROOT / exp_ref_path
    got_ref_path = Path(meta.get('default_reference_path', ''))
    if not got_ref_path.is_absolute():
        got_ref_path = ROOT / got_ref_path
    if got_ref_path.resolve() != exp_ref_path.resolve():
        raise ValueError(f'{ds}: default reference path mismatch')
    if meta.get('default_reference_sha256') != ref_sha:
        raise ValueError(f'{ds}: default reference SHA mismatch')
    exp_da3_path = Path(da3_path)
    if not exp_da3_path.is_absolute():
        exp_da3_path = ROOT / exp_da3_path
    got_da3_path = Path(meta.get('da3_reference_path', ''))
    if not got_da3_path.is_absolute():
        got_da3_path = ROOT / got_da3_path
    if got_da3_path.resolve() != exp_da3_path.resolve():
        raise ValueError(f'{ds}: da3 reference path mismatch')
    if meta.get('da3_reference_sha256') != da3_sha:
        raise ValueError(f'{ds}: da3 reference SHA mismatch')
    _assert_close(d.get('default_reference'), expected_default,
                  f'{ds}.default_reference', 1e-12)
    _assert_close(d.get('da3_reference'), expected_da3,
                  f'{ds}.da3_reference', 1e-12)

    for label, block in (('method', d.get('method')), ('default', d.get('default'))):
        if not isinstance(block, dict):
            raise ValueError(f'{ds}: eval {label} missing')
        _finite_metrics(block, f'{ds}.{label}')
        for k in ('RR', 'RRE_mean', 'RRE_median', 'RTE_mean', 'RTE_median',
                  'bad_pose_rate', 'bad_pose_total', 'n_valid_pairs'):
            if block.get(k) is None:
                raise ValueError(f'{ds}: eval {label} missing {k}')
    _finite_metrics(expected_default, f'{ds}.expected_default')
    if ds == 'rgbdv2':
        for k in ('l246', 'l046'):
            _finite_metrics(expected_da3[k], f'rgbdv2.expected_da3.{k}')
    else:
        _finite_metrics(expected_da3, f'{ds}.expected_da3')

    pairs = d.get('pairs')
    ids = [r['pair_id'] for r in ctx['inference_rows']]
    if not isinstance(pairs, list) or len(pairs) != spec['n_pairs']:
        raise ValueError(f'{ds}: eval pairs length mismatch')
    if [p.get('pair_id') for p in pairs] != ids:
        raise ValueError(f'{ds}: eval pairs IDs/order mismatch')
    scene_map = {}
    new_met = {}; def_met = {}
    for p, ir in zip(pairs, ctx['inference_rows']):
        if not isinstance(p, dict) or p.get('scene') != ir['scene'] or \
                not isinstance(p.get('new'), dict) or not isinstance(p.get('default'), dict):
            raise ValueError(f"{ds}: eval pair row malformed {p.get('pair_id')}")
        pid = p['pair_id']
        scene_map[pid] = p['scene']
        new_met[pid] = p['new']; def_met[pid] = p['default']
    new_sum = _summarize(new_met, ids, scene_map)
    def_sum = _summarize(def_met, ids, scene_map)
    _assert_close(d['method'], new_sum, f'{ds}.method.reconstructed', 1e-9)
    _assert_close(d['default'], def_sum, f'{ds}.default.reconstructed', 1e-9)
    pr = _paired(def_met, new_met, scene_map, ids)
    _assert_close(d.get('paired_vs_default'), pr, f'{ds}.paired.reconstructed', 1e-9)
    repro = {k: abs(float(def_sum[k]) - float(expected_default[k])) for k in SUMMARY_KEYS}
    meta_repro = meta.get('default_reproduction_abs_diff') or {}
    if set(meta_repro.keys()) != set(SUMMARY_KEYS):
        raise ValueError(f'{ds}: default reproduction keys mismatch')
    _assert_close(meta_repro, repro, f'{ds}.default_reproduction_abs_diff', 1e-12)
    if any(float(v) > DEFAULT_REPRO_TOL for v in repro.values()):
        raise ValueError(f'{ds}: default reproduction tolerance failed')
    recomputed = _checks(new_sum, def_sum, expected_da3, ds)
    if recomputed != d.get('checks'):
        raise ValueError(f'{ds}: stored checks do not match recomputed checks')
    if meta.get('no_new_refinement') is not True:
        raise ValueError(f'{ds}: no_new_refinement flag mismatch')
    derr = abs(float(pr.get('delta_RR_macro')) - (float(new_sum['RR']) - float(def_sum['RR'])))
    if derr > 1e-9:
        raise ValueError(f'{ds}: paired RR identity mismatch {derr}')
    return d, recomputed


def main():
    docs = {}
    validated = {}
    for ds in DATASET_KEYS:
        p = OUT / f'{DATASET_FILE_PREFIX[ds]}_eval.json'
        ctx = load_dataset_context(ds)
        d, recomputed = _validate(ds, p, ctx)
        docs[ds] = (p, d)
        validated[ds] = dict(
            recomputed_checks=recomputed,
            stored_checks_verified=True,
            selection_sha256=sha256_file(OUT / f'{DATASET_FILE_PREFIX[ds]}_selection.json'),
            eval_sha256=sha256_file(p),
        )
    all_pass = all(bool(d['checks']['all_required_and_regression_checks_pass'])
                   for _, d in docs.values())
    out = dict(
        architecture='pool_dense x M_dual',
        datasets={ds: dict(
            eval_path=str(p), eval_sha256=validated[ds]['eval_sha256'],
            selection_sha256=validated[ds]['selection_sha256'],
            checks=validated[ds]['recomputed_checks'],
            stored_checks_verified=True,
            method_keys={k: d['method'].get(k) for k in ('RR','RRE_mean','RRE_median',
                                                           'RTE_mean','RTE_median',
                                                           'bad_pose_rate','bad_pose_total',
                                                           'n_valid_pairs')},
            default_keys={k: d['default'].get(k) for k in ('RR','RRE_mean','RRE_median',
                                                           'RTE_mean','RTE_median',
                                                           'bad_pose_rate','bad_pose_total',
                                                           'n_valid_pairs')},
            da3_reference=d['da3_reference'])
            for ds, (p, d) in docs.items()},
        all_three_pass=bool(all_pass),
        note='Exploratory post-hoc cross-dataset evaluation; architecture selected after screening the three test sets; not blind confirmation; pose-only IR/FMR N/A; no dataset-conditioned branch.',
    )
    p = OUT / 'cross_dataset_summary.json'
    write_json(p, to_builtin(out))
    print('DONE cross_dataset_summary all_three_pass=%s out=%s' % (all_pass, p))


if __name__ == '__main__':
    main()
