"""Validate and aggregate the three E2E-DensePool-Mdual eval artifacts.

For each dataset this independently re-evaluates the bound pose JSON + GT,
reconstructs summary/paired/checks from per-pair metrics, and compares the
stored eval document before producing the cross-dataset summary.
"""
from __future__ import annotations
import sys
from pathlib import Path
ROOT = Path('/home/data/return/paper_exam/FreeReg')
EXP = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from experiments.freereg_densepool_e2e.e2e_common import (
    DATASETS, FILE_PREFIX, OUT, read_json, atomic_write_json, sha256_file, to_builtin,
)
from experiments.freereg_densepool_e2e.eval_e2e import (
    EVAL_SPECS, SUMMARY_KEYS, compute_eval_doc, load_references,
)


def _close(a, b, label, tol=1e-9):
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            raise ValueError(f'{label}: key mismatch {set(a) ^ set(b)}')
        for k in a:
            _close(a[k], b[k], f'{label}.{k}', tol)
        return
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            raise ValueError(f'{label}: length mismatch')
        for i, (x, y) in enumerate(zip(a, b)):
            _close(x, y, f'{label}[{i}]', tol)
        return
    if a is None or b is None:
        if a is not b:
            raise ValueError(f'{label}: null mismatch {a} vs {b}')
        return
    if isinstance(a, bool) or isinstance(b, bool):
        if a is not b:
            raise ValueError(f'{label}: bool mismatch')
        return
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        fa, fb = float(a), float(b)
        if not (fa == fa and fb == fb and abs(fa) != float('inf') and abs(fb) != float('inf')):
            raise ValueError(f'{label}: nonfinite numeric {a} vs {b}')
        if abs(fa - fb) > tol:
            raise ValueError(f'{label}: numeric mismatch {a} vs {b}')
        return
    if a != b:
        raise ValueError(f'{label}: mismatch {a} vs {b}')


def validate_eval(dataset, path):
    spec = EVAL_SPECS[dataset]
    d = read_json(path)
    if d.get('dataset') != dataset or d.get('meta', {}).get('complete') is not True:
        raise ValueError(f'{dataset}: eval dataset/complete mismatch')
    proto = d.get('protocol') or {}
    if int(proto.get('n', -1)) != spec['n'] or int(proto.get('fixed_denominator', -1)) != spec['n']:
        raise ValueError(f'{dataset}: eval fixed denominator mismatch')
    meta = d.get('meta') or {}
    pose_path = Path(meta.get('pose_file', ''))
    if not pose_path.is_file() or sha256_file(pose_path) != meta.get('pose_sha256'):
        raise ValueError(f'{dataset}: eval pose file binding mismatch')
    if meta.get('gt_manifest_sha256') != spec['gt_sha']:
        raise ValueError(f'{dataset}: eval GT manifest SHA mismatch')
    expected_default, expected_da3, ref_path, ref_sha, da3_path, da3_sha = load_references(dataset)
    _close(d.get('default_reference'), expected_default, f'{dataset}.default_reference', 1e-12)
    _close(d.get('da3_reference'), expected_da3, f'{dataset}.da3_reference', 1e-12)
    if meta.get('default_reference_sha256') != ref_sha or meta.get('da3_reference_sha256') != da3_sha:
        raise ValueError(f'{dataset}: eval reference SHA mismatch')
    # Independent full re-evaluation from bound pose JSON + GT.
    recomp, _ = compute_eval_doc(dataset, pose_path)
    # Compare all substantive fields; meta wall/env may differ, binding must match.
    for key in ('dataset', 'protocol', 'method', 'default', 'default_reference',
                'da3_reference', 'deltas_vs_default', 'deltas_vs_da3',
                'paired_vs_default', 'checks', 'pairs'):
        _close(d.get(key), recomp.get(key), f'{dataset}.stored_vs_recomputed.{key}', 1e-9)
    for key in ('pose_file', 'pose_sha256', 'pose_code_fingerprint', 'pose_manifest_sha256',
                'gt_manifest_sha256', 'default_reference_sha256', 'da3_reference_sha256',
                'default_poses_sha256', 'default_reproduction_abs_diff',
                'default_reproduction_tolerance', 'paired_identity_abs_error',
                'nonworse_tolerance', 'complete', 'dataset'):
        _close(meta.get(key), recomp['meta'].get(key), f'{dataset}.meta_binding.{key}', 1e-12)
    checks = recomp['checks']
    if checks != d.get('checks'):
        raise ValueError(f'{dataset}: stored checks do not match recomputed')
    return recomp, checks


def main():
    docs = {}
    for ds in DATASETS:
        p = OUT / f'{FILE_PREFIX[ds]}_eval.json'
        d, checks = validate_eval(ds, p)
        docs[ds] = (p, d, checks)
    all_pass = all(bool(c['all_required_and_regression_checks_pass']) for _, _, c in docs.values())
    out = dict(
        architecture='E2E-DensePool-Mdual',
        datasets={ds: dict(
            eval_path=str(p), eval_sha256=sha256_file(p),
            pose_path=d['meta']['pose_file'], pose_sha256=d['meta']['pose_sha256'],
            checks=c, stored_eval_recomputed_and_verified=True,
            method_keys={k: d['method'].get(k) for k in SUMMARY_KEYS},
            default_keys={k: d['default'].get(k) for k in SUMMARY_KEYS},
            da3_reference=d['da3_reference'])
            for ds, (p, d, c) in docs.items()},
        all_three_pass=bool(all_pass),
        note='End-to-end pose inference (no Phase-1/Phase-2 split); exploratory post-hoc, not blind confirmation; pose-only IR/FMR=N/A; default config unchanged.',
    )
    p = OUT / 'cross_dataset_summary.json'
    atomic_write_json(p, to_builtin(out))
    print('DONE E2E cross_dataset_summary all_three_pass=%s out=%s' % (all_pass, p), flush=True)


if __name__ == '__main__':
    main()
