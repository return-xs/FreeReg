"""Phase-1 GT-free dense-pool x M_dual selection on fixed 7S/ScanNet/RGBD-v2.

Loads only inference-side frozen evidence/proposals, validates complete
identities/dedup/provenance, computes pool_dense and frozen M_dual selection,
and writes complete selection artifacts BEFORE any GT manifest is read.
"""
from __future__ import annotations
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import argparse, platform, sys, time
from pathlib import Path
import numpy as np

ROOT = Path('/home/data/return/paper_exam/FreeReg')
EXP = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(EXP))
from densepool_common import (
    OUT, DATASET_KEYS, DATASET_FILE_PREFIX, SELECTOR_VERSION, ALLOWED_SOURCES,
    STREAM_ORDER, CHANNEL_NAMES, CHANNEL_WEIGHTS, FORMULA_STR, DEDUP_ATOL,
    ZSCORE_STD_EPS, RULE_SPEC, ensure_output_path, write_json, to_builtin,
    pose_sha256, require_int, load_dataset_context, dense_selection_from_row,
)


def run_one(dataset, out_dir):
    t0 = time.time()
    ctx = load_dataset_context(dataset)
    rows = []
    n_dense = []
    for cx in ctx['rows']:
        sel = dense_selection_from_row(cx['row'], dataset)
        idx = sel['selected_pool_index']
        Ts = cx['Ts']
        row = cx['row']
        cid = row['candidate_ids'][idx]
        if not isinstance(cid, str) or cid != f"{cx['pair_id']}|{sel['selected_source']}|r{sel['selected_rank']}":
            raise ValueError(f"candidate id/source rank mismatch {cx['pair_id']}")
        if require_int(sel['selected_pool_index'], 'selected_pool_index') != int(idx):
            raise ValueError('selected pool index strict int mismatch')
        if require_int(sel['selected_rank'], 'selected_rank') != int(sel['selected_rank']):
            raise ValueError('selected rank strict int mismatch')
        T = np.asarray(Ts[idx], dtype=np.float64)
        if T.shape != (4, 4) or not np.array_equal(T, np.asarray(cx['Ts'][idx], dtype=np.float64)):
            raise ValueError('selected T lookup failed')
        rows.append(dict(
            pair_id=cx['pair_id'], scene=cx['scene'],
            pool_unique_indices=sel['pool_unique_indices'],
            pool_dense_indices=sel['pool_dense_indices'],
            n_pool_dense=len(sel['pool_dense_indices']),
            scores=sel['scores'],
            selected=dict(
                pool_index=int(idx), candidate_id=cid,
                pose_sha256=pose_sha256(T), source=sel['selected_source'],
                rank=int(sel['selected_rank']), score=float(sel['selected_score']),
                T=T.tolist()),
            default_selected=dict(
                pool_index=int(cx['default_pool_index']),
                candidate_id=cx['default_candidate_id'],
                pose_sha256=cx['default_pose_sha256'],
                source=cx['default_source'], rank=int(cx['default_rank']),
                T=np.asarray(cx['default_T'], dtype=np.float64).tolist()),
        ))
        n_dense.append(len(sel['pool_dense_indices']))
    if len(rows) != ctx['meta']['n_pairs']:
        raise ValueError('row count mismatch')
    wall = float(time.time() - t0)
    meta = dict(
        stage='phase1_densepool_selection', dataset=dataset, n=len(rows),
        n_manifest=ctx['meta']['n_manifest'], complete=True, subset=False,
        n_errors=0,
        binding=ctx['meta'],
        rule=to_builtin(RULE_SPEC),
        pool_counts=dict(min=int(np.min(n_dense)), max=int(np.max(n_dense)),
                         mean=float(np.mean(n_dense)), median=float(np.median(n_dense))),
        wall_s=wall,
        env=dict(platform=platform.platform(), cpu_count=os.cpu_count(),
                 OMP_NUM_THREADS=os.environ.get('OMP_NUM_THREADS')),
        note='Phase-1 GT-free selection from frozen inference-side evidence/proposals; saved before GT; cache re-selection only, no new proposal/refinement; no dataset-conditioned branch')
    doc = dict(meta=meta, rows=rows)
    p = Path(out_dir) / f'{DATASET_FILE_PREFIX[dataset]}_selection.json'
    write_json(p, to_builtin(doc))
    print('DONE selection', dataset, 'n', len(rows), 'pool_dense',
          meta['pool_counts'], 'wall %.1fs' % wall, 'out', p, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', choices=list(DATASET_KEYS) + ['all'], default='all')
    ap.add_argument('--out-dir', default=str(OUT))
    a = ap.parse_args()
    out_dir = ensure_output_path(a.out_dir)
    dss = list(DATASET_KEYS) if a.dataset == 'all' else [a.dataset]
    for ds in dss:
        run_one(ds, out_dir)


if __name__ == '__main__':
    main()
