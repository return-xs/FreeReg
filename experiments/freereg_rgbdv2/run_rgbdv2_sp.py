"""Run frozen Structural-prior v2 representation proposals on RGBDScenesV2 test."""
from __future__ import annotations
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import argparse, json, platform, sys, time
import multiprocessing as mp
from pathlib import Path
ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_rgbdv2.rgbdv2_common import (
    load_inference_manifest, get_K, BASE, INFERENCE_MANIFEST, sha256_file,
)
from experiments.freereg_swapview.structure_representations import (
    environment_fingerprint, REP_SYSTEM_VERSION,
)
from experiments.freereg_swapview import run_structural_prior as RSP
from experiments.freereg_rgbdv2.rgbdv2_provenance import (
    verify_da3_provenance, verify_src_caches_for_rows, verify_tgt_caches_for_rows,
    target_inputs_sha256,
)

_G = {}


def _init(base, source_rep, target_rep):
    _G['base'] = str(base)
    def _paths(ds, row):
        return dict(base=Path(_G['base']),
                    source_da3=Path(_G['base']) / 'da3' / row['image_file'].replace('.png', '.npy'),
                    target_cloud=Path(row['target_cloud']),
                    source_depth_gt=None)
    RSP.paths = _paths
    RSP.get_K = lambda ds, row: get_K(row)


def _one(task):
    pid, row, opt = task
    try:
        return RSP.run_one((pid, row, opt))
    except Exception:
        import traceback
        return dict(pair_id=pid, scene=row.get('scene'), error=traceback.format_exc(),
                    candidates=[], refined_candidates=[])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', default=str(INFERENCE_MANIFEST))
    ap.add_argument('--base', default=str(BASE))
    ap.add_argument('--out', required=True)
    ap.add_argument('--jobs', type=int, default=16)
    ap.add_argument('--source-rep', required=True, choices=('dense_source_grid', 'point_cache_2500'))
    ap.add_argument('--target-rep', required=True, choices=('raw_target_field', 'filled_target_field'))
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    rows_all = load_inference_manifest(a.manifest)
    ids = [r['pair_id'] for r in rows_all]
    all_ids = set(ids)
    manifest_sha = sha256_file(a.manifest)
    prov_map, da3_meta_sha = verify_da3_provenance(rows_all)
    base_res = str(Path(a.base).resolve())
    verify_src_caches_for_rows(rows_all, prov_map, base=a.base)
    verify_tgt_caches_for_rows(rows_all, base=a.base)
    target_sha = target_inputs_sha256(rows_all)
    rows = rows_all[:a.limit] if a.limit else rows_all
    opt = dict(dataset='rgbdv2', trajectory=False, trajectory_dir='', tag='structural',
               rotation_opt=True, translation_prior='corr', control='none',
               input_mode='fixed', source_rep=a.source_rep, target_rep=a.target_rep,
               source_proxy_contract='representation', rng_mode='independent')
    tasks = [(r['pair_id'], r, opt) for r in rows]
    t0 = time.time(); out_rows = {}
    with mp.get_context('spawn').Pool(max(1, min(a.jobs, len(tasks))), initializer=_init,
                                     initargs=(a.base, a.source_rep, a.target_rep)) as pool:
        for rec in pool.imap_unordered(_one, tasks, chunksize=1):
            out_rows[rec['pair_id']] = rec
            if len(out_rows) % 5 == 0 or len(out_rows) == len(tasks) or rec.get('error'):
                print(len(out_rows), '/', len(tasks), rec['pair_id'], 'err', rec.get('error') is not None,
                      'sec %.1f' % rec.get('sec', 0), flush=True)
    ordered = [out_rows[p] for p in ids if p in out_rows]
    n_err = sum(r.get('error') is not None for r in ordered)
    full = set(out_rows) == all_ids and len(ordered) == len(all_ids) and n_err == 0
    wall = float(time.time() - t0)
    payload = dict(meta=dict(
        dataset='rgbdv2', n=len(ordered), n_manifest=len(all_ids), subset=not full,
        complete=full, n_errors=n_err,
        inference_manifest_sha256=manifest_sha,
        da3_meta_sha256=da3_meta_sha, base=base_res, target_inputs_sha256=target_sha,
        algorithm_version=RSP.REP_ALG_VERSION,
        input_mode='representation_split:' + a.source_rep + '+' + a.target_rep + ':proxy=representation:rng=independent',
        representation_system=REP_SYSTEM_VERSION,
        source_representation=a.source_rep, target_representation=a.target_rep,
        source_proxy_contract='representation', rng_mode='independent',
        jobs=int(min(a.jobs, len(rows))), cpu_count=os.cpu_count(),
        platform=platform.platform(),
        environment=environment_fingerprint(), trajectory=False,
        tag='structural', wall_s=wall,
        note='fresh RGBD-v2 Structural-prior v2 proposals on frozen GT-free inputs; no GT read'),
        rows=ordered)
    outp = Path(a.out); outp.parent.mkdir(parents=True, exist_ok=True)
    tmp = outp.with_name(outp.name + '.tmp')
    json.dump(payload, open(tmp, 'w'), indent=1); os.replace(tmp, outp)
    print('DONE', outp, 'n', len(ordered), 'err', sum(r.get('error') is not None for r in ordered),
          'wall %.1fs' % wall)


if __name__ == '__main__':
    main()
