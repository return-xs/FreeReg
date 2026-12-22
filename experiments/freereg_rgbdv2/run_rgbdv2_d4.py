"""Frozen TF-Global V2 D4 candidate pool on RGBDScenesV2 test; no GT.

Reads only the whitelist inference manifest. Contract matches
experiments/freereg_swapview/export_tf_candidates.py: cache arrays cast to
float64, solve_continuous(seeds=(0,1), stage2_top=4, n_cand_top=20).
"""
from __future__ import annotations
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import argparse, json, platform, sys, time, traceback
import multiprocessing as mp
from pathlib import Path
import numpy as np
ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_rgbdv2.rgbdv2_common import (
    load_inference_manifest, BASE, INFERENCE_MANIFEST, sha256_file,
)
from experiments.freereg_coarsepose.continuous_global import solve_continuous
from experiments.freereg_rgbdv2.rgbdv2_provenance import (
    verify_da3_provenance, verify_src_caches_for_rows, verify_tgt_caches_for_rows,
    target_inputs_sha256,
)

_G = {}


def _init(base, seeds, stage2_top, n_cand_top):
    _G['base'] = Path(base); _G['seeds'] = tuple(seeds)
    _G['stage2_top'] = int(stage2_top); _G['n_cand_top'] = int(n_cand_top)


def _one(task):
    pid, ikey, row = task
    t0 = time.time()
    try:
        b = _G['base']
        z = np.load(b / 'structural_cache/src' / row['image_file'].replace('.png', '.npz'))
        P, NP, wP = z['P'].astype(float), z['NP'].astype(float), z['wP'].astype(float)
        z = np.load(b / 'structural_cache/tgt_conf_adap_v2' / row['cloud_file'].replace('.npy', '.npz'))
        Q, NQ, wQ = z['P'].astype(float), z['NP'].astype(float), z['wP'].astype(float)
        bestT, best_sc, uniq = solve_continuous(
            P, NP, wP, Q, NQ, wQ, seeds=_G['seeds'],
            stage2_top=_G['stage2_top'], n_cand_top=_G['n_cand_top'])
        return dict(pair_id=pid, scene=row['scene'], error=None,
                    time_s=float(time.time() - t0),
                    best_T=np.asarray(bestT, float).tolist(), best_score=float(best_sc),
                    candidates=[dict(rank=i, score=float(sc),
                                     T=np.asarray(T, float).tolist())
                                for i, (sc, T) in enumerate(uniq)],
                    n_scored=len(uniq))
    except Exception:
        return dict(pair_id=pid, scene=row.get('scene'), error=traceback.format_exc(),
                    time_s=float(time.time() - t0), best_T=None, best_score=None,
                    candidates=[], n_scored=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', default=str(INFERENCE_MANIFEST))
    ap.add_argument('--base', default=str(BASE))
    ap.add_argument('--out', default=str(ROOT / 'output/freereg_swapview/tf_candidates_rgbdv2.json'))
    ap.add_argument('--jobs', type=int, default=12)
    ap.add_argument('--seeds', default='0,1')
    ap.add_argument('--stage2_top', type=int, default=4)
    ap.add_argument('--n_cand_top', type=int, default=20)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    rows_all = load_inference_manifest(a.manifest)
    all_ids = {r['pair_id'] for r in rows_all}
    manifest_sha = sha256_file(a.manifest)
    prov_map, da3_meta_sha = verify_da3_provenance(rows_all)
    base_res = str(Path(a.base).resolve())
    verify_src_caches_for_rows(rows_all, prov_map, base=a.base)
    verify_tgt_caches_for_rows(rows_all, base=a.base)
    target_sha = target_inputs_sha256(rows_all)
    rows = rows_all[:a.limit] if a.limit else rows_all
    seeds = tuple(int(x) for x in a.seeds.split(',') if x.strip())
    tasks = [(r['pair_id'], i, r) for i, r in enumerate(rows)]
    t0 = time.time(); rows_by_id = {}
    with mp.get_context('spawn').Pool(max(1, min(a.jobs, len(tasks))), initializer=_init,
                                     initargs=(a.base, seeds, a.stage2_top, a.n_cand_top)) as pool:
        for rec in pool.imap_unordered(_one, tasks, chunksize=1):
            rows_by_id[rec['pair_id']] = rec
            if len(rows_by_id) % 10 == 0 or len(rows_by_id) == len(tasks) or rec['error']:
                print(len(rows_by_id), '/', len(tasks), rec['pair_id'],
                      'err', rec['error'] is not None, 'n', len(rec['candidates']),
                      't %.1f' % rec['time_s'], flush=True)
    ordered = [rows_by_id[p] for p in [r['pair_id'] for r in rows] if p in rows_by_id]
    n_err = sum(r['error'] is not None for r in ordered)
    full = set(rows_by_id) == all_ids and len(ordered) == len(all_ids) and n_err == 0
    payload = dict(dataset='rgbdv2', seeds=list(seeds), stage2_top=int(a.stage2_top),
                   n_cand_top=int(a.n_cand_top), inference_manifest_sha256=manifest_sha,
                   da3_meta_sha256=da3_meta_sha, base=base_res, target_inputs_sha256=target_sha,
                   wall_s=float(time.time() - t0),
                   env=dict(jobs=int(min(a.jobs, len(tasks))), cpu_count=os.cpu_count(),
                            platform=platform.platform(),
                            OMP_NUM_THREADS=os.environ.get('OMP_NUM_THREADS')),
                   n=len(ordered), n_manifest=len(all_ids), subset=not full,
                   complete=full, n_errors=n_err,
                   note='frozen D4 export contract (raw npz cast float64; solve_continuous seeds=(0,1), stage2_top=4, n_cand_top=20); GT-free inference manifest',
                   rows=ordered)
    outp = Path(a.out); outp.parent.mkdir(parents=True, exist_ok=True)
    tmp = outp.with_name(outp.name + '.tmp')
    json.dump(payload, open(tmp, 'w'), indent=1); os.replace(tmp, outp)
    print('saved', outp, 'n=%d err=%d complete=%s wall=%.1f' % (
        len(ordered), n_err, full, payload['wall_s']))


if __name__ == '__main__':
    main()
