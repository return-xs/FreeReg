"""Frozen StructBank-MEV anchor (TF-Global V2) on RGBDScenesV2 test; no GT.

Reads only the whitelist inference manifest. Contract matches
experiments/freereg_coarsepose/run_7scenes_thresholdfree.py: cache arrays are
loaded in their stored dtype (float32), then solve_continuous with default
solver args, seeds=(0,1), stage2_top=4.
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


def _init(base, seeds, stage2_top):
    _G['base'] = Path(base); _G['seeds'] = tuple(seeds); _G['stage2_top'] = int(stage2_top)


def _one(task):
    pid, ikey, row = task
    t0 = time.time()
    try:
        b = _G['base']
        zs = np.load(b / 'structural_cache/src' / row['image_file'].replace('.png', '.npz'))
        P, NP, wP = zs['P'], zs['NP'], zs['wP']  # historical anchor input dtype
        zt = np.load(b / 'structural_cache/tgt_conf_adap_v2' / row['cloud_file'].replace('.npy', '.npz'))
        Q, NQ, wQ = zt['P'], zt['NP'], zt['wP']
        T, sc, _ = solve_continuous(P, NP, wP, Q, NQ, wQ,
                                    seeds=_G['seeds'], stage2_top=_G['stage2_top'])
        return dict(pair_id=pid, scene=row['scene'], idx=ikey,
                    T=np.asarray(T).tolist(), score=float(sc),
                    time_s=float(time.time() - t0), error=None)
    except Exception:
        return dict(pair_id=pid, scene=row.get('scene'), idx=ikey, T=None,
                    score=None, error=traceback.format_exc(),
                    time_s=float(time.time() - t0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', default=str(INFERENCE_MANIFEST))
    ap.add_argument('--base', default=str(BASE))
    ap.add_argument('--out', default=str(ROOT / 'output/freereg_coarsepose/rgbdv2/TF_GLOBAL_CONF_ADAP_V2.json'))
    ap.add_argument('--jobs', type=int, default=12)
    ap.add_argument('--seeds', default='0,1')
    ap.add_argument('--stage2_top', type=int, default=4)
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
    t0 = time.time(); recs = {}
    with mp.get_context('spawn').Pool(max(1, min(a.jobs, len(tasks))), initializer=_init,
                                     initargs=(a.base, seeds, a.stage2_top)) as pool:
        for rec in pool.imap_unordered(_one, tasks, chunksize=1):
            recs[rec['pair_id']] = rec
            if len(recs) % 10 == 0 or len(recs) == len(tasks) or rec['error']:
                print(len(recs), '/', len(tasks), rec['pair_id'], 'err', rec['error'] is not None,
                      't %.1f' % rec['time_s'], flush=True)
    ordered = [recs[p] for p in [r['pair_id'] for r in rows] if p in recs]
    n_err = sum(r['error'] is not None for r in ordered)
    full = set(recs) == all_ids and len(ordered) == len(all_ids) and n_err == 0
    payload = dict(dataset='rgbdv2_test_matchable_overlap50', config='TF_GLOBAL',
                   solve_config={'seeds': list(seeds), 'stage2_top': int(a.stage2_top)},
                   target_dir='structural_cache/tgt_conf_adap_v2',
                   inference_manifest_sha256=manifest_sha,
                   da3_meta_sha256=da3_meta_sha, base=base_res, target_inputs_sha256=target_sha,
                   n_pairs=len(ordered), n_jobs=len(ordered), n_manifest=len(all_ids),
                   subset=not full, complete=full, n_errors=n_err,
                   wall_s=float(time.time() - t0),
                   env=dict(jobs=int(min(a.jobs, len(tasks))), cpu_count=os.cpu_count(),
                            platform=platform.platform(),
                            OMP_NUM_THREADS=os.environ.get('OMP_NUM_THREADS')),
                   seeds=list(seeds), stage2_top=int(a.stage2_top),
                   provenance='frozen anchor contract (raw npz float32; solve_continuous defaults, seeds=(0,1), stage2_top=4); GT-free inference manifest',
                   records=ordered)
    outp = Path(a.out); outp.parent.mkdir(parents=True, exist_ok=True)
    tmp = outp.with_name(outp.name + '.tmp')
    json.dump(payload, open(tmp, 'w'), indent=1); os.replace(tmp, outp)
    print('saved', outp, 'n=%d err=%d complete=%s wall=%.1f' % (
        len(ordered), n_err, full, payload['wall_s']))


if __name__ == '__main__':
    main()
