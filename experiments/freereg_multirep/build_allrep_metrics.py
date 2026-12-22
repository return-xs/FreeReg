"""Offline-only GT metrics for all multi-representation proposals (7S/ScanNet).

Offline evaluator/analysis helper only: reads GT poses/target clouds ONLY to
compute per-candidate RR/RRE/RTE for diagnostic evaluation. It is NOT imported
by the Phase-1 scoring path. Output: dict(meta=provenance, rows=[...]).
"""
from __future__ import annotations
import argparse, json, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np

ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_multirep.multirep_common import (
    get_dataset_spec, sha256_file, pose_hash, load_proposal_rows,
    candidate_specs, candidate_Ts, dataset_manifest_rows,
)

OUT_DEFAULT = ROOT / 'output/freereg_d1d/allrep_candidate_metrics_7s.json'
_MAN = None; _MAPS = None; _DS = '7scenes'


def _work(pid):
    # GT evaluator imports are local to the offline metric builder only.
    from experiments.freereg_swapview.swapview_common import paths, T_gt_s2t, get_K
    from experiments.freereg_swapview.analyze_global_trajectory import _S4, _cand_metrics
    row = _MAN[pid]
    pp = paths(_DS, row)
    Q = np.load(pp['target_cloud']).astype(np.float64)
    Tgt_c2i = np.linalg.inv(T_gt_s2t(row))
    S = _S4(Q)
    specs = candidate_specs(_MAPS, pid)
    Ts = candidate_Ts(_MAPS, pid)
    m = _cand_metrics(Ts, Tgt_c2i, S)
    return dict(
        pair_id=pid, scene=row['scene'],
        names=[[s, int(r)] for s, r in specs],
        candidate_ids=[f'{pid}|{s}|r{int(r)}' for s, r in specs],
        pose_hashes=[pose_hash(T) for T in Ts],
        RR=[int(x) for x in m['RR']],
        RRE=[float(x) for x in m['RRE']],
        RTE=[float(x) for x in m['RTE']],
    )


def _expected_prov(dataset):
    spec = get_dataset_spec(dataset)
    return dict(
        dataset=dataset,
        manifest=str(spec['manifest']), manifest_hash=sha256_file(spec['manifest']),
        proposal_hashes={src: sha256_file(f) for src, (f, _k) in spec['proposal_files'].items()},
        compare_7s=(str(spec['compare']) if dataset == '7scenes' else None),
        compare=(str(spec['compare'])),
        compare_hash=sha256_file(spec['compare']),
        evaluator_version='agents_v2_offline_eval_agreement_v2',
        evaluator_files_sha256={str(p): sha256_file(p) for p in [
            Path(__file__).resolve(),
            Path(__file__).resolve().parent / 'multirep_common.py',
            ROOT / 'experiments/freereg_swapview/analyze_global_trajectory.py',
            ROOT / 'experiments/freereg_swapview/swapview_common.py',
            ROOT / 'experiments/freereg_coarsepose/eval_agreement_v2.py',
        ]},
        pose_convention=('candidate T_s2t from frozen proposal files; offline evaluator '
                         'uses inv(T_s2t) vs T_gt_c2i; RMSE target pcd_points; '
                         'T_gt = inv(source_pose) @ target_pose'),
    )


def main():
    global _MAN, _MAPS, _DS
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', choices=('7scenes', 'scannet'), default='7scenes')
    ap.add_argument('--out', default=None)
    ap.add_argument('--jobs', type=int, default=16)
    a = ap.parse_args()
    ds = a.dataset
    spec = get_dataset_spec(ds)
    out_default = spec['metrics_cache'] if ds == 'scannet' else OUT_DEFAULT
    out = Path(a.out) if a.out else out_default
    payload = json.load(open(spec['full']))
    ids = [r['pair_id'] for r in payload['rows']]
    man_rows = dataset_manifest_rows(ds)
    man = {r['pair_id']: r for r in man_rows}
    if len(ids) != int(spec['n_pairs']) or len(set(ids)) != int(spec['n_pairs']) or set(ids) != set(man):
        raise ValueError(f'{ds}: fixed manifest/full pair set mismatch')
    maps = load_proposal_rows(ds)
    for src in maps:
        if set(maps[src]) != set(ids):
            raise ValueError(f'{ds}: proposal source {src} pair set mismatch')
    _MAN = man; _MAPS = maps; _DS = ds
    t0 = time.time()
    with Pool(int(a.jobs)) as pool:
        res = pool.map(_work, ids, chunksize=16)
    meta = _expected_prov(ds)
    meta.update(protocol='ALLREP-CAND-METRICS-20261221', n=len(res),
                full=str(spec['full']), full_hash=sha256_file(spec['full']),
                note='offline GT metrics ONLY; never read by selection/Phase-1 scoring',
                elapsed_sec=float(time.time() - t0))
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(meta=meta, rows=res), open(out, 'w'), allow_nan=False)
    print('wrote', out, 'dataset', ds, 'rows', len(res), 'elapsed %.1fs' % (time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
