"""Offline GT evaluation of TF_GLOBAL on FreeReg original ScanNet overlap>=50% pairs."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_biedge.eval_protocol import pose_metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', default='output/freereg_coarsepose/manifests/scannet_original_overlap50.json')
    ap.add_argument('--result', default='output/freereg_coarsepose/thresholdfree/scannet_original_TF_GLOBAL.json')
    ap.add_argument('--out', default='output/freereg_coarsepose/thresholdfree/scannet_original_TF_GLOBAL_metrics.json')
    a = ap.parse_args()
    man = json.load(open(ROOT / a.manifest))
    res = json.load(open(ROOT / a.result))
    by = {r['pair_id']: r for r in res['records']}
    rows = []
    for row in man['pairs']:
        pid = row['pair_id']; rec = by.get(pid)
        Ps = np.loadtxt(row['source_pose']); Pt = np.loadtxt(row['target_pose'])
        T_gt = np.linalg.inv(Pt) @ Ps
        if rec is None or rec.get('T') is None:
            rows.append(dict(pair_id=pid, scene=row['scene'], overlap=row['overlap'], abstain=True,
                             rr=False, strict_rr=False, rre=None, rte=None, time_s=None))
            continue
        T = np.asarray(rec['T'], float)
        pm = pose_metrics(T_gt, T, 20.0, 0.5)
        ps = pose_metrics(T_gt, T, 5.0, 0.2)
        rows.append(dict(pair_id=pid, scene=row['scene'], overlap=row['overlap'], abstain=False,
                         rr=bool(pm['rr']), strict_rr=bool(ps['rr']),
                         rre=float(pm['rre']), rte=float(pm['rte']),
                         time_s=float(rec.get('time_s', 0.0)), score=float(rec.get('score', 0.0))))
    rres = [r['rre'] for r in rows if r['rre'] is not None]
    rtes = [r['rte'] for r in rows if r['rte'] is not None]
    succ = [r for r in rows if r['rr']]
    times = [r['time_s'] for r in rows if r['time_s'] is not None]
    met = dict(n=len(rows), n_pose=sum(not r['abstain'] for r in rows),
               RR=float(np.mean([r['rr'] for r in rows])),
               strict_RR=float(np.mean([r['strict_rr'] for r in rows])),
               RRE_mean=float(np.mean(rres)) if rres else None,
               RTE_mean=float(np.mean(rtes)) if rtes else None,
               success_mean_RRE=float(np.mean([r['rre'] for r in succ])) if succ else None,
               success_mean_RTE=float(np.mean([r['rte'] for r in succ])) if succ else None,
               time_mean_s=float(np.mean(times)) if times else None,
               throughput_pairs_per_s=float(60.0 / np.mean(times)) if times else None,
               note='TF_GLOBAL continuous global registration; evaluation search budget seeds=(0,1), stage2_top=4')
    json.dump(dict(metrics=met, pairs=rows), open(ROOT / a.out, 'w'), indent=1)
    print(json.dumps(met, indent=1))

if __name__ == '__main__':
    main()
