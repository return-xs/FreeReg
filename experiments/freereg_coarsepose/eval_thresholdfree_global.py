"""Offline GT-only evaluation for threshold-free global continuous registration."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_coarsepose.eval_coarsepose import load_gt
from experiments.freereg_biedge.eval_protocol import pose_metrics


def eval_split(split, tag='TF_GLOBAL', workers=8.0, manifest=None, out_tag=None):
    mp = Path(manifest) if manifest else (ROOT / f'output/freereg_arch/manifests/scannet_{split}.json')
    man = json.load(open(mp))
    res = json.load(open(ROOT / f'output/freereg_coarsepose/thresholdfree/{split}_{tag}.json'))
    by = {r['pair_id']: r for r in res['records']}
    rows = []; times = []
    for row in man['pairs']:
        pid = row['pair_id']; rec = by.get(pid)
        T_gt, gs, gt_, Ks, Kt = load_gt(row)
        if rec is None or rec.get('T') is None:
            rows.append(dict(pair_id=pid, abstain=True, rr=False, rre=None, rte=None,
                             strict_rr=False, score=None))
            continue
        T = np.asarray(rec['T'], float)
        pm = pose_metrics(T_gt, T, 20.0, 0.5)
        ps = pose_metrics(T_gt, T, 5.0, 0.2)
        rows.append(dict(pair_id=pid, abstain=False, rr=bool(pm['rr']),
                         rre=float(pm['rre']), rte=float(pm['rte']),
                         strict_rr=bool(ps['rr']), score=float(rec.get('score', 0.0)),
                         time_s=float(rec.get('time_s', 0.0))))
        times.append(float(rec.get('time_s', 0.0)))
    rres = [r['rre'] for r in rows if r['rre'] is not None]
    rtes = [r['rte'] for r in rows if r['rte'] is not None]
    met = dict(n=len(rows), n_pose=sum(not r['abstain'] for r in rows),
               RR=float(np.mean([r['rr'] for r in rows])),
               strict_RR=float(np.mean([r['strict_rr'] for r in rows])),
               RRE_mean=float(np.mean(rres)) if rres else None,
               RTE_mean=float(np.mean(rtes)) if rtes else None,
               FPS=float(workers / np.mean(times)) if times else None)
    suffix = out_tag if out_tag else f'{split}_{tag}'
    out = ROOT / f'output/freereg_coarsepose/thresholdfree/{suffix}_metrics.json'
    json.dump(dict(metrics=met, pairs=rows), open(out, 'w'), indent=1)
    print(split, met)


if __name__ == '__main__':
    args = sys.argv[1:]
    tag = 'TF_GLOBAL'
    manifest = None; out_tag = None
    if '--tag' in args:
        i = args.index('--tag'); tag = args[i + 1]; args = args[:i] + args[i + 2:]
    if '--manifest' in args:
        i = args.index('--manifest'); manifest = args[i + 1]; args = args[:i] + args[i + 2:]
    if '--out_tag' in args:
        i = args.index('--out_tag'); out_tag = args[i + 1]; args = args[:i] + args[i + 2:]
    for split in args or ['dev24', 'test24']:
        eval_split(split, tag=tag, manifest=manifest, out_tag=out_tag)
