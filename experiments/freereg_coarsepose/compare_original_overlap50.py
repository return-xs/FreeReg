"""Compare original FreeReg raw architecture vs our TF_GLOBAL on original ScanNet overlap>=50% pairs."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
OUTD = ROOT / 'output/freereg_coarsepose/thresholdfree'
man = json.load(open(ROOT / 'output/freereg_coarsepose/manifests/scannet_original_overlap50.json'))
# identity baseline (poses only)
from experiments.freereg_biedge.eval_protocol import pose_metrics
id_rows = []
for row in man['pairs']:
    Ps = np.loadtxt(row['source_pose']); Pt = np.loadtxt(row['target_pose'])
    Tg = np.linalg.inv(Pt) @ Ps
    pm = pose_metrics(Tg, np.eye(4), 20.0, 0.5)
    id_rows.append(pm)
id_succ = [r for r in id_rows if r['rr']]
identity = dict(n=len(id_rows), RR=float(np.mean([r['rr'] for r in id_rows])),
                RRE_mean=float(np.mean([r['rre'] for r in id_rows])),
                RTE_mean=float(np.mean([r['rte'] for r in id_rows])),
                success_mean_RRE=float(np.mean([r['rre'] for r in id_succ])) if id_succ else None,
                success_mean_RTE=float(np.mean([r['rte'] for r in id_succ])) if id_succ else None)
raw = json.load(open(OUTD / 'scannet_original_FREEREG_RAW_metrics.json'))['metrics']
ours_p = OUTD / 'scannet_original_TF_GLOBAL_LITE_metrics.json'
ours = json.load(open(ours_p))['metrics'] if ours_p.exists() else None
res = dict(dataset='scannet_original_overlap50', n_pairs=len(man['pairs']),
           overlap_source='data/scannet/<scene>/query/overlap.txt >= 0.5',
           identity=identity, freereg_raw=raw, our_TF_GLOBAL=ours)
json.dump(res, open(OUTD / 'compare_scannet_original_overlap50.json', 'w'), indent=1)
print(json.dumps(res, indent=1))
