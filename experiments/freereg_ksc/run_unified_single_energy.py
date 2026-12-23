"""Unified D4 bank + single continuous geometric energy selection.
Energy = fill.normal_dot + raw.normal_dot + nn + raw.edge_cd (equal unit coefficients, no weights/zscore/threshold).
"""
from __future__ import annotations
import json,sys,os,time,collections
from pathlib import Path
import numpy as np
sys.path.insert(0,'/home/data/return/paper_exam/FreeReg')
from experiments.freereg_coarsepose.eval_agreement_v2 import eval_ours_pair
ROOT=Path('/home/data/return/paper_exam/FreeReg')
def energy(ch):
 return np.asarray(ch['fill']['normal_dot'],float)+np.asarray(ch['raw']['normal_dot'],float)+np.asarray(ch['nn'],float)+np.asarray(ch['raw']['edge_cd'],float)
def scan_7s_sn(ds):
 evf='output/freereg_d1d/multirep_evidence_7s_control.json' if ds=='7scenes' else 'output/freereg_d1d/multirep_evidence_scannet.json'
 mtf='output/freereg_d1d/allrep_candidate_metrics_7s.json' if ds=='7scenes' else 'output/freereg_d1d/allrep_candidate_metrics_scannet.json'
 ev={r['pair_id']:r for r in json.load(open(ROOT/evf))['rows']}
 mt={r['pair_id']:r for r in json.load(open(ROOT/mtf))['rows']}
 per=collections.defaultdict(lambda:[0,0,[],[],[]]); n=0
 for pid,er in ev.items():
  s=energy({'nn':er['nn'],'fill':er['fill'],'raw':er['raw']})
  pool=er['pool_unique_indices']; m=mt[pid]; bi=pool[int(np.argmax(s[pool]))]
  rr=float(m['RR'][bi]); rre=float(m['RRE'][bi]); rte=float(m['RTE'][bi]); d=per[m['scene']]
  d[0]+=rr; d[1]+=1; d[2].append(rre); d[3].append(rte); d[4].append(1.0 if (rre>=5 or rte>=.1 or rr<1) else 0.0); n+=1
 out=dict(n=n,n_scenes=len(per),RR=float(np.mean([v[0]/v[1] for v in per.values()])),
          RRE_mean=float(np.mean([np.mean(v[2]) for v in per.values()])),
          RTE_mean=float(np.mean([np.mean(v[3]) for v in per.values()])),
          bad_pose_total=int(sum(sum(v[4]) for v in per.values())),
          per_scene=[dict(scene=k,n=v[1],RR=float(v[0]/v[1]),RRE_mean=float(np.mean(v[2])),RTE_mean=float(np.mean(v[3]))) for k,v in sorted(per.items())])
 json.dump(out,open(ROOT/f'output/freereg_ksc/single_energy_{ds}.json','w'),indent=1)
 print(ds,out['RR'],out['RRE_mean'],out['RTE_mean'],out['bad_pose_total'])
if __name__=='__main__':
 scan_7s_sn('7scenes'); scan_7s_sn('scannet')
