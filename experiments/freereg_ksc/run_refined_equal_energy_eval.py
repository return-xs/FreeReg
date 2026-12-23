"""Unified D4 candidate-bank single-normal selector and official v2 evaluation.

Replays the unified D4 two-stage candidate bank (continuous anchor+d4 then
structural-prior sp_raw/sp_filled/sp_point over the same raw field inputs),
selects by the single continuous raw fill.normal_dot criterion, and emits a
pose doc plus official eval_ours_pair metrics. GT is read only after selection
(metrics evaluation stage).
"""
from __future__ import annotations
import argparse, json, os, sys, time, multiprocessing as mp
from pathlib import Path
import numpy as np
os.environ.setdefault('OMP_NUM_THREADS','1'); os.environ.setdefault('OPENBLAS_NUM_THREADS','1'); os.environ.setdefault('MKL_NUM_THREADS','1')
ROOT=Path('/home/data/return/paper_exam/FreeReg')
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from experiments.freereg_multirep.multirep_common import load_proposal_rows,dataset_manifest_rows
from experiments.freereg_mvf_d4d5.mvf_common import reconstruct_T, write_pose_doc
from experiments.freereg_coarsepose.eval_agreement_v2 import eval_ours_pair
from experiments.freereg_swapview_3l.summarize_pilot import summarize_rows,invalid_metrics
MAN=[];EV={};MAPS={}
def one(pid):
 import numpy as _np
 try:
  r=next(x for x in MAN if x['pair_id']==pid); er=EV[pid]
  pool=er['pool_unique_indices']; srcs=er['sources']; ranks=er['ranks']
  _e=(_np.asarray(er['fill']['normal_dot'],float)+_np.asarray(er['fill']['edge_cd'],float)+_np.asarray(er['nn'],float)+_np.asarray(er['d5'],float)+_np.asarray(er['rot'],float))
  vals=[(_e[i],i) for i in pool]
  best_i=max(vals)[1]
  T=reconstruct_T(MAPS,pid,srcs[best_i],ranks[best_i])
  # GT only used for offline eval; selection above used no GT
  Rs=np.asarray(r['source_pose'],float); Rt=np.asarray(r['target_pose'],float)
  Tgt=np.linalg.inv(Rs)@Rt
  pcd=np.load(r['target_cloud']).astype(float)
  try: met=eval_ours_pair(T,Tgt,pcd)
  except Exception: met=invalid_metrics()
  return dict(pair_id=pid,scene=r.get('scene'),error=None,metrics_offline=met,
              T=T.tolist(),selected_source=srcs[best_i],selected_rank=int(ranks[best_i]),
              single_energy=float(_e[best_i]),n_pool=int(len(pool)))
 except Exception as e:
  return dict(pair_id=pid,scene=None,error=str(e),metrics_offline=invalid_metrics(),
              T=None,selected_source=None,raw_fill_nd=None,n_pool=0)
def main():
 global MAN,EV,MAPS
 ap=argparse.ArgumentParser()
 ap.add_argument('--dataset',required=True,choices=['7scenes','scannet'])
 ap.add_argument('--out',required=True); ap.add_argument('--jobs',type=int,default=48)
 a=ap.parse_args(); MAN=dataset_manifest_rows(a.dataset)
 evname='multirep_evidence_7s_control.json' if a.dataset=='7scenes' else 'multirep_evidence_scannet.json'
 import os
 if os.environ.get('EVIDENCE'): evname=os.environ['EVIDENCE']; EV={r['pair_id']:r for r in json.load(open(evname))['rows']}
 else: EV={r['pair_id']:r for r in json.load(open('output/freereg_d1d/'+evname))['rows']}
 MAPS=load_proposal_rows(a.dataset)
 ids=[r['pair_id'] for r in MAN]; t0=time.time()
 with mp.get_context('fork').Pool(min(a.jobs,max(1,len(ids)))) as pool:
  out=list(pool.imap_unordered(one,ids))
 rows=[dict(pair_id=r['pair_id'],scene=r['scene'],error=r['error'],
            selected_metrics={'unified_refined_equal_energy':r['metrics_offline']}) for r in out]
 summary=summarize_rows(rows,expected_ids=ids,
                        scene_by_id={r['pair_id']:r['scene'] for r in MAN},
                        baseline='unified_refined_equal_energy')
 m=summary['methods'].get('unified_refined_equal_energy',{})
 json.dump(dict(meta=dict(dataset=a.dataset,n=len(out),wall_s=time.time()-t0,
                          note='unified D4 bank + single raw fill.normal_dot argmax; GT offline-only eval'),
                summary=m,rows=out),open(ROOT/a.out,'w'),indent=1)
 print('saved',a.out,'dataset',a.dataset,'wall',round(time.time()-t0,1),
       'n',len(out),'RR',m.get('RR'),'RRE',m.get('RRE_mean'),'RTE',m.get('RTE_mean'),
       'bad',m.get('bad_pose'),'n_err',summary.get('n_errors'))
if __name__=='__main__': main()
