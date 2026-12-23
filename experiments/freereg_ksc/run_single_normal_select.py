"""Select frozen candidate bank by single raw continuous criterion fill.normal_dot (no zscore/weights)."""
from __future__ import annotations
import json,os,sys,time,argparse,multiprocessing as mp
from pathlib import Path
import numpy as np
os.environ.setdefault('OMP_NUM_THREADS','1'); os.environ.setdefault('OPENBLAS_NUM_THREADS','1'); os.environ.setdefault('MKL_NUM_THREADS','1')
ROOT=Path('/home/data/return/paper_exam/FreeReg')
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from experiments.freereg_multirep.multirep_common import load_proposal_rows,dataset_manifest_rows
from experiments.freereg_mvf_d4d5.mvf_common import reconstruct_T
from experiments.freereg_coarsepose.eval_agreement_v2 import eval_ours_pair
from experiments.freereg_swapview_3l.summarize_pilot import summarize_rows,invalid_metrics
MAN=[];EV={};MAPS={}
def one(pid):
 try:
  r=next(x for x in MAN if x['pair_id']==pid); er=EV[pid]
  pool=er['pool_unique_indices']; srcs=er['sources']; ranks=er['ranks']; ids=er['candidate_ids']
  vals=[(er['fill']['normal_dot'][i],i) for i in pool]
  best_i=max(vals)[1]; bi=pool.index(best_i)
  T=reconstruct_T(MAPS,pid,srcs[best_i],ranks[best_i])
  Rs=np.asarray(r['source_pose'],float); Rt=np.asarray(r['target_pose'],float); Tgt=np.linalg.inv(Rs)@Rt
  pcd=np.load(r['target_cloud']).astype(float)
  try: met=eval_ours_pair(T,Tgt,pcd)
  except Exception: met=invalid_metrics()
  return dict(pair_id=pid,scene=r.get('scene'),error=None,metrics_offline=met,
              selected_source=srcs[best_i], raw_fill_nd=float(er['fill']['normal_dot'][best_i]),
              n_pool=int(len(pool)))
 except Exception as e:
  return dict(pair_id=pid,scene=None,error=str(e),metrics_offline=invalid_metrics(),selected_source=None,raw_fill_nd=None,n_pool=0)
def main():
 global MAN,EV,MAPS
 ap=argparse.ArgumentParser(); ap.add_argument('--out',required=True); ap.add_argument('--jobs',type=int,default=48); ap.add_argument('--limit',type=int,default=0)
 a=ap.parse_args(); MAN=dataset_manifest_rows('7scenes')
 if a.limit>0: MAN=MAN[:a.limit]
 EV={r['pair_id']:r for r in json.load(open('output/freereg_d1d/multirep_evidence_7s_control.json'))['rows']}
 MAPS=load_proposal_rows('7scenes')
 ids=[r['pair_id'] for r in MAN]; t0=time.time()
 with mp.get_context('fork').Pool(min(a.jobs,max(1,len(ids)))) as pool: out=list(pool.imap_unordered(one,ids))
 rows=[dict(pair_id=r['pair_id'],scene=r['scene'],error=r['error'],selected_metrics={'single':r['metrics_offline']}) for r in out]
 summary=summarize_rows(rows,expected_ids=ids,scene_by_id={r['pair_id']:r['scene'] for r in MAN},baseline='single')
 m=summary['methods'].get('single',{})
 json.dump(dict(meta=dict(n=len(out),wall_s=time.time()-t0,note='single raw fill.normal_dot argmax over frozen multi-source bank; no zscore/weights; GT offline only'),summary=m,rows=out),open(ROOT/a.out,'w'),indent=1)
 print('saved',a.out,'wall',round(time.time()-t0,1),'RR',m.get('RR'),'RRE',m.get('RRE_mean'),'RTE',m.get('RTE_mean'),'bad',m.get('bad_pose'),'n_err',summary.get('n_errors'))
if __name__=='__main__': main()
