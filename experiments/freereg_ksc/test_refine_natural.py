"""Test single natural continuous objective: refine natural anchor+d4 candidates and select by same objective."""
import json,os,sys,time,argparse,multiprocessing as mp
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rot
os.environ.setdefault('OMP_NUM_THREADS','1'); os.environ.setdefault('OPENBLAS_NUM_THREADS','1'); os.environ.setdefault('MKL_NUM_THREADS','1')
ROOT=Path('/home/data/return/paper_exam/FreeReg')
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from experiments.freereg_multirep.multirep_common import load_proposal_rows,dataset_manifest_rows
from experiments.freereg_mvf_d4d5.mvf_common import reconstruct_T
from experiments.freereg_ksc import ksc_common as K
from experiments.freereg_coarsepose.continuous_global import ContinuousObjective
from experiments.freereg_coarsepose.eval_agreement_v2 import eval_ours_pair
from experiments.freereg_swapview_3l.summarize_pilot import summarize_rows,invalid_metrics
MAN=[];EV={};MAPS={}
def to_x(T):
 return np.r_[Rot.from_matrix(T[:3,:3]).as_rotvec(),T[:3,3]]
def one(pid):
 try:
  r=next(x for x in MAN if x['pair_id']==pid); er=EV[pid]
  sc,tc=K.load_pair_cache(r)
  obj=ContinuousObjective(sc['P'],sc['NP'],sc['wP'],tc['P'],tc['NP'],tc['wP'],n_eval=300,w_exp=2.0,w_floor=0.0)
  srcs=er['sources']; ranks=er['ranks']; pool=er['pool_unique_indices']
  sel=[i for i in pool if srcs[i] in ('anchor','d4')]
  bestT=None; best=-1e9
  for i in sel:
   T=reconstruct_T(MAPS,pid,srcs[i],ranks[i]); x=to_x(T)
   # refine with same continuous objective then score with same objective
   Tr=obj.refine_icp(x,iters=8,allow_scale=False)
   scv=float(obj.score(to_x(Tr)))
   if scv>best: best=scv; bestT=Tr
  Rs=np.asarray(r['source_pose'],float); Rt=np.asarray(r['target_pose'],float); Tgt=np.linalg.inv(Rs)@Rt
  pcd=np.load(r['target_cloud']).astype(float)
  try: met=eval_ours_pair(bestT,Tgt,pcd)
  except Exception: met=invalid_metrics()
  return dict(pair_id=pid,scene=r['scene'],error=None,metrics_offline=met)
 except Exception as e:
  return dict(pair_id=pid,scene=None,error=str(e),metrics_offline=invalid_metrics())
def main():
 global MAN,EV,MAPS
 ap=argparse.ArgumentParser(); ap.add_argument('--out',required=True); ap.add_argument('--jobs',type=int,default=32); ap.add_argument('--limit',type=int,default=0)
 a=ap.parse_args(); MAN=dataset_manifest_rows('7scenes')
 if a.limit>0: MAN=MAN[:a.limit]
 EV={r['pair_id']:r for r in json.load(open('output/freereg_d1d/multirep_evidence_7s_control.json'))['rows']}
 MAPS=load_proposal_rows('7scenes')
 ids=[r['pair_id'] for r in MAN]; t0=time.time()
 with mp.get_context('fork').Pool(min(a.jobs,max(1,len(ids)))) as pool:
  out=list(pool.imap_unordered(one,ids))
 by={r['pair_id']:r for r in out}; rows=[dict(pair_id=r['pair_id'],scene=r['scene'],error=r['error'],selected_metrics={'obj':r['metrics_offline']}) for r in out]
 s=summarize_rows(rows,expected_ids=ids,scene_by_id={r['pair_id']:r['scene'] for r in MAN},baseline='obj')
 m=s['methods'].get('obj',{})
 json.dump(dict(meta=dict(n=len(out),wall_s=time.time()-t0),summary=m,rows=out),open(ROOT/a.out,'w'),indent=1)
 print('saved',a.out,'wall',round(time.time()-t0,1),'RR',m.get('RR'),'RRE',m.get('RRE_mean'),'RTE',m.get('RTE_mean'),'bad',m.get('bad_pose'))
if __name__=='__main__': main()
