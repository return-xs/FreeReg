"""Attempt D4 single-algorithm natural pool: one StructuralPrior run's full candidates+refined -> D5 single raw fill.normal_dot."""
import json,os,sys,time,argparse,multiprocessing as mp
from pathlib import Path
import numpy as np
os.environ.setdefault('OMP_NUM_THREADS','1'); os.environ.setdefault('OPENBLAS_NUM_THREADS','1'); os.environ.setdefault('MKL_NUM_THREADS','1')
ROOT=Path('/home/data/return/paper_exam/FreeReg')
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from experiments.freereg_swapview.structure_representations import build_representation_inputs
from experiments.freereg_swapview.swapview_common import paths,get_K
from experiments.freereg_coarsepose.eval_agreement_v2 import eval_ours_pair
from experiments.freereg_swapview_3l.summarize_pilot import summarize_rows,invalid_metrics
MAN=[];SP={}
def one(pid):
 try:
  r=next(x for x in MAN if x['pair_id']==pid); sr=SP[pid]
  cands=list(sr.get('candidates',[]))+list(sr.get('refined_candidates',[]))
  # dedupe by rounded T
  seen=set(); Ts=[]
  for c in cands:
   T=np.asarray(c['T'],float); key=tuple(np.round(T,6).ravel())
   if key not in seen: seen.add(key); Ts.append(T)
  if not Ts: raise ValueError('no candidates')
  pp=paths('7scenes',r); Ds=np.load(pp['source_da3']).astype(np.float32)
  Q=np.load(r['target_cloud']).astype(float); K=get_K('7scenes',r); H,W=Ds.shape
  obj,_=build_representation_inputs(Ds,Q,K,H,W,source_rep='dense_source_grid',target_rep='filled_target_field')
  comp=obj.score_components(Ts); nd=np.asarray(comp['normal_dot'],float)
  bi=int(np.argmax(nd)); T=Ts[bi]
  Rs=np.asarray(r['source_pose'],float); Rt=np.asarray(r['target_pose'],float); Tgt=np.linalg.inv(Rs)@Rt
  pcd=np.load(r['target_cloud']).astype(float)
  try: met=eval_ours_pair(T,Tgt,pcd)
  except Exception: met=invalid_metrics()
  return dict(pair_id=pid,scene=r['scene'],error=None,n_cand=len(Ts),selected_nd=float(nd[bi]),metrics_offline=met)
 except Exception as e:
  return dict(pair_id=pid,scene=None,error=str(e),n_cand=0,selected_nd=None,metrics_offline=invalid_metrics())
def main():
 global MAN,SP
 ap=argparse.ArgumentParser(); ap.add_argument('--out',required=True); ap.add_argument('--source-file',default='output/freereg_swapview/structural_full_7s_rep_dense_grid_raw.json'); ap.add_argument('--jobs',type=int,default=32); ap.add_argument('--limit',type=int,default=0)
 a=ap.parse_args(); MAN=json.load(open('output/freereg_coarsepose/manifests/7scenes_test_matchable_overlap50.json'))['pairs']
 if a.limit>0: MAN=MAN[:a.limit]
 SP={r['pair_id']:r for r in json.load(open(a.source_file))['rows']}
 ids=[r['pair_id'] for r in MAN]; t0=time.time()
 with mp.get_context('fork').Pool(min(a.jobs,max(1,len(ids)))) as pool: out=list(pool.imap_unordered(one,ids))
 rows=[dict(pair_id=r['pair_id'],scene=r['scene'],error=r['error'],selected_metrics={'single':r['metrics_offline']}) for r in out]
 s=summarize_rows(rows,expected_ids=ids,scene_by_id={r['pair_id']:r['scene'] for r in MAN},baseline='single')
 m=s['methods'].get('single',{})
 json.dump(dict(meta=dict(n=len(out),wall_s=time.time()-t0,source=a.source_file,note='single SP solver run full candidates+refined -> single fill.normal_dot argmax; GT offline only'),summary=m,rows=out),open(ROOT/a.out,'w'),indent=1)
 print('saved',a.out,'wall',round(time.time()-t0,1),'RR',m.get('RR'),'RRE',m.get('RRE_mean'),'RTE',m.get('RTE_mean'),'bad',m.get('bad_pose'))
if __name__=='__main__': main()
