"""Save complete baseline D4 candidate pool (includes Stage2 translation DE) for scoring diagnostics."""
from __future__ import annotations
import os
os.environ.setdefault('OMP_NUM_THREADS','1'); os.environ.setdefault('OPENBLAS_NUM_THREADS','1'); os.environ.setdefault('MKL_NUM_THREADS','1')
import argparse,json,time,multiprocessing as mp,sys
from pathlib import Path
import numpy as np
ROOT=Path('/home/data/return/paper_exam/FreeReg'); sys.path.insert(0,str(ROOT))
from experiments.freereg_coarsepose import continuous_global as CG
from experiments.freereg_coarsepose.eval_agreement_v2 import eval_ours_pair

def one(args):
 row,base=args; pid=row['pair_id']
 try:
  zs=np.load(Path(base)/'structural_cache/src'/row['image_file'].replace('.png','.npz'))
  zt=np.load(Path(base)/'structural_cache/tgt_conf_adap_v2'/row['cloud_file'].replace('.npy','.npz'))
  P,NP,wP=zs['P'],zs['NP'],zs['wP']; Q,NQ,wQ=zt['P'],zt['NP'],zt['wP']
  Tb,sb,uniq=CG.solve_continuous(P,NP,wP,Q,NQ,wQ,seeds=(0,1),sigmas=(0.20,0.12),stage2_top=4,n_cand_top=100)
  Tgt=np.linalg.inv(np.asarray(row['source_pose'],float))@np.asarray(row['target_pose'],float)
  pcd=np.load(row['target_cloud']).astype(np.float64)
  cands=[]
  for s,T in uniq:
   r=eval_ours_pair(T,Tgt,pcd)
   cands.append(dict(T=np.asarray(T).tolist(),s_old=float(s),RR=int(r['RR']),RRE=r.get('RRE'),RTE=r.get('RTE'),rmse=r.get('rmse')))
  return dict(pair_id=pid,scene=row['scene'],cands=cands,error=None)
 except Exception:
  import traceback; return dict(pair_id=pid,scene=row.get('scene'),cands=[],error=traceback.format_exc())

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--manifest',required=True); ap.add_argument('--ids',required=True); ap.add_argument('--base',required=True); ap.add_argument('--out',required=True); ap.add_argument('--jobs',type=int,default=16); a=ap.parse_args()
 man={p['pair_id']:p for p in json.load(open(ROOT/a.manifest))['pairs']}; ids=[x.strip() for x in open(ROOT/a.ids) if x.strip()]
 recs={}; t0=time.time()
 with mp.get_context('spawn').Pool(a.jobs) as pool:
  for r in pool.imap_unordered(one,[(man[i],a.base) for i in ids]):
   recs[r['pair_id']]=r
   if len(recs)%20==0 or r.get('error'): print(len(recs),'/',len(ids),r['pair_id'],'err',r.get('error') is not None,flush=True)
 json.dump(dict(n=len(ids),records=[recs[i] for i in ids],wall_s=time.time()-t0),open(ROOT/a.out,'w'))
 print('saved',len(ids),'wall',round(time.time()-t0,1))
if __name__=='__main__': main()
