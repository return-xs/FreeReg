import sys,json,time,multiprocessing as mp
import numpy as np
from scipy.spatial.transform import Rotation as Rot
sys.path.insert(0,'/home/data/return/paper_exam/FreeReg')
from experiments.freereg_multirep.multirep_common import load_proposal_rows,dataset_manifest_rows
from experiments.freereg_coarsepose.continuous_global import ContinuousObjective, solve_continuous
from experiments.freereg_coarsepose.eval_agreement_v2 import eval_ours_pair
from experiments.freereg_swapview.structure_representations import build_representation_inputs
from experiments.freereg_mvf_d4d5.mvf_common import reconstruct_T
from experiments.freereg_swapview.swapview_common import get_K
from experiments.freereg_multirep.multirep_common import load_inference_manifest
G={}
def one(args):
 pid,row,ids = args
 try:
  ev=G['EV'][pid]; maps=G['MAPS']; ds=G['ds']
  base=G['paths'](ds,row)['base']
  sp=base/'structural_cache/src'/row['image_file'].replace('.png','.npz')
  tp=base/'structural_cache/tgt_conf_adap_v2'/row['cloud_file'].replace('.npy','.npz')
  z=np.load(sp); P,NP,wP=z['P'].astype(float),z['NP'].astype(float),z['wP'].astype(float)
  z=np.load(tp); Q,NQ,wQ=z['P'].astype(float),z['NP'].astype(float),z['wP'].astype(float)
  obj=ContinuousObjective(P,NP,wP,Q,NQ,wQ,n_eval=400,w_exp=2.0,w_floor=0.0,tree_workers=1)
  pool=ev['pool_unique_indices']; srcs=ev['sources']; ranks=ev['ranks']
  Ts=[]; keep=[]
  for i in pool:
   try: Ts.append(reconstruct_T(maps,pid,srcs[i],ranks[i]))
   except: pass
  X=[]
  for T in Ts:
   R=Rot.from_matrix(T[:3,:3]); X.append(np.r_[R.as_rotvec(),T[:3,3]])
  X=np.asarray(X)
  sc=obj.score_batch(X)
  bi=int(np.argmax(sc)); T=Ts[bi]
  Rs=np.asarray(row['source_pose'],float); Rt=np.asarray(row['target_pose'],float); Tgt=np.linalg.inv(Rs)@Rt
  pcd=np.load(row['target_cloud']).astype(float)
  m=eval_ours_pair(T,Tgt,pcd)
  return (pid,m['RR'],m['RRE'],m['RTE'],1 if m['bad_pose'] else 0)
 except Exception as e:
  import traceback; traceback.print_exc(); return (pid,0,0,0,1)
if __name__=='__main__':
 ds=sys.argv[1] if len(sys.argv)>1 else '7scenes'; lim=int(sys.argv[2]) if len(sys.argv)>2 else 50
 sys.path.insert(0,'/home/data/return/paper_exam/FreeReg')
 from experiments.freereg_swapview.swapview_common import paths
 G['ds']=ds; G['MAPS']=load_proposal_rows(ds); G['paths']=paths
 G['EV']={r['pair_id']:r for r in json.load(open('output/freereg_d1d/multirep_evidence_7s_control.json' if ds=='7scenes' else 'output/freereg_d1d/multirep_evidence_scannet.json'))['rows']}
 MAN=dataset_manifest_rows(ds)[:lim]
 tasks=[(r['pair_id'],r,r['pair_id']) for r in MAN]
 with mp.get_context('fork').Pool(48) as p: out=p.map(one,tasks)
 print(ds,'n',len(out),'RR',np.mean([x[1] for x in out]),'RRE',np.mean([x[2] for x in out]),'RTE',np.mean([x[3] for x in out]),'bad',sum(x[4] for x in out))
