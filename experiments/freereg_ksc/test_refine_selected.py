import sys,json
import numpy as np
from scipy.spatial.transform import Rotation as Rot
sys.path.insert(0,'/home/data/return/paper_exam/FreeReg')
from experiments.freereg_multirep.multirep_common import load_proposal_rows,dataset_manifest_rows
from experiments.freereg_coarsepose.continuous_global import ContinuousObjective
from experiments.freereg_coarsepose.eval_agreement_v2 import eval_ours_pair
from experiments.freereg_mvf_d4d5.mvf_common import reconstruct_T
from experiments.freereg_swapview.swapview_common import paths
import multiprocessing as mp
G={}
def one(args):
 pid,row = args
 try:
  ev=G['EV'][pid]; maps=G['MAPS']; ds=G['ds']
  base=paths(ds,row)['base']
  sp=base/'structural_cache/src'/row['image_file'].replace('.png','.npz'); tp=base/'structural_cache/tgt_conf_adap_v2'/row['cloud_file'].replace('.npy','.npz')
  z=np.load(sp); P,NP,wP=z['P'].astype(float),z['NP'].astype(float),z['wP'].astype(float)
  z=np.load(tp); Q,NQ,wQ=z['P'].astype(float),z['NP'].astype(float),z['wP'].astype(float)
  obj=ContinuousObjective(P,NP,wP,Q,NQ,wQ,n_eval=400,w_exp=2.0,w_floor=0.0,tree_workers=1)
  pool=ev['pool_unique_indices']; srcs=ev['sources']; ranks=ev['ranks']
  e=np.asarray(ev['fill']['normal_dot'],float)+np.asarray(ev['fill']['edge_cd'],float)+np.asarray(ev['nn'],float)+np.asarray(ev['d5'],float)+np.asarray(ev['rot'],float)
  i=max(pool,key=lambda k:e[k]); T=reconstruct_T(maps,pid,srcs[i],ranks[i])
  R=Rot.from_matrix(T[:3,:3]); x=np.r_[R.as_rotvec(),T[:3,3]]
  Try=obj.refine_icp(x,iters=25)
  Rs=np.asarray(row['source_pose'],float); Rt=np.asarray(row['target_pose'],float); Tgt=np.linalg.inv(Rs)@Rt
  pcd=np.load(row['target_cloud']).astype(float)
  m0=eval_ours_pair(T,Tgt,pcd); m1=eval_ours_pair(Try,Tgt,pcd)
  return (m0['RR'],m0['RRE'],m0['RTE'],1 if m0['bad_pose'] else 0,m1['RR'],m1['RRE'],m1['RTE'],1 if m1['bad_pose'] else 0)
 except Exception as e:
  import traceback; traceback.print_exc(); return (0,0,0,1,0,0,0,1)
if __name__=='__main__':
 ds=sys.argv[1]; lim=int(sys.argv[2]); G['ds']=ds; G['MAPS']=load_proposal_rows(ds)
 G['EV']={r['pair_id']:r for r in json.load(open('output/freereg_d1d/multirep_evidence_7s_control.json' if ds=='7scenes' else 'output/freereg_d1d/multirep_evidence_scannet.json'))['rows']}
 MAN=dataset_manifest_rows(ds)[:lim]
 with mp.get_context('fork').Pool(48) as p: out=p.map(one,[(r['pair_id'],r) for r in MAN])
 a=np.array(out); print(ds,'before RR',a[:,0].mean(),'RRE',a[:,1].mean(),'RTE',a[:,2].mean(),'bad',a[:,3].sum(),'after RR',a[:,4].mean(),'RRE',a[:,5].mean(),'RTE',a[:,6].mean(),'bad',a[:,7].sum())
