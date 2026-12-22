"""Selected-pair diagnostics for 7Scenes RR gap (offline GT used only for evaluation)."""
from __future__ import annotations
import json,sys,numpy as np,cv2,pickle,torch
from pathlib import Path
from scipy.spatial import cKDTree
ROOT=Path('/home/data/return/paper_exam/FreeReg'); sys.path.insert(0,str(ROOT))
from experiments.freereg_coarsepose import thresholdfree_features as TF
from experiments.freereg_coarsepose import continuous_global as CG
from experiments.freereg_coarsepose import target_rendered_field as TRF
from experiments.freereg_coarsepose.eval_agreement_v2 import pnp_ransac,get_feat_paths
K7=np.array([[585.,0,320.],[0,585.,240.],[0,0,1.]])
SEL_PAIRS=['pair_c91d4984432b707a10e2ba56','pair_55d58e2b3d7148e951dbb0a9','pair_698034788292ca6efe14467b','pair_be727188231b449cb025af91','pair_cf3b829139d15150eaf92128','pair_0b88beee9b95a9b70944da30']

def load_manifest():
 return {p['pair_id']:p for p in json.load(open(ROOT/'output/freereg_coarsepose/manifests/7scenes_test_matchable_overlap50.json'))['pairs']}

def raw_pose(pid,row):
 pps=pickle.load(open(ROOT/'output/freereg_coarsepose/7scenes/freereg_match_pps.pkl','rb'))
 rp,dp,tp=get_feat_paths('7scenes',ROOT/'output/freereg_coarsepose/7scenes',row)
 sr=torch.load(rp,map_location='cpu',weights_only=False); ti=torch.load(tp,map_location='cpu',weights_only=False)
 u_src=np.asarray(sr['rgb_kpts_uv'],int); xyz_t=np.asarray(ti['dpt_kpts_xyz'],float)
 pp=np.asarray(pps[pid]['pps_raw'],int)
 uv=u_src[pp[:,0]]; xt=xyz_t[pp[:,1]]
 H,W=480,640
 cv=((uv[:,0]>=0)&(uv[:,0]<W)&(uv[:,1]>=0)&(uv[:,1]<H)&np.isfinite(xt).all(1)&(np.abs(xt).sum(1)>0))
 return pnp_ransac(xt[cv],uv[cv].astype(float),K7)[0]

def pair_geom_assets(row):
 image_file=row['image_file']; cloud_file=row['cloud_file']
 Ds=np.load(ROOT/f'output/freereg_coarsepose/7scenes/da3/{image_file.replace(".png",".npy")}').astype(np.float32)
 Dt=np.load(ROOT/f'output/freereg_coarsepose/7scenes/target_depth/{cloud_file.replace(".npy","")}.depth.npy').astype(np.float32)
 z_s=np.load(ROOT/f'output/freereg_coarsepose/7scenes/structural_cache/src/{image_file.replace(".png",".npz")}')
 z_t=np.load(ROOT/f'output/freereg_coarsepose/7scenes/structural_cache/tgt_conf_adap_v2/{cloud_file.replace(".npy",".npz")}')
 P,NP,wP,trP=z_s['P'].astype(float),z_s['NP'].astype(float),z_s['wP'].astype(float),z_s['tr'].astype(float)
 Q,NQ,wQ,trQ=z_t['P'].astype(float),z_t['NP'].astype(float),z_t['wP'].astype(float),z_t['tr'].astype(float)
 cloud=np.load(row['target_cloud']).astype(float)
 return dict(Ds=Ds,Dt=Dt,P=P,NP=NP,wP=wP,trP=trP,Q=Q,NQ=NQ,wQ=wQ,trQ=trQ,cloud=cloud)

def project_pts(T_est_cloud_to_image, Q, K=K7):
 R=T_est_cloud_to_image[:3,:3]; t=T_est_cloud_to_image[:3,3]
 X=Q@R.T+t
 z=X[:,2]; ok=z>0.05
 u=K[0,0]*X[:,0]/np.maximum(z,1e-6)+K[0,2]; v=K[1,1]*X[:,1]/np.maximum(z,1e-6)+K[1,2]
 ok &= (u>=0)&(u<640)&(v>=0)&(v<480)
 return u,v,ok

if __name__=='__main__':
 man=load_manifest(); cmp={r['pair_id']:r for r in json.load(open(ROOT/'output/freereg_coarsepose/7scenes/compare_7scenes_test_overlap50_agreement_v2_conf_adap_v2.json'))['pairs']}
 pred={r['pair_id']:r for r in json.load(open(ROOT/'output/freereg_coarsepose/7scenes/TF_GLOBAL_CONF_ADAP_V2.json'))['records']}
 out={}
 for pid in SEL_PAIRS:
  row=man[pid]; g=pair_geom_assets(row); P,NP,wP,Q,NQ,wQ=g['P'],g['NP'],g['wP'],g['Q'],g['NQ'],g['wQ']
  T_gt=np.linalg.inv(np.array(row['source_pose'],float))@np.array(row['target_pose'],float)
  T_ours=np.array(pred[pid]['T'],float); T_s2t_gt=np.linalg.inv(T_gt); T_s2t_ours=T_ours
  T_est_raw=raw_pose(pid,row); T_s2t_raw=np.linalg.inv(T_est_raw)
  obj_sel=CG.ContinuousObjective(P,NP,wP,Q,NQ,wQ,n_eval=400,w_exp=2.,w_floor=0.)
  obj_search=CG.ContinuousObjective(P,NP,wP,Q,NQ,wQ,n_eval=350,w_exp=1.,w_floor=.3)
  def sc(T):
   x=CG.ContinuousObjective.to_x(T); s=float(obj_sel.score(x)); r=float(obj_search.score(x)); return s,r,s+.05*r
  # overlap weighted using same metric as failure_modes_diag
  def ov(T):
   R=T[:3,:3]; t=T[:3,3]; pt=P@R.T+t; tree=cKDTree(Q); d,j=tree.query(pt); ww=(wP**2)*(wQ[j]**2); ww=ww/max(ww.sum(),1e-12)
   treeP=cKDTree(P); qs=(Q-t)@R; d2,ip=treeP.query(qs); wr=(wQ**2)*(wP[ip]**2); wr=wr/max(wr.sum(),1e-12)
   return dict(wfrac10=float(ww[d<.10].sum()),wfrac30=float(ww[d<.30].sum()),frac10=float(np.mean(d<.10)),med_d=float(np.median(d)),rev_wfrac10=float(wr[d2<.10].sum()),rev_wfrac30=float(wr[d2<.30].sum()))
  out[pid]=dict(scene=row['scene'],image_file=row['image_file'],cloud_file=row['cloud_file'],overlap=float(row['overlap']),
    raw_metrics=cmp[pid]['raw'],ours_metrics=cmp[pid]['ours'],
    T_gt_cloud2img=T_gt.tolist(),T_ours_img2cloud=T_ours.tolist(),T_raw_cloud2img=T_est_raw.tolist(),
    score_gt=sc(T_s2t_gt),score_ours=sc(T_s2t_ours),score_raw=sc(T_s2t_raw),
    ov_gt=ov(T_s2t_gt),ov_ours=ov(T_s2t_ours),ov_raw=ov(T_s2t_raw),
    da3_ratio=float(np.median(g['Ds'][np.isfinite(g['Ds'])&(g['Ds']>0)]/np.maximum(g['Ds'][np.isfinite(g['Ds'])&(g['Ds']>0)],1e-6))) if False else None)
 # merge selected json from previous detailed output if exists
 prev_path=ROOT/'output/freereg_coarsepose/7scenes/diag_selected_structure_20261218.json'
 if prev_path.exists():
  prev=json.load(open(prev_path))
  for pid in out:
   if pid in prev: out[pid].update({k:v for k,v in prev[pid].items() if k not in out[pid]})
 # Add typical pair's structure metrics quickly from cache not prev
 json.dump(out,open(ROOT/'output/freereg_coarsepose/7scenes/diag_selected_pairs_poses_20261218.json','w'),indent=1)
 print('saved',len(out))
