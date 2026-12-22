"""P5 H4a correspondence-only local refinement children on fixed 90 pairs.
Parents: A0, B0, C0, F0 (if present). Fit evidence: B+C fit union equal branch mass
(no verification used). For each parent optimize fixed fit robust reprojection loss
with fixed 150 Adam steps (lr .01, sigma16, 768 fixed subset); parents preserved.
GT only for offline evaluation.
"""
from __future__ import annotations
import json, sys, time, multiprocessing as mp
from pathlib import Path
import numpy as np, torch
ROOT = Path('/home/data/return/paper_exam/FreeReg'); sys.path.insert(0, str(ROOT))
from experiments.freereg_dualpose.p5_common import (get_pairs90, get_K, paths, refine_corr_pose,
    pose_energy, eval_pose_est, valid_T, OUT)

def combine_fit(z, pcd, fold=0):
    parts = []
    for br in ('B','C'):
        m = z[f'fold_{br}'] == fold
        if m.any():
            parts.append((z[f'u0_{br}'][m].astype(np.float64), pcd[z[f'tid_{br}'][m]].astype(np.float64)))
    if not parts: return np.zeros((0,2)), np.zeros((0,3)), np.zeros(0)
    if len(parts)==1:
        u,X=parts[0]; return u,X,np.ones(len(u))/len(u)
    us=[];Xs=[];ws=[]
    for u,X in parts:
        us.append(u);Xs.append(X);ws.append(np.full(len(u),0.5/len(u)))
    return np.concatenate(us),np.concatenate(Xs),np.concatenate(ws)

def one(args):
    pair, rec, childdir = args
    torch.set_num_threads(1)
    ds=pair['dataset']; pid=pair['pair_id']; pp=paths(ds,pair); K=get_K(ds,pair)
    pcd=np.load(pp['target_cloud']).astype(np.float64)
    z=np.load(OUT/'p5_corr'/f'{ds}__{pid}.npz'); arrays={k:z[k] for k in z.files}
    uF,XF,wF=combine_fit(arrays,pcd,0)
    uV,XV,wV=combine_fit(arrays,pcd,1)
    parents={}
    for c in rec['candidates']:
        key=f"{c['branch']}{c['rank']}"
        if c['branch']=='A' and c['rank']==0: parents[key]=c
        elif c['rank']==0 and c['branch'] in ('B','C','F'): parents[key]=c
    children=[]
    for key,c in parents.items():
        if c.get('T_est') is None: continue
        T0=np.asarray(c['T_est'],np.float64)
        Tch=refine_corr_pose(T0,uF,XF,wF,K,steps=150,lr=0.01,sigma=16.0,subset_max=768)
        if Tch is None: continue
        met=eval_pose_est(Tch,pair,pcd)
        ve=pose_energy(Tch,uV,XV,wV,K) if len(uV) else None
        children.append(dict(branch=key+'_corr', parent=key, rank=0, T_est=Tch.tolist(),
                             solver_loss=None, verify_energy=ve, metrics=met,
                             d_trans=float(np.linalg.norm(Tch[:3,3]-T0[:3,3])),
                             d_rot=float(np.degrees(np.arccos(np.clip(0.5*(np.trace(Tch[:3,:3].T@T0[:3,:3])-1),-1,1))))))
    return dict(dataset=ds,pair_id=pid,scene=pair['scene'],block=pair['block'],error=None,
                children=children)

def main():
    ap=__import__('argparse').ArgumentParser()
    ap.add_argument('--limit',type=int,default=0); ap.add_argument('--jobs',type=int,default=12)
    ap.add_argument('--out',default=str(OUT/'p5_children.json'))
    a=ap.parse_args()
    pairs=get_pairs90(); D=json.load(open(OUT/'p5_candidates.json')); recs={r['pair_id']:r for r in D['rows']}
    if a.limit: pairs=pairs[:a.limit]
    jobs=[(p,recs[p['pair_id']],None) for p in pairs]
    out=[]; t0=time.time()
    with mp.get_context('spawn').Pool(a.jobs) as pool:
        for r in pool.imap_unordered(one,jobs,chunksize=1):
            out.append(r); print(len(out),'/',len(jobs),r['dataset'],r['pair_id'][:10],'children',len(r['children']),flush=True)
    out=sorted(out,key=lambda r:(r['dataset'],r['pair_id']))
    json.dump(dict(n=len(out),wall_s=time.time()-t0,rows=out),open(a.out,'w'),indent=1)
    print('saved',a.out,'wall',round(time.time()-t0,1))
if __name__=='__main__': main()
