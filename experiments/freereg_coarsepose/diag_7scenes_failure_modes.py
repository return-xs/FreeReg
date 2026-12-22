"""Offline diagnostics only: compare TF_GLOBAL objective at GT vs predicted pose and structure overlap on 7Scenes.

No method inference/GT input into methods; GT used only post-hoc diagnostics on saved predictions.
"""
from __future__ import annotations
import os
os.environ.setdefault('OMP_NUM_THREADS','1'); os.environ.setdefault('OPENBLAS_NUM_THREADS','1'); os.environ.setdefault('MKL_NUM_THREADS','1')
import argparse,json,time,multiprocessing as mp
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path('/home/data/return/paper_exam/FreeReg')
K7 = np.array([[585.,0,320.],[0,585.,240.],[0,0,1.]])

def load_pair_assets(row, pred, base):
    pid=row['pair_id']
    zs=np.load(Path(base)/'structural_cache/src'/row['image_file'].replace('.png','.npz'))
    zt=np.load(Path(base)/'structural_cache/tgt_conf_adap_v2'/row['cloud_file'].replace('.npy','.npz'))
    P,NP,wP,trP=zs['P'].astype(float),zs['NP'].astype(float),zs['wP'].astype(float),zs['tr'].astype(float)
    Q,NQ,wQ,trQ=zt['P'].astype(float),zt['NP'].astype(float),zt['wP'].astype(float),zt['tr'].astype(float)
    T_gt=np.linalg.inv(np.asarray(row['source_pose'],float))@np.asarray(row['target_pose'],float) # cloud->image
    T_s2t_gt=np.linalg.inv(T_gt)
    T_ours=np.asarray(pred['T'],float) if pred.get('T') is not None else None # image->cloud = source->target
    return P,NP,wP,trP,Q,NQ,wQ,trQ,T_s2t_gt,T_ours

def nearest_stats(P,NP,wP,Q,NQ,wQ,T_s2t):
    R=T_s2t[:3,:3]; t=T_s2t[:3,3]
    treeB=cKDTree(Q); pt=P@R.T+t; d,j=treeB.query(pt)
    nd=np.sum((NP@R.T)*NQ[j],1); andot=np.abs(nd)
    ww=(wP**2)*(wQ[j]**2); sw=max(ww.sum(),1e-12); ww=ww/sw
    # reverse
    treeA=cKDTree(P); qs=(Q-t)@R; d2,ip=treeA.query(qs)
    nd2=np.sum((NQ@R)*NP[ip],1); andot2=np.abs(nd2)
    wr=(wQ**2)*(wP[ip]**2); wr=wr/max(wr.sum(),1e-12)
    return dict(med_d=float(np.median(d)),mean_d=float(d.mean()),frac05=float(np.mean(d<.05)),frac10=float(np.mean(d<.10)),frac30=float(np.mean(d<.30)),
                wmean_d=float(np.sum(ww*d)),wfrac05=float(ww[d<.05].sum()),wfrac10=float(ww[d<.10].sum()),wfrac30=float(ww[d<.30].sum()),abs_ndot=float(np.sum(ww*andot)),
                rev_med_d=float(np.median(d2)),rev_mean_d=float(d2.mean()),rev_frac05=float(np.mean(d2<.05)),rev_frac10=float(np.mean(d2<.10)),rev_frac30=float(np.mean(d2<.30)),
                rev_wfrac10=float(wr[d2<.10].sum()),rev_wfrac30=float(wr[d2<.30].sum()),rev_abs_ndot=float(np.sum(wr*andot2)))

def objective_scores(P,NP,wP,Q,NQ,wQ,Ts):
    from experiments.freereg_coarsepose import continuous_global as CG
    obj_sel=CG.ContinuousObjective(P,NP,wP,Q,NQ,wQ,n_eval=400,w_exp=2.,w_floor=0.)
    obj_search=CG.ContinuousObjective(P,NP,wP,Q,NQ,wQ,n_eval=350,w_exp=1.,w_floor=.3)
    out={}
    for name,T in Ts.items():
        if T is None: out[name]=None; continue
        x=CG.ContinuousObjective.to_x(T)
        s=float(obj_sel.score(x)); r=float(obj_search.score(x))
        out[name]=dict(sel=s,search=r,comp=s+0.05*r)
    return out

def one(args):
    row,pred,base,rawrow=args
    pid=row['pair_id']; t0=time.time()
    try:
        P,NP,wP,trP,Q,NQ,wQ,trQ,Tg,To=load_pair_assets(row,pred,base)
        ov={'gt':nearest_stats(P,NP,wP,Q,NQ,wQ,Tg)}
        if To is not None: ov['ours']=nearest_stats(P,NP,wP,Q,NQ,wQ,To)
        ov['identity']=nearest_stats(P,NP,wP,Q,NQ,wQ,np.eye(4))
        sc=objective_scores(P,NP,wP,Q,NQ,wQ,dict(gt=Tg,ours=To,identity=np.eye(4)))
        # error translation decomposition relative to target dominant plane normals
        M=(NQ[:,:,None]*NQ[:,None,:]).mean(0); ev,evec=np.linalg.eigh(M)
        td=None
        if To is not None:
            d=To[:3,3]-Tg[:3,3]; n1=evec[:,-1]; n2=evec[:,-2]
            td=dict(dnorm=float(np.linalg.norm(d)),along_n1=float(abs(d@n1)),along_n2=float(abs(d@n2)),
                    norm_span_frac=float((abs(d@n1)**2+abs(d@n2)**2)/max(d@d,1e-12)))
        # cache scalar summaries
        def cs(w,tr,n):
            wn=w/max(w.sum(),1e-12); M=(n[:,:,None]*n[:,None,:]).mean(0); evs=np.sort(np.linalg.eigvalsh(M))
            return dict(w_mean=float(w.mean()),w_std=float(w.std()),w_ess=float(1/np.sum(wn*wn)),w_top10=float(np.sort(w)[-max(1,len(w)//10):].sum()/max(w.sum(),1e-12)),
                        tr_med=float(np.median(tr)),tr_q90=float(np.quantile(tr,.9)),lam_top=float(evs[-1]),lam_low=float(evs[0]),dir_ratio=float(evs[-1]/max(evs[0],1e-9)))
        nn=np.asarray(NP,float); nn=nn/np.maximum(np.linalg.norm(nn,axis=1,keepdims=True),1e-9)
        nq=np.asarray(NQ,float); nq=nq/np.maximum(np.linalg.norm(nq,axis=1,keepdims=True),1e-9)
        return dict(pair_id=pid,scene=row['scene'],overlap=float(row.get('overlap',np.nan)),
                    ours_RR=int(rawrow['ours']['RR']),raw_RR=int(rawrow['raw']['RR']),ours_RRE=rawrow['ours'].get('RRE'),ours_RTE=rawrow['ours'].get('RTE'),ours_rmse=rawrow['ours'].get('rmse'),raw_RRE=rawrow['raw'].get('RRE'),raw_RTE=rawrow['raw'].get('RTE'),
                    ov=ov,score=sc,td=td,src=cs(wP,trP,nn),tgt=cs(wQ,trQ,nq),err=None,time_s=time.time()-t0)
    except Exception:
        import traceback; return dict(pair_id=pid,scene=row.get('scene'),err=traceback.format_exc(),time_s=time.time()-t0)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--base',default='output/freereg_coarsepose/7scenes'); ap.add_argument('--jobs',type=int,default=24); ap.add_argument('--out',default='output/freereg_coarsepose/7scenes/failure_modes_diag.json'); ap.add_argument('--limit',type=int,default=0); a=ap.parse_args()
    import sys; sys.path.insert(0,str(ROOT))
    man=json.load(open(ROOT/'output/freereg_coarsepose/manifests/7scenes_test_matchable_overlap50.json'))['pairs']
    pred={r['pair_id']:r for r in json.load(open(ROOT/a.base/'TF_GLOBAL_CONF_ADAP_V2.json'))['records']}
    cmp={r['pair_id']:r for r in json.load(open(ROOT/a.base/'compare_7scenes_test_overlap50_agreement_v2_conf_adap_v2.json'))['pairs']}
    tasks=[(row,pred[row['pair_id']],str(ROOT/a.base),cmp[row['pair_id']]) for row in man]
    if a.limit: tasks=tasks[:a.limit]
    out=[]; t0=time.time()
    with mp.get_context('spawn').Pool(a.jobs) as pool:
        for r in pool.imap_unordered(one,tasks):
            out.append(r)
            if len(out)%200==0: print(len(out),'/',len(tasks),'wall',round(time.time()-t0,1),flush=True)
    json.dump(out,open(ROOT/a.out,'w'))
    print('saved',len(out),'wall',round(time.time()-t0,1))
if __name__=='__main__': main()
