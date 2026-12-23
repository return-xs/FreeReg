"""Diagnostic: test principled single continuous structural energy variants on natural anchor+d4 candidates.

Offline selection only; no inference use of GT; no parameter tuning thresholds.
"""
from __future__ import annotations
import json,os,sys,time,argparse,multiprocessing as mp
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
os.environ.setdefault('OMP_NUM_THREADS','1'); os.environ.setdefault('OPENBLAS_NUM_THREADS','1'); os.environ.setdefault('MKL_NUM_THREADS','1')
ROOT=Path('/home/data/return/paper_exam/FreeReg')
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from experiments.freereg_multirep.multirep_common import get_dataset_spec,load_proposal_rows,dataset_manifest_rows
from experiments.freereg_mvf_d4d5.mvf_common import reconstruct_T
from experiments.freereg_ksc import ksc_common as K
MAN=[];EV={};MET={};MAPS={}
def norm(v): return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-12)
def score_variants(T,ctx):
    P,N,wP,Q,NQ,wQ,treeQ,treeP=ctx
    R=T[:3,:3]; t=T[:3,3]
    pt=P@R.T+t
    _,j=treeQ.query(pt,k=1); rr=pt-Q[j]
    rn=np.sum(rr*NQ[j],1); rt2=np.maximum(np.sum(rr*rr,1)-rn*rn,0.0)
    al=np.sum((N@R.T)*NQ[j],1)
    kf=np.exp(-0.5*((rn/.15)**2+rt2/.4**2))
    Tinv=np.linalg.inv(T)
    qs=Q@Tinv[:3,:3].T+Tinv[:3,3]
    _,j2=treeP.query(qs,k=1); rr2=qs-P[j2]
    rn2=np.sum(rr2*N[j2],1); rt22=np.maximum(np.sum(rr2*rr2,1)-rn2*rn2,0.0)
    al2=np.sum((NQ@Tinv[:3,:3].T)*N[j2],1)
    kr=np.exp(-0.5*((rn2/.15)**2+rt22/.4**2))
    def agg(k,al,w,absdot=True,align=True):
        fac=(0.2+0.8*np.abs(al)**2) if absdot else (0.2+0.8*np.maximum(al,0)**2)
        if not align: fac=np.ones_like(fac)
        num=np.sum(w*k*fac); den=np.sum(w)
        return num/max(den,1e-12)
    ow=np.ones(len(P)); oq=np.ones(len(Q))
    out={}
    out['welsch_w']=0.5*(agg(kf,al,wP*wQ[j])+agg(kr,al2,wQ*wP[j2]))
    out['welsch_unw']=0.5*(agg(kf,al,ow*oq[j])+agg(kr,al2,oq*ow[j2]))
    out['welsch_dir']=0.5*(agg(kf,al,wP*wQ[j],False)+agg(kr,al2,wQ*wP[j2],False))
    out['welsch_noalign']=0.5*(agg(kf,al,wP*wQ[j],align=False)+agg(kr,al2,wQ*wP[j2],align=False))
    out['fwd_w']=agg(kf,al,wP*wQ[j])
    out['rev_w']=agg(kr,al2,wQ*wP[j2])
    return out
def one(pid):
    t0=time.time()
    try:
        r=next(x for x in MAN if x['pair_id']==pid); er=EV[pid]
        sc,tc=K.load_pair_cache(r)
        # all 2500 structural points; fixed evidence set
        P=np.asarray(sc['P'],float); N=norm(np.asarray(sc['NP'],float)); wP=np.asarray(sc['wP'],float)
        Q=np.asarray(tc['P'],float); NQ=norm(np.asarray(tc['NP'],float)); wQ=np.asarray(tc['wP'],float)
        ctx=(P,N,wP,Q,NQ,wQ,cKDTree(Q),cKDTree(P))
        pool=er['pool_unique_indices']; srcs=er['sources']; ranks=er['ranks']; ids=er['candidate_ids']
        sel=[i for i in pool if srcs[i] in ('anchor','d4')]
        Ts=[reconstruct_T(MAPS,pid,srcs[i],ranks[i]) for i in sel]
        scores={k:[] for k in ['welsch_w','welsch_unw','welsch_dir','welsch_noalign','fwd_w','rev_w']}
        for T in Ts:
            for k,v in score_variants(T,ctx).items(): scores[k].append(v)
        pick={k: sel[int(np.argmax(v))] for k,v in scores.items()}
        return dict(pair_id=pid,scene=r['scene'],error=None,pick=pick,wall_s=time.time()-t0)
    except Exception as e:
        return dict(pair_id=pid,scene=None,error=str(e),pick={},wall_s=time.time()-t0)
def main():
    global MAN,EV,MET,MAPS
    ap=argparse.ArgumentParser(); ap.add_argument('--out',required=True); ap.add_argument('--jobs',type=int,default=48); ap.add_argument('--limit',type=int,default=0)
    a=ap.parse_args(); MAN=dataset_manifest_rows('7scenes')
    if a.limit>0: MAN=MAN[:a.limit]
    EV={r['pair_id']:r for r in json.load(open('output/freereg_d1d/multirep_evidence_7s_control.json'))['rows']}
    MET={r['pair_id']:r for r in json.load(open('output/freereg_d1d/allrep_candidate_metrics_7s.json'))['rows']}
    MAPS=load_proposal_rows('7scenes')
    ids=[r['pair_id'] for r in MAN]
    with mp.get_context('fork').Pool(min(a.jobs,max(1,len(ids)))) as pool:
        out=list(pool.imap_unordered(one,ids))
    by={r['pair_id']:r for r in out}; ok=[r for r in out if not r['error']]
    res={}
    for k in ['welsch_w','welsch_unw','welsch_dir','welsch_noalign','fwd_w','rev_w']:
        rows=[]; scenes={}
        for r in MAN:
            rec=by[r['pair_id']]; scene=r['scene']; scenes.setdefault(scene,[]).append(0)
            if rec['error'] or k not in rec['pick']: continue
            i=rec['pick'][k]; m=MET[r['pair_id']]
            pos=m['candidate_ids'].index(EV[r['pair_id']]['candidate_ids'][i])
            rows.append((scene,int(m['RR'][pos]),m['RRE'][pos],m['RTE'][pos]))
        sc=sorted(set(x[0] for x in rows)); rr=float(np.mean([np.mean([x[1] for x in rows if x[0]==y]) for y in sc])) if rows else 0
        rre=np.mean([x[2] for x in rows if x[2] is not None]) if rows else None
        rte=np.mean([x[3] for x in rows if x[3] is not None]) if rows else None
        res[k]=dict(RR=rr,RRE_mean=float(rre) if rre is not None else None,RTE_mean=float(rte) if rte is not None else None,n=len(rows))
        print(k,res[k])
    outp=ROOT/a.out; json.dump(dict(meta=dict(n=len(MAN),wall_s=None,note='single energy variants on natural anchor+d4 candidates; GT offline metrics from cache only'),variants=res,rows=out),open(outp,'w'),indent=1)
    print('saved',outp)
if __name__=='__main__': main()
