"""Diagnostic: rerank frozen MVF unified D4 candidate bank with single KSF point structural likelihood.

No zscore/7-channel weights; fixed denominator; GT only offline metrics.
"""
from __future__ import annotations
import argparse,json,os,sys,time,traceback,multiprocessing as mp
from pathlib import Path
import numpy as np
os.environ.setdefault('OMP_NUM_THREADS','1'); os.environ.setdefault('OPENBLAS_NUM_THREADS','1'); os.environ.setdefault('MKL_NUM_THREADS','1')
ROOT=Path('/home/data/return/paper_exam/FreeReg')
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from experiments.freereg_multirep.multirep_common import get_dataset_spec,load_proposal_rows,dataset_manifest_rows
from experiments.freereg_mvf_d4d5.mvf_common import reconstruct_T
from experiments.freereg_ksc import ksc_common as K
from experiments.freereg_coarsepose.eval_agreement_v2 import eval_ours_pair
from experiments.freereg_swapview_3l.summarize_pilot import summarize_rows,invalid_metrics

MAN=[]; EV={}; MAPS={}; SRC_KEEP=None

def _one(pid):
    t0=time.time()
    try:
        r=next(x for x in MAN if x['pair_id']==pid)
        er=EV[pid]
        sc,tc=K.load_pair_cache(r)
        scorer=K.D5Scorer(None,None,sc,tc)
        # unique candidate pool ordered by candidate_ids (raw indices from evidence)
        ids=er['candidate_ids']; srcs=er['sources']; ranks=er['ranks']
        pool=er['pool_unique_indices']
        Ts=[]; cids=[]
        for raw in pool:
            if SRC_KEEP is not None and srcs[raw] not in SRC_KEEP:
                continue
            Ts.append(reconstruct_T(MAPS,pid,srcs[raw],ranks[raw]))
            cids.append(ids[raw])
        scores=np.array([scorer.point_loglik(T) for T in Ts],float)
        finite=np.where(np.isfinite(scores))[0]
        if len(finite):
            bi=int(finite[np.argmax(scores[finite])]); T=Ts[bi]; cid=cids[bi]; err=None
        else:
            T=np.eye(4); cid=None; err='no_finite'; bi=None
        Rs=np.asarray(r['source_pose'],float); Rt=np.asarray(r['target_pose'],float)
        T_gt=np.linalg.inv(Rs)@Rt
        pcd=np.load(r['target_cloud']).astype(float)
        try: met=eval_ours_pair(T,T_gt,pcd)
        except Exception: met=invalid_metrics()
        return dict(pair_id=pid,scene=r.get('scene'),error=err,T=T.tolist(),cid=cid,
                    score=float(scores[bi]) if bi is not None else float('-inf'),
                    n_pool=len(Ts),metrics_offline=met,wall_s=time.time()-t0)
    except Exception:
        return dict(pair_id=pid,scene=None,error=traceback.format_exc(),T=None,cid=None,
                    score=None,n_pool=0,metrics_offline=invalid_metrics(),wall_s=time.time()-t0)

def main():
    global MAN,EV,MAPS,SRC_KEEP
    ap=argparse.ArgumentParser(); ap.add_argument('--out',required=True); ap.add_argument('--jobs',type=int,default=32); ap.add_argument('--limit',type=int,default=0)
    ap.add_argument('--sources',default='anchor,d4',help='comma list of natural D4 source(s), e.g. anchor,d4')
    a=ap.parse_args(); ds='7scenes'; SRC_KEEP=set(a.sources.split(',')) if a.sources else None; spec=get_dataset_spec(ds); man=dataset_manifest_rows(ds)
    ev=json.load(open(ROOT/f'output/freereg_d1d/multirep_evidence_7s_control.json'))['rows']
    EV={r['pair_id']:r for r in ev}; MAN=man; MAPS=load_proposal_rows(ds)
    if a.limit>0: man=man[:a.limit]
    tasks=[r['pair_id'] for r in man]; out=[]; t0=time.time()
    ctx=mp.get_context('fork')
    with ctx.Pool(min(a.jobs,max(1,len(tasks)))) as pool:
        for rec in pool.imap_unordered(_one,tasks):
            out.append(rec)
            if len(out)%100==0 or len(out)==len(tasks): print(len(out),'/',len(tasks),flush=True)
    order={r['pair_id']:i for i,r in enumerate(man)}; out.sort(key=lambda r:order.get(r['pair_id'],0))
    rows=[dict(pair_id=r['pair_id'],scene=r['scene'],error=r['error'],
               selected_metrics={'point':r['metrics_offline']}) for r in out]
    summary=summarize_rows(rows,expected_ids=[r['pair_id'] for r in man],
        scene_by_id={r['pair_id']:r['scene'] for r in man},baseline='point')
    m=summary['methods'].get('point',{})
    outp=ROOT/a.out; outp.parent.mkdir(parents=True,exist_ok=True)
    json.dump(dict(meta=dict(dataset=ds,n=len(out),wall_s=time.time()-t0,
        note='diagnostic point-likelihood rerank of frozen MVF unified D4 bank; single objective; GT offline only'),
        summary=m,rows=out),open(outp,'w'),indent=1)
    print('saved',outp,'wall',round(time.time()-t0,1),'RR',m.get('RR'),'RRE',m.get('RRE_mean'),'RTE',m.get('RTE_mean'),'bad',m.get('bad_pose'))
if __name__=='__main__': main()
