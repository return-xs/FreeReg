"""Diagnostic: D4-KSC beam oracle coverage vs D5-KSC selection bottleneck."""
from __future__ import annotations
import argparse,json,os,sys,time,traceback,multiprocessing as mp
from pathlib import Path
import numpy as np
os.environ.setdefault('OMP_NUM_THREADS','1'); os.environ.setdefault('OPENBLAS_NUM_THREADS','1'); os.environ.setdefault('MKL_NUM_THREADS','1')
ROOT=Path('/home/data/return/paper_exam/FreeReg')
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from experiments.freereg_ksc import ksc_common as K
from experiments.freereg_coarsepose.eval_agreement_v2 import eval_ours_pair
from experiments.freereg_swapview_3l.summarize_pilot import summarize_rows,invalid_metrics

def _one(row):
    pid=row['pair_id']; t0=time.time()
    try:
        sc,tc=K.load_pair_cache(row); ts=K.extract_ksf_tokens(sc); tt=K.extract_ksf_tokens(tc)
        scorer=K.D5Scorer(ts,tt,sc,tc)
        poses,meta=K.d4_ksc_candidates(ts,tt,score_fn=scorer.point_loglik)
        Rs=np.asarray(row['source_pose'],float); Rt=np.asarray(row['target_pose'],float)
        T_gt=np.linalg.inv(Rs)@Rt; pcd=np.load(row['target_cloud']).astype(float)
        comps=[]; mets=[]
        for T in poses:
            a,b=scorer.components(T)
            if not (np.isfinite(a) and np.isfinite(b)):
                a=float('-inf') if not np.isfinite(a) else a
                b=float('-inf') if not np.isfinite(b) else b
            comps.append((a,b))
            try: mets.append(eval_ours_pair(T,T_gt,pcd))
            except Exception: mets.append(invalid_metrics())
        comps=np.asarray(comps,float)
        def pick(idx):
            return mets[int(idx)] if len(mets) else invalid_metrics()
        def argmax(v):
            finite=np.where(np.isfinite(v))[0]
            return int(finite[np.argmax(v[finite])]) if len(finite) else None
        idx_comb=argmax(comps[:,0]+comps[:,1]); idx_tok=argmax(comps[:,0]); idx_pt=argmax(comps[:,1])
        # offline oracle only diagnostic: any candidate RR1; best RRE among pose_valid
        rrs=[int(m.get('RR',0)) for m in mets]
        rr1=[i for i,x in enumerate(rrs) if x==1]
        oracle_any=bool(rr1)
        rres=[(m.get('RRE'),i) for i,m in enumerate(mets) if m.get('pose_valid') and m.get('RRE') is not None and np.isfinite(m['RRE'])]
        oracle_rre=min(rres)[0] if rres else None
        return dict(pair_id=pid,scene=row.get('scene'),error=None,
                    candidates_n=len(poses),
                    metrics_comb=pick(idx_comb) if idx_comb is not None else invalid_metrics(),
                    metrics_tok=pick(idx_tok) if idx_tok is not None else invalid_metrics(),
                    metrics_point=pick(idx_pt) if idx_pt is not None else invalid_metrics(),
                    idx_comb=idx_comb,idx_tok=idx_tok,idx_point=idx_pt,
                    oracle_any_RR1=oracle_any,oracle_best_RRE=oracle_rre,
                    best_combo_score=float(np.nanmax(comps[:,0]+comps[:,1])),
                    wall_s=time.time()-t0)
    except Exception:
        return dict(pair_id=pid,scene=row.get('scene'),error=traceback.format_exc(),
                    candidates_n=0,metrics_comb=invalid_metrics(),metrics_tok=invalid_metrics(),
                    metrics_point=invalid_metrics(),oracle_any_RR1=False,oracle_best_RRE=None)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out',required=True); ap.add_argument('--jobs',type=int,default=48)
    ap.add_argument('--manifest',default='output/freereg_coarsepose/manifests/7scenes_test_matchable_overlap50.json')
    ap.add_argument('--limit',type=int,default=0)
    a=ap.parse_args(); man=json.load(open(ROOT/a.manifest))['pairs']
    if a.limit>0: man=man[:a.limit]
    out=[]; t0=time.time()
    with mp.get_context('spawn').Pool(min(a.jobs,max(1,len(man)))) as pool:
        for rec in pool.imap_unordered(_one,man):
            out.append(rec)
            if len(out)%100==0 or len(out)==len(man): print(len(out),'/',len(man),flush=True)
    order={r['pair_id']:i for i,r in enumerate(man)}; out.sort(key=lambda r:order.get(r['pair_id'],0))
    rows=[]
    for r in out:
        rows.append(dict(pair_id=r['pair_id'],scene=r.get('scene'),error=r.get('error'),
                         selected_metrics={'comb':r['metrics_comb'],'token':r['metrics_tok'],'point':r['metrics_point']}))
    summary=summarize_rows(rows,expected_ids=[r['pair_id'] for r in man],
        scene_by_id={r['pair_id']:r['scene'] for r in man},baseline='comb')
    ok=[r for r in out if r.get('error') is None]
    orc=dict(n=len(ok),any_RR1=int(sum(1 for r in ok if r['oracle_any_RR1'])),
             rate_RR1=float(np.mean([r['oracle_any_RR1'] for r in ok])) if ok else None,
             median_best_RRE=float(np.median([r['oracle_best_RRE'] for r in ok if r['oracle_best_RRE'] is not None])) if ok else None)
    outp=ROOT/a.out; outp.parent.mkdir(parents=True,exist_ok=True)
    json.dump(dict(meta=dict(manifest=a.manifest,n=len(out),wall_s=time.time()-t0,
                             note='offline bottleneck diagnostic; oracle/GT metrics never enter inference'),
                   summary=summary,oracle_beam=orc,rows=out),open(outp,'w'),indent=1)
    print('saved',outp,'wall',round(time.time()-t0,1))
    for k in ('comb','token','point'):
        m=summary['methods'][k]; print(k,'RR',m['RR'],'RRE',m['RRE_mean'],'RTE',m['RTE_mean'],'bad',m['bad_pose'])
    print('oracle_beam',orc)
if __name__=='__main__': main()
