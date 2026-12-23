"""Stage 0: KSF key-structure token/relation extraction validation (offline diagnostics)."""
from __future__ import annotations
import argparse, json, os, sys, time, traceback, multiprocessing as mp
from pathlib import Path
import numpy as np
os.environ.setdefault('OMP_NUM_THREADS','1'); os.environ.setdefault('OPENBLAS_NUM_THREADS','1'); os.environ.setdefault('MKL_NUM_THREADS','1')
ROOT=Path('/home/data/return/paper_exam/FreeReg')
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from experiments.freereg_ksc import ksc_common as K

def _one(task):
    row, fm = task
    pid=row['pair_id']
    try:
        sc,tc=K.load_pair_cache(row)
        ts=K.extract_ksf_tokens(sc); tt=K.extract_ksf_tokens(tc)
        rs=K.token_relations(ts); rt=K.token_relations(tt)
        Rs=np.asarray(row['source_pose'],float); Rt=np.asarray(row['target_pose'],float)
        Tgt=np.linalg.inv(Rs)@Rt  # cloud->image GT (diagnostic only)
        T_inv=np.linalg.inv(Tgt)  # image->cloud: source camera -> target camera
        # token overlap under GT: align source token centers with cloud->image? Cache source P is in source camera, target Q in target camera.
        # T_inv maps source camera to target camera; use it to compare token centers in target frame.
        tov=K.token_overlap_gt(ts,tt,T_inv)
        wf=fm.get(pid,{}).get('ov',{}).get('gt',{}).get('wfrac10')
        rv=fm.get(pid,{}).get('ov',{}).get('gt',{}).get('rev_wfrac10')
        return dict(pair_id=pid, scene=row.get('scene'), error=None,
                    n_tok_src=len(ts['C']), n_tok_tgt=len(tt['C']),
                    mass_top_src=float(ts['mass'][0]) if len(ts['mass']) else None,
                    mass_top_tgt=float(tt['mass'][0]) if len(tt['mass']) else None,
                    eig_ratio_src=float(ts['eig'][:,1].mean()/max(ts['eig'][:,2].mean(),1e-12)) if len(ts['C']) else None,
                    eig_ratio_tgt=float(tt['eig'][:,1].mean()/max(tt['eig'][:,2].mean(),1e-12)) if len(tt['C']) else None,
                    tr_med_src=float(np.median(ts['tr'])) if len(ts['tr']) else None,
                    tr_med_tgt=float(np.median(tt['tr'])) if len(tt['tr']) else None,
                    rel_dist_src_mean=float(rs['dist'].mean()) if len(rs['dist']) else None,
                    rel_dist_tgt_mean=float(rt['dist'].mean()) if len(rt['dist']) else None,
                    abs_dot_src_mean=float(rs['abs_dot'].mean()) if len(rs['abs_dot']) else None,
                    abs_dot_tgt_mean=float(rt['abs_dot'].mean()) if len(rt['abs_dot']) else None,
                    token_overlap_gt=tov,
                    gt_wfrac10=wf, gt_rev_wfrac10=rv,
                    ours_RR=fm.get(pid,{}).get('ours_RR'), raw_RR=fm.get(pid,{}).get('raw_RR'))
    except Exception:
        return dict(pair_id=pid, scene=row.get('scene'), error=traceback.format_exc())

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--manifest', default='output/freereg_coarsepose/manifests/7scenes_test_matchable_overlap50.json')
    ap.add_argument('--fm', default='output/freereg_coarsepose/7scenes/failure_modes_diag.json')
    ap.add_argument('--out', required=True)
    ap.add_argument('--jobs', type=int, default=32)
    ap.add_argument('--limit', type=int, default=0)
    a=ap.parse_args()
    man=json.load(open(ROOT/a.manifest))['pairs']
    fm={r['pair_id']:r for r in json.load(open(ROOT/a.fm))}
    if a.limit>0: man=man[:a.limit]
    out=[]; t0=time.time()
    tasks=[(r,fm) for r in man]
    with mp.get_context('spawn').Pool(min(a.jobs,max(1,len(tasks)))) as pool:
        for rec in pool.imap_unordered(_one,tasks):
            out.append(rec)
            if len(out)%200==0 or len(out)==len(tasks): print(len(out),'/',len(tasks),flush=True)
    order={r['pair_id']:i for i,r in enumerate(man)}
    out.sort(key=lambda r: order.get(r['pair_id'],0))
    ok=[r for r in out if r.get('error') is None]
    def corr(a_key,b_key):
        xs=[]; ys=[]
        for r in ok:
            x=r.get(a_key); y=r.get(b_key)
            if isinstance(x,(int,float)) and isinstance(y,(int,float)) and np.isfinite(x) and np.isfinite(y): xs.append(x); ys.append(y)
        return float(np.corrcoef(xs,ys)[0,1]) if len(xs)>2 else None
    summary=dict(n=len(out),n_ok=len(ok),n_err=len(out)-len(ok),wall_s=time.time()-t0,
                 corr_token_overlap_vs_gt_wfrac10=corr('token_overlap_gt','gt_wfrac10'),
                 corr_token_overlap_vs_ours_RR=corr('token_overlap_gt','ours_RR'),
                 mean_token_overlap_gt=float(np.mean([r['token_overlap_gt'] for r in ok])) if ok else None,
                 mean_abs_dot_src=float(np.mean([r['abs_dot_src_mean'] for r in ok if r['abs_dot_src_mean'] is not None])) if ok else None,
                 mean_rel_dist_src=float(np.mean([r['rel_dist_src_mean'] for r in ok if r['rel_dist_src_mean'] is not None])) if ok else None)
    outp=ROOT/a.out; outp.parent.mkdir(parents=True,exist_ok=True)
    json.dump(dict(meta=dict(stage='stage0_ksf_token_relations',manifest=a.manifest,
                             note='offline KG diagnostics; GT only for token_overlap_gt; no inference use'),
                   summary=summary, rows=out),open(outp,'w'),indent=1)
    print(json.dumps(summary,indent=1)); print('saved',outp)
if __name__=='__main__': main()
