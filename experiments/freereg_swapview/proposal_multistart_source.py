"""Exploratory equal-budget multi-start source-guided proposal pilot on dev56.

For each pair take D5 top-3 candidates; from each propose 12 fixed-axis perturbations
(2 deg / 0.05 m in source-camera frame) + center, evaluate source-view swap score;
select best proposal by source score. Total 39 score evaluations/pair (same budget
class as local refine). GT only offline evaluation.
"""
from __future__ import annotations
import argparse, json, os, sys, time, multiprocessing as mp, traceback
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rot
os.environ.setdefault('OMP_NUM_THREADS','1'); os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
ROOT=Path('/home/data/return/paper_exam/FreeReg'); sys.path.insert(0,str(ROOT))
from experiments.freereg_swapview.swapview_common import load_manifest, paths, get_K, native_source_field, source_view_score
from experiments.freereg_coarsepose.eval_agreement_v2 import eval_ours_pair


def one(args):
    pid, scene, cands, rot_deg, trans, stride, radius, sigma = args
    try:
        t0=time.time(); row=load_manifest('7scenes')[pid]; K=get_K('7scenes',row); pp=paths('7scenes',row)
        Ds=np.load(pp['source_da3']).astype(np.float32); Q=np.load(pp['target_cloud']).astype(np.float64); H,W=Ds.shape
        E_s,info_s=native_source_field(Ds,K,stride=stride)
        T_gt_c2i=np.linalg.inv(np.asarray(row['source_pose'],float)) @ np.asarray(row['target_pose'],float)
        pcd=Q
        base=max(cands,key=lambda c:c['d5_score']); T_base=np.asarray(base['T'],float)
        evals=0; proposals=[]
        def score(T):
            return source_view_score(T,Q,E_s,info_s,K,H,W,stride=stride,radius=radius,sigma=sigma)['source_centered_dice']
        for c in cands[:3]:
            T0=np.asarray(c['T'],float); Tc20=np.linalg.inv(T0)
            sc0=score(T0); evals+=1; best_T=T0.copy(); best_sc=sc0; best_rank=int(c['rank'])
            for ax in range(3):
                for sgn in (-1.0,1.0):
                    # rotation in source camera frame: c2i' = R_delta @ c2i
                    v=np.zeros(3); v[ax]=sgn*np.radians(rot_deg)
                    Mrot=np.eye(4); Mrot[:3,:3]=Rot.from_rotvec(v).as_matrix()
                    Tt=np.linalg.inv(Mrot @ Tc20); sc=score(Tt); evals+=1
                    if sc>best_sc: best_sc=sc; best_T=Tt; best_rank=int(c['rank'])
                    # translation in source camera frame: c2i' = trans_delta @ c2i
                    w=np.zeros(3); w[ax]=sgn*trans
                    Mtr=np.eye(4)
                    # translation acts on source camera points: q_s' = q_s + w -> c2i' = trans(w) @ c2i
                    Mtr[:3,3]=w
                    Tt=np.linalg.inv(Mtr @ Tc20); sc=score(Tt); evals+=1
                    if sc>best_sc: best_sc=sc; best_T=Tt; best_rank=int(c['rank'])
            proposals.append((best_sc,best_T,best_rank))
        b_sc,b_T,b_rank=max(proposals,key=lambda x:x[0])
        return dict(pair_id=pid,scene=scene,error=None,base_metrics=eval_ours_pair(T_base,T_gt_c2i,pcd),
                    prop_metrics=eval_ours_pair(b_T,T_gt_c2i,pcd),evals=evals,
                    base_score=float(score(T_base)) if False else None,
                    prop_score=float(b_sc),start_rank=int(b_rank),sec=time.time()-t0)
    except Exception:
        return dict(pair_id=pid,scene=scene,error=traceback.format_exc())

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--candidates',default='output/freereg_swapview/tf_candidates_ind56.json')
    ap.add_argument('--rerank',default='output/freereg_swapview/swapview_rerank_ind56.json')
    ap.add_argument('--out',default='output/freereg_swapview/proposal_multistart_ind56.json')
    ap.add_argument('--jobs',type=int,default=28); ap.add_argument('--rot_deg',type=float,default=2.0)
    ap.add_argument('--trans',type=float,default=0.05); ap.add_argument('--stride',type=int,default=4)
    ap.add_argument('--radius',type=int,default=2); ap.add_argument('--sigma',type=float,default=2.0)
    a=ap.parse_args()
    # rerank JSON already has d5_score; local refine input had candidates JSON; use rerank for d5_score
    d=json.load(open(ROOT/a.rerank))
    tasks=[]
    for r in d['rows']:
        if r.get('error'): continue
        cs=sorted(r['candidates'],key=lambda c:c['d5_score'],reverse=True)
        tasks.append((r['pair_id'],r['scene'],cs,a.rot_deg,a.trans,a.stride,a.radius,a.sigma))
    t0=time.time(); rows=[]
    with mp.get_context('spawn').Pool(min(a.jobs,len(tasks))) as pool:
        for rec in pool.imap_unordered(one,tasks):
            rows.append(rec)
            if len(rows)%8==0 or len(rows)==len(tasks):
                print(len(rows),'/',len(tasks),'err',sum(x.get('error') is not None for x in rows),f'{time.time()-t0:.1f}s',flush=True)
    ok=[r for r in rows if not r.get('error')]
    def agg(key):
        return dict(RR=float(np.mean([r[key]['RR'] for r in ok])),bad=int(sum(r[key]['bad_pose'] for r in ok)),
                    RRE=float(np.mean([r[key]['RRE'] for r in ok if r[key].get('pose_valid')])),
                    RTE=float(np.mean([r[key]['RTE'] for r in ok if r[key].get('pose_valid')])))
    w=sum(r['prop_metrics']['RR']==1 and r['base_metrics']['RR']==0 for r in ok)
    l=sum(r['prop_metrics']['RR']==0 and r['base_metrics']['RR']==1 for r in ok)
    summary=dict(before=agg('base_metrics'),after=agg('prop_metrics'),wins=int(w),losses=int(l),n=len(ok),mean_evals=float(np.mean([r['evals'] for r in ok])))
    json.dump(dict(meta=dict(rot_deg=a.rot_deg,trans=a.trans,stride=a.stride,radius=a.radius,sigma=a.sigma,
                             note='dev56 exploratory multi-start D5 top3 source-guided proposal; 39 score evals/pair; GT offline only'),
                   rows=rows,summary=summary,wall_s=time.time()-t0),open(ROOT/a.out,'w'),indent=1)
    print('summary',summary)
if __name__=='__main__': main()
