"""Fixed-budget continuous local refinement of D5 candidates using source-view
swap-view edge consistency (no GT in search; GT only offline evaluation).

For each independent 56 pair, start from D5 top-1 candidate pose; repeatedly test
12 coordinate perturbations (rotation about source-camera x,y,z and translation
in source camera frame) at fixed decreasing steps, accept the best improving
point. Steps/budget are fixed for all pairs (no data-dependent thresholds).
"""
from __future__ import annotations
import argparse, json, os, sys, time, multiprocessing as mp, traceback
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rot
os.environ.setdefault('OMP_NUM_THREADS','1'); os.environ.setdefault('OPENBLAS_NUM_THREADS','1'); os.environ.setdefault('MKL_NUM_THREADS','1')
ROOT=Path('/home/data/return/paper_exam/FreeReg'); sys.path.insert(0,str(ROOT))
from experiments.freereg_swapview.swapview_common import (
    load_manifest, paths, get_K, native_source_field, rendered_field, edge_score_pair, support_score)
from experiments.freereg_coarsepose.eval_agreement_v2 import eval_ours_pair


def source_score(T_s2t, Q, E_s, info_s, K, H, W, stride, radius, sigma):
    T=np.asarray(T_s2t,float); Tc2i=np.linalg.inv(T)
    Qs=Q @ Tc2i[:3,:3].T + Tc2i[:3,3]
    E_ts, info_ts = rendered_field(Qs, K, H, W, stride=stride, radius=radius)
    ss=edge_score_pair(E_s, E_ts, sigma=sigma)
    sup=support_score(info_s, info_ts, sigma=sigma)
    return dict(edge=float(ss['centered_dice']), support=float(sup['centered_dice'])), E_ts, info_ts


def perturb_c2i(Tc2i, rot_vec=None, trans=None):
    M=np.eye(4)
    if rot_vec is not None:
        M[:3,:3]=Rot.from_rotvec(np.asarray(rot_vec,float)).as_matrix()
    if trans is not None:
        M[:3,3]=np.asarray(trans,float)
    return M @ Tc2i


def one(args):
    pid, scene, T_s2t0, stride, radius, sigma, steps_deg, steps_trans = args
    try:
        t0=time.time()
        row=load_manifest('7scenes')[pid]; K=get_K('7scenes',row); pp=paths('7scenes',row)
        Ds=np.load(pp['source_da3']).astype(np.float32)
        Q=np.load(pp['target_cloud']).astype(np.float64)
        H,W=Ds.shape
        E_s, info_s = native_source_field(Ds, K, stride=stride)
        T_init=np.asarray(T_s2t0,float); Tc2i_init=np.linalg.inv(T_init)
        T_gt_c2i = np.linalg.inv(np.asarray(row['source_pose'],float)) @ np.asarray(row['target_pose'],float)
        pcd=Q
        eval0=eval_ours_pair(T_init, T_gt_c2i, pcd)
        def score_of(T):
            sc,_,_ = source_score(T, Q, E_s, info_s, K, H, W, stride, radius, sigma)
            return sc['edge']
        best_T=T_init.copy(); best_sc=score_of(best_T); cur_T=T_init.copy(); cur_sc=best_sc
        evals=1; traj=[]
        for lev,(sd,st) in enumerate(zip(steps_deg, steps_trans)):
            rv=float(np.radians(sd)); tr=float(st)
            # 12 axis perturbations in source-camera frame around current
            trials=[]
            for ax in range(3):
                for sgn in (-1.0,1.0):
                    v=np.zeros(3); v[ax]=sgn*rv
                    trials.append((v,np.zeros(3)))
                    w=np.zeros(3); w[ax]=sgn*tr
                    trials.append((np.zeros(3),w))
            best_trial=None; best_trial_sc=cur_sc
            for rv3,tv3 in trials:
                Tc2i=perturb_c2i(np.linalg.inv(cur_T), rv3, tv3)
                Tt=np.linalg.inv(Tc2i)
                sc=score_of(Tt); evals+=1
                if sc>best_trial_sc:
                    best_trial_sc=sc; best_trial=(Tt,sc)
            if best_trial is not None:
                cur_T,cur_sc=best_trial
                if cur_sc>best_sc:
                    best_T,best_sc=cur_T.copy(),cur_sc
            traj.append(dict(level=lev, rot_deg=float(sd), trans=float(st), sc=float(cur_sc), evals=evals,
                             moved=bool(best_trial is not None)))
        eval1=eval_ours_pair(best_T,T_gt_c2i,pcd)
        return dict(pair_id=pid,scene=scene,error=None,init_metrics=eval0,final_metrics=eval1,
                    score_init=float(score_of(T_init)),score_final=float(best_sc),
                    T_init=T_init.tolist(),T_final=best_T.tolist(),evals=int(evals),
                    traj=traj,sec=time.time()-t0)
    except Exception:
        return dict(pair_id=pid,scene=scene,error=traceback.format_exc())


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--candidates', default='output/freereg_swapview/tf_candidates_ind56.json')
    ap.add_argument('--out', default='output/freereg_swapview/local_refine_ind56.json')
    ap.add_argument('--jobs', type=int, default=24)
    ap.add_argument('--stride', type=int, default=4); ap.add_argument('--radius', type=int, default=2)
    ap.add_argument('--sigma', type=float, default=2.0)
    ap.add_argument('--steps_deg', default='2,1,0.5'); ap.add_argument('--steps_trans', default='0.05,0.025,0.0125')
    a=ap.parse_args()
    cj=json.load(open(ROOT/a.candidates))
    steps_deg=[float(x) for x in a.steps_deg.split(',')]
    steps_trans=[float(x) for x in a.steps_trans.split(',')]
    tasks=[]
    for r in cj['rows']:
        if r.get('error'): continue
        cs=r['candidates']; b=max(cs,key=lambda c:c['score'])
        tasks.append((r['pair_id'],r['scene'],b['T'],a.stride,a.radius,a.sigma,steps_deg,steps_trans))
    t0=time.time(); rows=[]
    with mp.get_context('spawn').Pool(min(a.jobs,len(tasks))) as pool:
        for rec in pool.imap_unordered(one,tasks):
            rows.append(rec)
            if len(rows)%4==0 or len(rows)==len(tasks):
                print(len(rows),'/',len(tasks),'err',sum(x.get('error') is not None for x in rows),f'{time.time()-t0:.1f}s',flush=True)
    order={t[0]:i for i,t in enumerate(tasks)}; rows.sort(key=lambda r: order[r['pair_id']])
    # metrics
    ok=[r for r in rows if not r.get('error')]
    def agg(key):
        rr=np.mean([r[key]['RR'] for r in ok]); rre=np.mean([r[key]['RRE'] for r in ok if r[key].get('pose_valid')]); rte=np.mean([r[key]['RTE'] for r in ok if r[key].get('pose_valid')]); bad=sum(r[key]['bad_pose'] for r in ok)
        return dict(RR=float(rr),RRE=float(rre),RTE=float(rte),bad=int(bad),n=len(ok))
    summary=dict(before=agg('init_metrics'),after=agg('final_metrics'),
                 wins=int(sum(r['final_metrics']['RR'] and not r['init_metrics']['RR'] for r in ok)),
                 losses=int(sum(r['init_metrics']['RR'] and not r['final_metrics']['RR'] for r in ok)),
                 scored_improved=int(sum(r['score_final']>r['score_init'] for r in ok)),
                 mean_delta_rmse=float(np.mean([r['final_metrics']['rmse']-r['init_metrics']['rmse'] for r in ok])),
                 mean_evals=float(np.mean([r['evals'] for r in ok])))
    outp=ROOT/a.out; outp.parent.mkdir(parents=True,exist_ok=True)
    json.dump(dict(meta=dict(steps_deg=steps_deg,steps_trans=steps_trans,sigma=a.sigma,stride=a.stride,
                             note='source-only continuous local pattern search from D5 top1; fixed budget; GT offline eval only'),
                   rows=rows,summary=summary,wall_s=time.time()-t0),open(outp,'w'),indent=1)
    print('summary',summary)
    print('saved',outp,'wall',round(time.time()-t0,1))

if __name__=='__main__': main()
