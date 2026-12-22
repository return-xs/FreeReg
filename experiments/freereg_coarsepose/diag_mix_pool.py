"""Fixed Stage-1 candidate-pool ranking diagnostic: old composite vs TF_MIX score."""
from __future__ import annotations
import os
os.environ.setdefault('OMP_NUM_THREADS','1'); os.environ.setdefault('OPENBLAS_NUM_THREADS','1'); os.environ.setdefault('MKL_NUM_THREADS','1')
import argparse, json, time, multiprocessing as mp, sys
from pathlib import Path
import numpy as np
ROOT = Path('/home/data/return/paper_exam/FreeReg'); sys.path.insert(0, str(ROOT))
from experiments.freereg_coarsepose import continuous_global as CG, mixture_global as MG
from experiments.freereg_coarsepose.eval_agreement_v2 import eval_ours_pair

def one(args):
    row, cfg = args; base = ROOT / cfg['base']; pid = row['pair_id']
    try:
        zs = np.load(base/'structural_cache/src'/row['image_file'].replace('.png','.npz'))
        zt = np.load(base/cfg.get('target_dir','structural_cache/tgt_conf_adap_v2')/row['cloud_file'].replace('.npy','.npz'))
        P,NP,wP,trP = zs['P'],zs['NP'],zs['wP'],zs['tr']
        Q,NQ,wQ,trQ = zt['P'],zt['NP'],zt['wP'],zt['tr']
        obj_s, cands = MG.generate_stage1_candidates(P,NP,wP,Q,NQ,wQ,seeds=tuple(cfg['seeds']),sigmas=(0.20,0.12),
                                                      maxiter=35,popsize=10,n_eval=350,refine_iters=25)
        obj_e = CG.ContinuousObjective(P,NP,wP,Q,NQ,wQ,n_eval=400,w_exp=2.0,w_floor=0.0)
        mix = MG.MixtureObjective(P,NP,wP,Q,NQ,wQ,trP=trP,trQ=trQ)
        Tgt = np.linalg.inv(np.asarray(row['source_pose'],float)) @ np.asarray(row['target_pose'],float)
        pcd = np.load(row['target_cloud']).astype(np.float64)
        out=[]
        for T,tag in cands:
            x = MG._to_x(T)
            s_old = float(obj_e.score(x) + 0.05*obj_s.score(x))
            s_mix = float(mix.score_T(T))
            r = eval_ours_pair(T, Tgt, pcd)
            out.append(dict(tag=tag,T=np.asarray(T).tolist(),s_old=s_old,s_mix=s_mix,
                            RR=int(r['RR']),RRE=r.get('RRE'),RTE=r.get('RTE'),rmse=r.get('rmse')))
        return dict(pair_id=pid,scene=row['scene'],cands=out,error=None)
    except Exception:
        import traceback
        return dict(pair_id=pid,scene=row.get('scene'),cands=[],error=traceback.format_exc())

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--manifest',required=True); ap.add_argument('--ids',required=True)
    ap.add_argument('--base',required=True); ap.add_argument('--out',required=True); ap.add_argument('--jobs',type=int,default=16)
    a=ap.parse_args(); man={p['pair_id']:p for p in json.load(open(ROOT/a.manifest))['pairs']}
    ids=[x.strip() for x in open(ROOT/a.ids) if x.strip()]
    cfg=dict(base=a.base,seeds=[0,1])
    t0=time.time(); recs={}
    with mp.get_context('spawn').Pool(a.jobs) as pool:
        for r in pool.imap_unordered(one, [(man[i],cfg) for i in ids]):
            recs[r['pair_id']]=r
            if len(recs)%10==0 or r.get('error'): print(len(recs),'/',len(ids),r['pair_id'],'err',r.get('error') is not None,flush=True)
    json.dump(dict(n=len(ids),records=[recs[i] for i in ids],wall_s=time.time()-t0),open(ROOT/a.out,'w'))
    # summaries: top1 by each score, oracle min rmse, pairwise order accuracy
    stats={k:[] for k in ['old','mix']}; best_or=[]; win_mix=0; pair_tot=0; pair_acc={'old':0,'mix':0}
    for pid in ids:
        cs=recs[pid]['cands']
        if not cs: continue
        for meth,key in [('old','s_old'),('mix','s_mix')]:
            top=max(cs,key=lambda c:c[key]); stats[meth].append(top)
        bm=min(cs,key=lambda c:c['rmse'] if c['rmse'] is not None else 1e9); best_or.append(bm)
        # pairwise order (rmse vs score)
        for i in range(len(cs)):
            for j in range(i+1,len(cs)):
                if cs[i]['rmse'] is None or cs[j]['rmse'] is None: continue
                if abs(cs[i]['rmse']-cs[j]['rmse'])>1e-6:
                    pair_tot+=1
                    for meth,key in [('old','s_old'),('mix','s_mix')]:
                        if (cs[i]['rmse']<cs[j]['rmse']) == (cs[i][key]>cs[j][key]): pair_acc[meth]+=1
    summary=dict(n=len(ids),wall_s=time.time()-t0,pair_order_acc_old=pair_acc['old']/max(pair_tot,1),pair_order_acc_mix=pair_acc['mix']/max(pair_tot,1))
    for name,rows in [('old_top1',stats['old']),('mix_top1',stats['mix']),('oracle_argmin_rmse',best_or)]:
        summary[name]=dict(RR=float(np.mean([r['RR'] for r in rows])),
                           RRE_mean=float(np.mean([r['RRE'] for r in rows if r['RRE'] is not None])),
                           RTE_mean=float(np.mean([r['RTE'] for r in rows if r['RTE'] is not None])))
    json.dump(summary,open(ROOT/a.out.replace('.json','_summary.json'),'w'),indent=1)
    print(json.dumps(summary,indent=1))
if __name__=='__main__': main()
