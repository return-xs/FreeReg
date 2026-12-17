import sys,json,numpy as np
from pathlib import Path
sys.path.insert(0,'.')
from experiments.freereg_coarsepose.eval_coarsepose import load_gt, eval_corr
from experiments.freereg_biedge.eval_protocol import pose_metrics

def eval_split(split):
    man=json.load(open(f'output/freereg_arch/manifests/scannet_{split}.json'))
    res=json.load(open(f'output/freereg_coarsepose/thresholdfree/{split}_TF.json'))
    by={r['pair_id']:r for r in res['records']}
    rows=[]; times=[]
    for row in man['pairs']:
        pid=row['pair_id']; rec=by.get(pid); T_gt,gs,gt_,Ks,Kt=load_gt(row)
        if rec is None or rec.get('T') is None:
            rows.append(dict(pair_id=pid,abstain=True,rr=False,rre=None,rte=None,ir=0, inliers=0,fmr=False,ir_dir=0,ir_gt=0)); continue
        T=np.asarray(rec['T'],float)
        pm=pose_metrics(T_gt,T,20.0,0.5); cm=eval_corr(rec.get('matches',[]),T_gt,gs,gt_,Ks,Kt)
        rows.append(dict(pair_id=pid,abstain=False,rr=bool(pm['rr']),rre=pm['rre'],rte=pm['rte'],
                         ir=cm['ir'],inliers=cm['inliers'],fmr=cm['fmr'],ir_dir=cm['ir_dir'],ir_gt=cm['ir_gt']))
        times.append(rec['time_s'])
    rres=[r['rre'] for r in rows if r['rre'] is not None]; rtes=[r['rte'] for r in rows if r['rte'] is not None]
    met=dict(n=len(rows),n_pose=sum(not r['abstain'] for r in rows),n_rr=sum(r['rr'] for r in rows),
             RR=float(np.mean([r['rr'] for r in rows])),RRE_mean=float(np.mean(rres)) if rres else None,
             RTE_mean=float(np.mean(rtes)) if rtes else None,
             IR=float(np.mean([r['ir'] for r in rows])),IN=float(np.mean([r['inliers'] for r in rows])),
             FMR=float(np.mean([r['fmr'] for r in rows])),IR_dir=float(np.mean([r['ir_dir'] for r in rows])),
             IR_gt=float(np.mean([r['ir_gt'] for r in rows])),FPS=float(8.0/np.mean(times)) if times else None)
    json.dump(dict(metrics=met,pairs=rows),open(f'output/freereg_coarsepose/thresholdfree/{split}_TF_metrics.json','w'),indent=1)
    print(split,met)
for s in ('dev24','test24'): eval_split(s)
