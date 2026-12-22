import argparse, json, sys, time
from pathlib import Path
import numpy as np
ROOT=Path('/home/data/return/paper_exam/FreeReg'); sys.path.insert(0,str(ROOT))
from experiments.freereg_coarsepose.eval_agreement_v2 import valid_T, rmse_points, rre_rte

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--manifest',required=True); ap.add_argument('--result',required=True); ap.add_argument('--out',default=None); a=ap.parse_args()
    man=json.load(open(ROOT/a.manifest)); res=json.load(open(ROOT/a.result))
    by={r['pair_id']:r for r in res['records']}; rows=[]
    for p in man['pairs']:
        r=by.get(p['pair_id']); image_pose=np.asarray(p['source_pose'],float); cloud_pose=np.asarray(p['target_pose'],float)
        Tgt=np.linalg.inv(image_pose)@cloud_pose
        pcd=np.load(p['target_cloud']).astype(np.float64)
        T=None if r is None else r.get('T_rigid',r.get('T'))
        ok=False; rm=np.inf; rre=None; rte=None
        if T is not None:
            try: Tout=np.asarray(T,float)
            except Exception: Tout=None
            if Tout is not None and valid_T(Tout):
                Test=np.linalg.inv(Tout)
                if valid_T(Test):
                    rm=rmse_points(pcd,Tgt,Test); rre,rte=rre_rte(Tgt,Test); ok=True
        rows.append(dict(pair_id=p['pair_id'],scene=p['scene'],RR=int(ok and rm<0.1),rmse=float(rm),
                         pose_valid=ok,RRE=rre,RTE=rte,bad=bool((not ok) or (rre>=5 or rte>=0.1)),
                         time_s=None if r is None else r.get('time_s'), error=None if r is None else r.get('error')))
    scenes=sorted({x['scene'] for x in rows}); per=[]; allv=[x for x in rows if x['pose_valid']]
    def macro(vals): return float(np.mean(vals)) if vals else None
    for s in scenes:
        rs=[x for x in rows if x['scene']==s]; vs=[x for x in rs if x['pose_valid']]
        per.append(dict(scene=s,n=len(rs),RR=float(np.mean([x['RR'] for x in rs])),
                        RRE_mean=float(np.mean([x['RRE'] for x in vs])) if vs else None,
                        RRE_median=float(np.median([x['RRE'] for x in vs])) if vs else None,
                        RTE_mean=float(np.mean([x['RTE'] for x in vs])) if vs else None,
                        RTE_median=float(np.median([x['RTE'] for x in vs])) if vs else None,
                        bad=float(np.mean([x['bad'] for x in rs]))))
    ts=[x['time_s'] for x in rows if x['time_s'] is not None]
    summ=dict(n=len(rows),n_pose_valid=len(allv),RR=float(np.mean([x['RR'] for x in rows])),
              RRE_mean=macro([p['RRE_mean'] for p in per]),RRE_median=macro([p['RRE_median'] for p in per]),
              RTE_mean=macro([p['RTE_mean'] for p in per]),RTE_median=macro([p['RTE_median'] for p in per]),
              bad_pose_rate=macro([p['bad'] for p in per]),
              time_mean_s=float(np.mean(ts)) if ts else None,
              wall_s=res.get('wall_s'),wall_fps=(len(rows)/res['wall_s']) if res.get('wall_s') else None,
              config=res.get('config'))
    out=dict(summary=summ,per_scene=per,pairs=rows)
    if a.out: json.dump(out,open(ROOT/a.out,'w'),indent=1)
    print(json.dumps(summ,indent=1,ensure_ascii=False))
if __name__=='__main__': main()
