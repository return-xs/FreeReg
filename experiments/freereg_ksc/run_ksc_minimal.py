"""Minimal end-to-end KSF -> D4-KSC hypothesis tree -> D5-KSC MAP experiment."""
from __future__ import annotations
import argparse, json, os, sys, time, traceback, multiprocessing as mp
from pathlib import Path
import numpy as np
os.environ.setdefault('OMP_NUM_THREADS','1'); os.environ.setdefault('OPENBLAS_NUM_THREADS','1'); os.environ.setdefault('MKL_NUM_THREADS','1')
ROOT=Path('/home/data/return/paper_exam/FreeReg')
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from experiments.freereg_coarsepose.eval_agreement_v2 import eval_ours_pair
from experiments.freereg_ksc import ksc_common as K
from experiments.freereg_swapview_3l.summarize_pilot import summarize_rows, invalid_metrics

def _one(args):
    row,d4_mode,token_mode=args
    pid=row['pair_id']; t0=time.time()
    try:
        sc,tc=K.load_pair_cache(row)
        if token_mode=='surfel':
            ts=K.extract_surfel_tokens(sc); tt=K.extract_surfel_tokens(tc)
        else:
            ts=K.extract_ksf_tokens(sc); tt=K.extract_ksf_tokens(tc)
        scorer=K.D5Scorer(ts,tt,sc,tc)
        if d4_mode=='pair':
            poses,d4meta=K.d4_pair_candidates(ts,tt,score_fn=scorer.point_loglik)
        else:
            poses,d4meta=K.d4_ksc_candidates(ts,tt,score_fn=scorer.point_loglik)
        scores=[scorer.score(T) for T in poses]
        finite=[i for i,s in enumerate(scores) if np.isfinite(s)]
        if finite:
            bi=finite[int(np.argmax([scores[i] for i in finite]))]
            T=poses[bi]; best=float(scores[bi]); err=None
        else:
            T=poses[0] if len(poses) else np.eye(4); best=float('-inf'); err='no_finite_candidate'
        Rs=np.asarray(row['source_pose'],float); Rt=np.asarray(row['target_pose'],float)
        T_gt=np.linalg.inv(Rs)@Rt  # cloud->image GT
        pcd=np.load(row['target_cloud']).astype(float)
        try:
            metrics=eval_ours_pair(T, T_gt, pcd)  # T is image->cloud (source cam -> target cam)
        except Exception:
            metrics=invalid_metrics()
        return dict(pair_id=pid, scene=row.get('scene'), error=err,
                    T=T.tolist(), selected_score=best,
                    candidates_n=int(len(poses)), d4=d4meta,
                    token_n_src=len(ts['C']), token_n_tgt=len(tt['C']),
                    metrics_offline=metrics, wall_s=time.time()-t0)
    except Exception:
        return dict(pair_id=pid, scene=row.get('scene'), error=traceback.format_exc(),
                    T=None, selected_score=None, candidates_n=0, d4={},
                    token_n_src=0, token_n_tgt=0,
                    metrics_offline=invalid_metrics(), wall_s=time.time()-t0)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--manifest', default='output/freereg_coarsepose/manifests/7scenes_test_matchable_overlap50.json')
    ap.add_argument('--out', required=True)
    ap.add_argument('--jobs', type=int, default=32)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--d4-mode', default='triple', choices=['triple','pair'])
    ap.add_argument('--token-mode', default='voxel', choices=['voxel','surfel'])
    a=ap.parse_args()
    man=json.load(open(ROOT/a.manifest))['pairs']
    if a.limit>0: man=man[:a.limit]
    out=[]; t0=time.time()
    with mp.get_context('spawn').Pool(min(a.jobs,max(1,len(man)))) as pool:
        for rec in pool.imap_unordered(_one, [(r,a.d4_mode,a.token_mode) for r in man]):
            out.append(rec)
            if len(out)%100==0 or len(out)==len(man): print(len(out),'/',len(man),flush=True)
    order={r['pair_id']:i for i,r in enumerate(man)}
    out.sort(key=lambda r: order.get(r['pair_id'],0))
    rows=[dict(pair_id=r['pair_id'], scene=r['scene'], error=r.get('error'),
               selected_metrics={'ksc':r['metrics_offline']}) for r in out]
    summary=summarize_rows(rows, expected_ids=[r['pair_id'] for r in man],
                           scene_by_id={r['pair_id']:r['scene'] for r in man},
                           baseline='ksc')
    m=summary['methods'].get('ksc',{})
    outp=ROOT/a.out; outp.parent.mkdir(parents=True,exist_ok=True)
    json.dump(dict(meta=dict(manifest=a.manifest, version='ksc_minimal_v6_20261223', d4_mode=a.d4_mode, token_mode=a.token_mode,
                             voxel=K.VOXEL,max_tokens=K.MAX_TOKENS,D4_beam=K.D4_BEAM,
                             n=len(out),wall_s=time.time()-t0,
                             note='minimal end-to-end KSC-TF feasibility; training-free; GT offline only'),
                   summary=m, rows=out),open(outp,'w'),indent=1)
    print('saved',outp,'wall',round(time.time()-t0,1))
    print('RR',m.get('RR'),'RRE',m.get('RRE_mean'),'RTE',m.get('RTE_mean'),'bad',m.get('bad_pose'),'n_err',summary.get('n_errors'))
if __name__=='__main__': main()
