"""Benchmark/sanity check: fast source-only score vs full swapview_scores on one pair."""
import json, sys, time
from pathlib import Path
import numpy as np
ROOT=Path('/home/data/return/paper_exam/FreeReg'); sys.path.insert(0,str(ROOT))
from experiments.freereg_swapview.swapview_common import (load_manifest, paths, get_K, source_cloud_from_depth,
    native_source_field, rendered_field, swapview_scores, source_view_score)

def main():
    cj=json.load(open(ROOT/'output/freereg_swapview/tf_candidates_ind56.json'))
    r=next(x for x in cj['rows'] if not x.get('error'))
    pid=r['pair_id']; row=load_manifest('7scenes')[pid]; K=get_K('7scenes',row); pp=paths('7scenes',row)
    Ds=np.load(pp['source_da3']).astype(np.float32); Q=np.load(pp['target_cloud']).astype(np.float64); H,W=Ds.shape
    E_s,info_s=native_source_field(Ds,K); E_t,info_t=rendered_field(Q,K,H,W)
    fast_t=0; full_t=0; diffs=[]
    for c in r['candidates'][:5]:
        T=np.asarray(c['T'],float)
        t0=time.time(); fs=source_view_score(T,Q,E_s,info_s,K,H,W); t1=time.time()
        full=swapview_scores(T,source_cloud_from_depth(Ds,K),Q,E_s,info_s,E_t,info_t,K,K,H,W); t2=time.time()
        fast_t+=t1-t0; full_t+=t2-t1
        diffs.append(abs(fs['source_centered_dice']-full['source']['centered_dice']))
    print('pair',pid,'n',5,'fast_mean_s',round(fast_t/5,4),'full_mean_s',round(full_t/5,4),'ratio',round(full_t/fast_t,2),'max_diff',max(diffs))
    json.dump(dict(pair=pid,n=5,fast_mean_s=fast_t/5,full_mean_s=full_t/5,max_diff=max(diffs)),
              open(ROOT/'output/freereg_swapview/bench_fast_source.json','w'),indent=1)
if __name__=='__main__': main()
