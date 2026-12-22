"""Scene-macro summary + within-pair shuffled-source control for F1 fusion."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from scipy import stats
ROOT=Path('/home/data/return/paper_exam/FreeReg')
files=[('dev56','swapview_rerank_ind56.json'),('confirm56','swapview_rerank_confirm56.json'),('confirm2_50','swapview_rerank_confirm2.json')]

def pick(r, mode='f1', lam=3.0, seed=0):
    cs=r['candidates']; src=np.array([c['swap']['source']['centered_dice'] for c in cs],float); d5=np.array([c['d5_score'] for c in cs],float)
    if mode=='shuffle':
        rng=np.random.RandomState(seed+1009*int(r.get('pair_idx',0))); rng.shuffle(src)
    zs=(src-src.mean())/(src.std()+1e-12); zd=(d5-d5.mean())/(d5.std()+1e-12)
    return cs[int(np.argmax(zs+lam*zd))]

def macro(rows, getc):
    scenes=sorted({r['scene'] for r in rows})
    def vals(sc, fn):
        return np.array([fn(getc(r)['metrics']) for r in rows if r['scene']==sc],float)
    def meanm(fn):
        return float(np.mean([np.mean(vals(sc,fn)) for sc in scenes]))
    def medm(fn):
        return float(np.mean([np.median(vals(sc,fn)) for sc in scenes]))
    def bad(sc,getc): return float(np.mean([bool(getc(r)['metrics']['bad_pose']) for r in rows if r['scene']==sc]))
    return dict(n=len(rows), n_scenes=len(scenes),
                RR_macro=meanm(lambda m:m['RR']),
                bad_macro=float(np.mean([bad(sc,getc) for sc in scenes])),
                bad_total=int(sum(bool(getc(r)['metrics']['bad_pose']) for r in rows)),
                RRE_mean_macro=meanm(lambda m:m['RRE']),
                RRE_med_macro=medm(lambda m:m['RRE']),
                RTE_mean_macro=meanm(lambda m:m['RTE']),
                RTE_med_macro=medm(lambda m:m['RTE']))

def main():
    out={}; allrows=[]
    for nm,fn in files:
        rows=json.load(open(ROOT/'output/freereg_swapview'/fn))['rows']
        for i,r in enumerate(rows): r['pair_idx']=i
        allrows += [(nm,r) for r in rows]
        d5=lambda r: max(r['candidates'],key=lambda c:c['d5_score'])
        f1=lambda r: pick(r,'f1')
        a=macro(rows,f1); b=macro(rows,d5)
        W=sum(1 for r in rows if f1(r)['metrics']['RR']==1 and d5(r)['metrics']['RR']==0)
        L=sum(1 for r in rows if f1(r)['metrics']['RR']==0 and d5(r)['metrics']['RR']==1)
        out[nm]=dict(d5=b,f1=a,W=W,L=L)
        print(nm,'D5 macro RR',round(b['RR_macro'],4),'bad',b['bad_macro'],'F1 macro RR',round(a['RR_macro'],4),'bad',a['bad_macro'],'W/L',W,L,
              'RRE med macro',round(b['RRE_med_macro'],3),'->',round(a['RRE_med_macro'],3))
    # combined macro across all scenes (same scene names may repeat across samples; equal per sc within sample? use scene-level macro over all rows grouped by scene, weighting each scene average over all rows)
    all_rows=[r for _,r in allrows]
    d5f=lambda r: max(r['candidates'],key=lambda c:c['d5_score']); f1f=lambda r: pick(r,'f1')
    comb_d5=macro(all_rows,d5f); comb_f1=macro(all_rows,f1f)
    out['combined']=dict(d5=comb_d5,f1=comb_f1)
    print('combined D5 macro',round(comb_d5['RR_macro'],4),'F1 macro',round(comb_f1['RR_macro'],4),
          'RRE',round(comb_d5['RRE_mean_macro'],3),'->',round(comb_f1['RRE_mean_macro'],3),
          'RTE',round(comb_d5['RTE_mean_macro'],4),'->',round(comb_f1['RTE_mean_macro'],4),'bad',comb_d5['bad_total'],comb_f1['bad_total'])
    # shuffled-source control seeds
    shuf=[]
    for seed in range(8):
        rr=[];bad=0;W=0;L=0
        for (nm,r) in allrows:
            c=pick(r,'shuffle',seed=seed); b=d5f(r)
            rr.append(c['metrics']['RR']); bad+=c['metrics']['bad_pose']
            W+=int(c['metrics']['RR']==1 and b['metrics']['RR']==0); L+=int(c['metrics']['RR']==0 and b['metrics']['RR']==1)
        shuf.append(dict(seed=seed, RR=float(np.mean(rr)), bad=int(bad), W=int(W), L=int(L)))
    print('shuffle control per seed RR', [round(x['RR'],3) for x in shuf], 'W/L', [(x['W'],x['L']) for x in shuf])
    out['shuffled_source_control']=shuf
    json.dump(out,open(ROOT/'output/freereg_swapview/selector_fusion_macro_controls.json','w'),indent=1)

if __name__=='__main__': main()
