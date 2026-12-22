"""Summarize fixed continuous D5+source fusion on three fixed diagnostic samples."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
from scipy import stats
ROOT=Path('/home/data/return/paper_exam/FreeReg')

files=[('dev56','swapview_rerank_ind56.json'),('confirm56','swapview_rerank_confirm56.json'),('confirm2_50','swapview_rerank_confirm2.json')]

def pick_f1(r, lam=3.0):
    cs=r['candidates']
    src=np.array([c['swap']['source']['centered_dice'] for c in cs],float)
    d5=np.array([c['d5_score'] for c in cs],float)
    zs=(src-src.mean())/(src.std()+1e-12)
    zd=(d5-d5.mean())/(d5.std()+1e-12)
    return cs[int(np.argmax(zs+lam*zd))]

def summarize():
    out={}
    totals={'RR':[], 'bad':0, 'W':0, 'L':0, 'RRE':[], 'RTE':[]}
    base_tot={'RR':[], 'bad':0, 'RRE':[], 'RTE':[]}
    for nm,fn in files:
        rows=json.load(open(ROOT/'output/freereg_swapview'/fn))['rows']
        rrs=[]; bads=0; wins=0; losses=0; rres=[]; rtes=[]; base_rr=[]; base_bad=0; base_rre=[]; base_rte=[]
        for r in rows:
            c=pick_f1(r); b=max(r['candidates'],key=lambda x:x['d5_score'])
            rrs.append(c['metrics']['RR']); bads+=c['metrics']['bad_pose']; rres.append(c['metrics']['RRE']); rtes.append(c['metrics']['RTE'])
            base_rr.append(b['metrics']['RR']); base_bad+=b['metrics']['bad_pose']; base_rre.append(b['metrics']['RRE']); base_rte.append(b['metrics']['RTE'])
            wins+=int(c['metrics']['RR']==1 and b['metrics']['RR']==0); losses+=int(c['metrics']['RR']==0 and b['metrics']['RR']==1)
        out[nm]=dict(n=len(rows), f1_RR=float(np.mean(rrs)), d5_RR=float(np.mean(base_rr)),
                     f1_bad=int(bads), d5_bad=int(base_bad), W=int(wins), L=int(losses),
                     f1_RRE=float(np.mean(rres)), d5_RRE=float(np.mean(base_rre)),
                     f1_RTE=float(np.mean(rtes)), d5_RTE=float(np.mean(base_rte)))
        totals['RR']+=rrs; totals['bad']+=bads; totals['W']+=wins; totals['L']+=losses; totals['RRE']+=rres; totals['RTE']+=rtes
        base_tot['RR']+=base_rr; base_tot['bad']+=base_bad; base_tot['RRE']+=base_rre; base_tot['RTE']+=base_rte
    n=len(totals['RR']); W=totals['W']; L=totals['L']
    # exact McNemar for discordant wins/losses (2-sided binomial)
    p_mcnemar=float(stats.binomtest(W,W+L,0.5).pvalue) if W+L>0 else 1.0
    out['combined']=dict(n=n, f1_RR=float(np.mean(totals['RR'])), d5_RR=float(np.mean(base_tot['RR'])),
                         f1_bad=int(totals['bad']), d5_bad=int(base_tot['bad']), W=int(W), L=int(L),
                         f1_RRE=float(np.mean(totals['RRE'])), d5_RRE=float(np.mean(base_tot['RRE'])),
                         f1_RTE=float(np.mean(totals['RTE'])), d5_RTE=float(np.mean(base_tot['RTE'])),
                         mcnemar_p_two_sided=p_mcnemar)
    outp=ROOT/'output/freereg_swapview/selector_fusion_summary.json'
    json.dump(out,open(outp,'w'),indent=1)
    print(json.dumps(out,indent=1))

if __name__=='__main__': summarize()
