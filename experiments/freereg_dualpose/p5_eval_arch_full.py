"""Full architecture comparison incl. correspondence-refined children and raw baseline."""
from __future__ import annotations
import json, sys
from pathlib import Path
from collections import defaultdict
import numpy as np
ROOT=Path('/home/data/return/paper_exam/FreeReg'); sys.path.insert(0,str(ROOT))
from experiments.freereg_dualpose.p5_common import COMPARE, get_pairs90, OUT
C=json.load(open(OUT/'p5_candidates.json'))['rows']
CH=json.load(open(OUT/'p5_children.json'))['rows']
chmap={(r['dataset'],r['pair_id']):r for r in CH}
for r in C:
    ch=chmap.get((r['dataset'],r['pair_id']))
    r['children']=ch['children'] if ch else []

def get_cands(r, are_children=False):
    return r['children'] if are_children else r['candidates']

def pick(r, branches=None, ranks=None, include_children=False):
    pool=[]
    for c in r['candidates']:
        if branches is not None and c['branch'] not in branches: continue
        if ranks is not None and c['rank'] not in ranks: continue
        pool.append(('parent',c))
    if include_children:
        for c in r.get('children',[]):
            if branches is not None and c.get('parent','')[0] not in branches: continue
            if ranks is not None and c['rank'] not in ranks: continue
            pool.append(('child',c))
    if not pool: return None
    finite=[(k,c) for k,c in pool if c.get('verify_energy') is not None and np.isfinite(c['verify_energy'])]
    if finite:
        order={'A':0,'B':1,'C':2,'F':3,'A0_corr':0,'B0_corr':1,'C0_corr':2,'F0_corr':3}
        return min(finite,key=lambda kc:(kc[1]['verify_energy'],order.get(kc[1]['branch'],9),kc[1].get('rank',0)))[1]
    for k,c in pool:
        if c['branch']=='A': return c
    return pool[0][1]

def oracle_pick(r,branches=None,ranks=None,include_children=False):
    pool=[]
    for c in r['candidates']:
        if branches is not None and c['branch'] not in branches: continue
        if ranks is not None and c['rank'] not in ranks: continue
        pool.append(c)
    if include_children:
        for c in r.get('children',[]):
            if branches is not None and c.get('parent','')[0] not in branches: continue
            pool.append(c)
    if not pool: return None
    good=[c for c in pool if c['metrics']['RR']==1]
    return good[0] if good else pool[0]

def summarize(rows, sel_fn, label):
    out={}
    for ds in ('7scenes','scannet'):
        sub=[r for r in rows if r['dataset']==ds]
        sels=[sel_fn(r) for r in sub]
        scenes=sorted({r['scene'] for r in sub})
        metrics=[(r, s['metrics'] if s is not None else dict(RR=0,RRE=None,RTE=None,bad_pose=True,pose_valid=False)) for r,s in zip(sub,sels)]
        def sm(vals): return float(np.mean(vals)) if vals else None
        def macro(fn):
            return float(np.mean([np.mean([fn(r,m) for r,m in metrics if r['scene']==sc]) for sc in scenes]))
        def macro_pose(fn):
            vv=[]
            for sc in scenes:
                q=[fn(r,m) for r,m in metrics if r['scene']==sc and m.get('pose_valid') and fn(r,m) is not None]
                if q: vv.append(np.mean(q))
            return float(np.mean(vv)) if vv else None
        def med_macro(fn):
            vv=[]
            for sc in scenes:
                q=[fn(r,m) for r,m in metrics if r['scene']==sc and fn(r,m) is not None]
                if q: vv.append(np.median(q))
            return float(np.mean(vv)) if vv else None
        d=dict(n=len(sub),RR_micro=sm([m['RR'] for _,m in metrics]), RR_macro=macro(lambda r,m:m['RR']),
               bad_rate=macro(lambda r,m:bool(m['bad_pose'])), bad_total=int(sum(bool(m['bad_pose']) for _,m in metrics)),
               invalid=int(sum(not bool(m['pose_valid']) for _,m in metrics)),
               RRE_mean_macro=macro_pose(lambda r,m:(m['RRE'] if (m['pose_valid'] and m['RRE'] is not None) else None)),
               RRE_med_macro=med_macro(lambda r,m:(m['RRE'] if (m['pose_valid'] and m['RRE'] is not None) else None)),
               RTE_mean_macro=macro_pose(lambda r,m:(m['RTE'] if (m['pose_valid'] and m['RTE'] is not None) else None)),
               RTE_med_macro=med_macro(lambda r,m:(m['RTE'] if (m['pose_valid'] and m['RTE'] is not None) else None)))
        for blk in ('B0','B1'):
            mb=[(r,m) for r,m in metrics if r['block']==blk]
            scb=sorted({r['scene'] for r,m in items}) if False else sorted({r['scene'] for r,m in mb})
            d[f'RR_macro_{blk}']=float(np.mean([np.mean([m['RR'] for r,m in mb if r['scene']==sc]) for sc in scb])) if mb else None
        out[ds]=d
    # print compact
    print('\n===',label,'===')
    for ds,d in out.items():
        print(ds,{k:(round(v,4) if isinstance(v,float) else v) for k,v in d.items()})
    return out

def main():
    rows=list(C)
    # load raw baseline from compare
    raw_rows={}
    for ds in ('7scenes','scannet'):
        cm={r['pair_id']:r for r in json.load(open(COMPARE[ds]))['pairs']}
        for r in rows:
            if r['dataset']==ds:
                rr=cm[r['pair_id']]['raw']
                raw_rows[(ds,r['pair_id'])]=rr
    # attach raw candidate
    # raw metrics eval in compare use raw dict; use direct metrics
    def raw_summary(label='raw'):
        for ds in ('7scenes','scannet'):
            sub=[r for r in rows if r['dataset']==ds]
            metas=[]
            for r in sub:
                m=raw_rows[(ds,r['pair_id'])]
                metas.append((r,dict(RR=int(m.get('RR',0)),RRE=m.get('RRE'),RTE=m.get('RTE'),bad_pose=bool(m.get('bad_pose',True)),pose_valid=bool(m.get('pose_valid',False)))))
            scenes=sorted({r['scene'] for r in sub})
            def macro(fn): return float(np.mean([np.mean([fn(r,m) for r,m in metas if r['scene']==sc]) for sc in scenes]))
            def macrop(fn):
                vv=[]
                for sc in scenes:
                    q=[fn(r,m) for r,m in metas if r['scene']==sc and m.get('pose_valid') and fn(r,m) is not None]
                    if q: vv.append(np.mean(q))
                return float(np.mean(vv)) if vv else None
            def medm(fn):
                vv=[]
                for sc in scenes:
                    q=[fn(r,m) for r,m in metas if r['scene']==sc and fn(r,m) is not None]
                    if q: vv.append(np.median(q))
                return float(np.mean(vv)) if vv else None
            d=dict(n=len(sub),RR_micro=float(np.mean([m['RR'] for r,m in metas])),RR_macro=macro(lambda r,m:m['RR']),bad_rate=macro(lambda r,m:bool(m['bad_pose'])),bad_total=int(sum(bool(m['bad_pose']) for r,m in metas)),invalid=int(sum(not bool(m['pose_valid']) for r,m in metas)),RRE_mean_macro=macrop(lambda r,m:m['RRE'] if (m.get('pose_valid') and m['RRE'] is not None) else None),RRE_med_macro=medm(lambda r,m:m['RRE'] if (m.get('pose_valid') and m['RRE'] is not None) else None),RTE_mean_macro=macrop(lambda r,m:m['RTE'] if (m.get('pose_valid') and m['RTE'] is not None) else None),RTE_med_macro=medm(lambda r,m:m['RTE'] if (m.get('pose_valid') and m['RTE'] is not None) else None))
            for blk in ('B0','B1'):
                mb=[(r,m) for r,m in metas if r['block']==blk]; scb=sorted({r['scene'] for r,m in mb})
                d[f'RR_macro_{blk}']=float(np.mean([np.mean([m['RR'] for r,m in mb if r['scene']==sc]) for sc in scb])) if mb else None
            print('raw',ds,{k:(round(v,4) if isinstance(v,float) else v) for k,v in d.items()})
    raw_summary()
    specs=[
        ('A_only',lambda r:pick(r,branches={'A'})),
        ('B_top1',lambda r:pick(r,branches={'B'},ranks={0})),
        ('C_top1',lambda r:pick(r,branches={'C'},ranks={0})),
        ('F_top1',lambda r:pick(r,branches={'F'},ranks={0})),
        ('ABC_verify_top1',lambda r:pick(r,branches={'A','B','C'},ranks={0})),
        ('BC_verify_top3',lambda r:pick(r,branches={'B','C'},ranks={0,1,2})),
        ('ABC_verify_top3',lambda r:pick(r,branches={'A','B','C'},ranks={0,1,2})),
        ('ABCF_verify_top3',lambda r:pick(r,branches={'A','B','C','F'},ranks={0,1,2})),
        ('ABC_verify_plus_corr_children',lambda r:pick(r,branches={'A','B','C'},ranks={0,1,2},include_children=True)),
        ('ABCF_verify_plus_corr_children',lambda r:pick(r,branches={'A','B','C','F'},ranks={0,1,2},include_children=True)),
        ('corr_children_only',lambda r:pick(r,branches={'A','B','C','F'},ranks={0},include_children=True) if False else None),
    ]
    # children-only fixed selector
    def pick_children_only(r):
        pool=[c for c in r['children']]
        if not pool: return None
        finite=[c for c in pool if c.get('verify_energy') is not None and np.isfinite(c['verify_energy'])]
        return min(finite,key=lambda c:(c['verify_energy'],c['branch'])) if finite else pool[0]
    specs[-1]=('corr_children_only_verify',pick_children_only)
    # oracle
    specs += [
        ('oracle_ABC_top3',lambda r:oracle_pick(r,branches={'A','B','C'},ranks={0,1,2})),
        ('oracle_ABCF_top3',lambda r:oracle_pick(r,branches={'A','B','C','F'},ranks={0,1,2})),
        ('oracle_ABC_children',lambda r:oracle_pick(r,branches={'A','B','C'},ranks={0,1,2},include_children=True)),
    ]
    out={}
    for name,fn in specs:
        out[name]=summarize(rows,fn,name)
    # child individual metrics & verify selection component stats
    json.dump(out,open(OUT/'p5_architecture_full.json','w'),indent=1)
    # counts of selected branch for key architectures per dataset
    for name,fn in [('ABC_verify_top3',lambda r:pick(r,branches={'A','B','C'},ranks={0,1,2})),
                    ('ABCF_verify_top3',lambda r:pick(r,branches={'A','B','C','F'},ranks={0,1,2})),
                    ('ABC_verify_plus_corr_children',lambda r:pick(r,branches={'A','B','C'},ranks={0,1,2},include_children=True))]:
        print('\nsel counts',name)
        for ds in ('7scenes','scannet'):
            sub=[r for r in rows if r['dataset']==ds]
            from collections import Counter
            cnt=Counter((fn(r)['branch'] if fn(r) else None) for r in sub)
            print(ds,dict(cnt))

if __name__=='__main__': main()
