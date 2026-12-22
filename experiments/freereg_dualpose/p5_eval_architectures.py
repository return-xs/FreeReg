"""P5 architecture comparison on fixed 90 pairs (B0/B1; 7S28 + SN62)."""
from __future__ import annotations
import json, sys
from pathlib import Path
from collections import defaultdict
import numpy as np
ROOT = Path('/home/data/return/paper_exam/FreeReg'); sys.path.insert(0, str(ROOT))
OUT = ROOT / 'output/freereg_dualpose'
D = json.load(open(OUT / 'p5_candidates.json'))
rows = D['rows']

def rowmap():
    return [r for r in rows if not r.get('error')]

def pick(cands, branches=None, ranks=None, use_energy=True):
    pool = []
    for c in cands:
        if branches is not None and c['branch'] not in branches:
            continue
        if ranks is not None and c['rank'] not in ranks:
            continue
        pool.append(c)
    if not pool:
        return None
    if use_energy:
        finite = [c for c in pool if c.get('verify_energy') is not None and np.isfinite(c['verify_energy'])]
        if finite:
            return min(finite, key=lambda c: (c['verify_energy'], {'A':0,'B':1,'C':2,'F':3}[c['branch']], c['rank']))
        # fixed fallback: saved A if present and valid else None
        for c in pool:
            if c['branch'] == 'A':
                return c
        return min(pool, key=lambda c: ({'A':0,'B':1,'C':2,'F':3}[c['branch']], c['rank']))
    return min(pool, key=lambda c: ({'A':0,'B':1,'C':2,'F':3}[c['branch']], c['rank']))

def oracle(rows, branches=None, ranks=None):
    out = []
    for r in rows:
        pool = [c for c in r['candidates'] if (branches is None or c['branch'] in branches) and (ranks is None or c['rank'] in ranks)]
        rr = max([c['metrics']['RR'] for c in pool], default=0)
        # oracle pose choose candidate with RR1 if any else first valid
        good = [c for c in pool if c['metrics']['RR'] == 1]
        c = good[0] if good else (pool[0] if pool else None)
        out.append(c)
    return out

def summarize(rows_sel, per_rank_rows, label):
    """rows_sel: selected candidate metrics for each pair; per_rank_rows: [{ds,block,scene,metrics}]"""
    by_ds = defaultdict(list)
    for r, c in zip(per_rank_rows, rows_sel):
        ds = r['dataset']
        met = c['metrics'] if c is not None else dict(RR=0, RRE=None, RTE=None, bad_pose=True, pose_valid=False)
        by_ds[ds].append((r, met))
    out = {}
    for ds, items in by_ds.items():
        scenes = sorted({r['scene'] for r, _ in items})
        def scene_macro(fn):
            vals = []
            for sc in scenes:
                vv = [fn(r, m) for r, m in items if r['scene'] == sc]
                vals.append(float(np.mean(vv)))
            return float(np.mean(vals))
        def scene_med(fn):
            vals = []
            for sc in scenes:
                vv = [fn(r, m) for r, m in items if r['scene'] == sc and fn(r, m) is not None]
                if vv: vals.append(float(np.median(vv)))
            return float(np.mean(vals)) if vals else None
        n = len(items)
        out[ds] = dict(
            n=n,
            RR_micro=float(np.mean([m['RR'] for _, m in items])),
            RR_scene_macro=scene_macro(lambda r, m: m['RR']),
            bad_rate_micro=float(np.mean([m['bad_pose'] for _, m in items])),
            bad_rate_scene_macro=scene_macro(lambda r, m: bool(m['bad_pose'])),
            bad_total=int(sum(bool(m['bad_pose']) for _, m in items)),
            invalid=int(sum(not bool(m['pose_valid']) for _, m in items)),
            RRE_mean_scene_macro=scene_macro(lambda r, m: m['RRE'] if (m['pose_valid'] and m['RRE'] is not None) else 0.0) if any(m['pose_valid'] for _,m in items) else None,
            RRE_median_scene_macro=scene_med(lambda r, m: m['RRE'] if (m['pose_valid'] and m['RRE'] is not None) else None),
            RTE_mean_scene_macro=scene_macro(lambda r, m: m['RTE'] if (m['pose_valid'] and m['RTE'] is not None) else 0.0) if any(m['pose_valid'] for _,m in items) else None,
            RTE_median_scene_macro=scene_med(lambda r, m: m['RTE'] if (m['pose_valid'] and m['RTE'] is not None) else None),
        )
        # block breakdown
        for blk in ('B0', 'B1'):
            sub = [(r, m) for r, m in items if r['block'] == blk]
            if sub:
                scenes_b = sorted({r['scene'] for r, _ in sub})
                rr_blk = float(np.mean([np.mean([m['RR'] for r,m in sub if r['scene']==sc]) for sc in scenes_b]))
                out[ds][f'RR_scene_macro_{blk}'] = rr_blk
                out[ds][f'n_{blk}'] = len(sub)
    print('\n===', label, '===')
    for ds, v in out.items():
        print(ds, {k: (round(x, 4) if isinstance(x, float) else x) for k, x in v.items()})
    return out

def main():
    rs = rowmap()
    print('n rows', len(rs), 'errs', len(rows) - len(rs))
    # branch selections
    def select_rule(fn):
        sel = []
        for r in rs:
            c = fn(r['candidates'])
            sel.append(c)
        return sel
    specs = {
        'A_only': lambda cs: pick(cs, branches={'A'}),
        'B_top1': lambda cs: pick(cs, branches={'B'}, ranks={0}),
        'C_top1': lambda cs: pick(cs, branches={'C'}, ranks={0}),
        'F_top1': lambda cs: pick(cs, branches={'F'}, ranks={0}),
        'B_verify_top3': lambda cs: pick(cs, branches={'B'}, ranks={0,1,2}),
        'C_verify_top3': lambda cs: pick(cs, branches={'C'}, ranks={0,1,2}),
        'BC_verify': lambda cs: pick(cs, branches={'B','C'}, ranks={0,1,2}),
        'A_B_C_verify': lambda cs: pick(cs, branches={'A','B','C'}, ranks={0,1,2}),
        'A_B_C_F_verify': lambda cs: pick(cs, branches={'A','B','C','F'}, ranks={0,1,2}),
    }
    results = {}
    for name, fn in specs.items():
        sels = select_rule(fn)
        results[name] = summarize(sels, rs, name)
    for name, branches, ranks in [('oracle_B_C', {'B','C'}, {0,1,2}), ('oracle_A_B_C', {'A','B','C'}, {0,1,2}),
                                  ('oracle_A_B_C_F', {'A','B','C','F'}, {0,1,2}), ('oracle_BC_top1', {'B','C'}, {0})]:
        sels = oracle(rs, branches, ranks)
        results[name] = summarize(sels, rs, name)
    # IR/FMR diagnostics
    for ds in ('7scenes','scannet'):
        sub=[r for r in rs if r['dataset']==ds]
        for br in ('B','C'):
            vals=[]
            for r in sub:
                cd=r.get('corr_diag',{}).get(br)
                if cd: vals.append(cd)
            if vals:
                print('corr', ds, br, 'IR micro', round(float(np.mean([v['IR'] for v in vals])),4),
                      'FMR micro', round(float(np.mean([v['FMR'] for v in vals])),4),
                      'IR_scene_macro?', 'n_ir_mean', round(float(np.mean([v['num_corr_ir'] for v in vals])),1))
    json.dump(results, open(OUT/'p5_architecture_results.json','w'), indent=1)

if __name__ == '__main__':
    main()
