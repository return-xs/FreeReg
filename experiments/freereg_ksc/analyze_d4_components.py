"""Component ablation for D4 candidate sources under single D5 fill.normal_dot (offline diagnostics)."""
import json, itertools, numpy as np
from pathlib import Path
ROOT=Path('/home/data/return/paper_exam/FreeReg')
E={r['pair_id']:r for r in json.load(open(ROOT/'output/freereg_d1d/multirep_evidence_7s_control.json'))['rows']}
M={r['pair_id']:r for r in json.load(open(ROOT/'output/freereg_d1d/allrep_candidate_metrics_7s.json'))['rows']}
def eval_keep(keep):
 rows=[]
 for pid,er in E.items():
  pool=er['pool_unique_indices']; srcs=er['sources']; sel=[i for i in pool if srcs[i] in keep]
  if not sel:
   rows.append((er['scene'],0,None,None,None,0,False)); continue
  vals=[(er['fill']['normal_dot'][i],i) for i in sel]; i=max(vals)[1]
  m=M[pid]; pos=m['candidate_ids'].index(er['candidate_ids'][i])
  # oracle over same subset from metrics cache
  orc=any(m['RR'][m['candidate_ids'].index(er['candidate_ids'][j])]==1 for j in sel)
  rows.append((er['scene'],int(m['RR'][pos]),m['RRE'][pos],m['RTE'][pos],m['RR'][pos],len(sel),orc))
 scenes=sorted(set(r[0] for r in rows))
 rr=float(np.mean([np.mean([r[1] for r in rows if r[0]==sc]) for sc in scenes]))
 orc=float(np.mean([r[6] for r in rows]))
 re=[r[2] for r in rows if r[2] is not None]; rt=[r[3] for r in rows if r[3] is not None]
 bad=sum(1 for r in rows if r[4] is None or (r[2] is not None and r[2]>=5) or (r[3] is not None and r[3]>=.1))
 return dict(n=len(rows),n_cand_mean=float(np.mean([r[5] for r in rows])),RR=rr,oracle_any_RR1=orc,
             RRE_mean=float(np.mean(re)) if re else None,RTE_mean=float(np.mean(rt)) if rt else None,bad_approx=bad)
sets={
 'anchor':{'anchor'},'d4':{'d4'},'sp_raw':{'sp_raw'},'sp_filled':{'sp_filled'},'sp_point':{'sp_point'},
 'anchor+d4':{'anchor','d4'},'SP_all':{'sp_raw','sp_filled','sp_point'},
 'd4+SP_raw':{'d4','sp_raw'},'d4+SP_all':{'d4','sp_raw','sp_filled','sp_point'},
 'anchor+d4+SP_raw':{'anchor','d4','sp_raw'},'anchor+d4+SP_all':{'anchor','d4','sp_raw','sp_filled','sp_point'},
 'all5':{'anchor','d4','sp_raw','sp_filled','sp_point'},
}
res={k:eval_keep(v) for k,v in sets.items()}
for k,v in res.items():
 print(f"{k:20s} n {v['n']} cand {v['n_cand_mean']:.1f} RR {v['RR']:.4f} oracle {v['oracle_any_RR1']:.3f} RRE {v['RRE_mean']:.2f} RTE {v['RTE_mean']:.3f} bad {v['bad_approx']}")
# per-pair oracle contributions D4 vs SP_all
d4o=set(); spo=set(); botho=set(); nei=set()
for pid,er in E.items():
 m=M[pid]; pool=er['pool_unique_indices']; srcs=er['sources']
 def has(keep): return any(m['RR'][m['candidate_ids'].index(er['candidate_ids'][i])]==1 for i in pool if srcs[i] in keep)
 a=has({'d4'}); b=has({'sp_raw','sp_filled','sp_point'})
 (d4o if a and not b else spo if b and not a else botho if a and b else nei).add(pid)
print('oracle contribution d4_only',len(d4o),'sp_only',len(spo),'both',len(botho),'neither',len(nei))
out=dict(meta=dict(n=len(E),objective='single raw fill.normal_dot argmax; metrics cache offline only; no GT in selection'),
         sets=res,oracle_contribution=dict(d4_only=len(d4o),sp_only=len(spo),both=len(botho),neither=len(nei)))
json.dump(out,open(ROOT/'output/freereg_ksc/d4_component_ablation_full2629.json','w'),indent=1)
print('saved output/freereg_ksc/d4_component_ablation_full2629.json')
