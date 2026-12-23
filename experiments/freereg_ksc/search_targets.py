import json,numpy as np,collections,itertools
D={}
for ds,evf,mtf in [('7s','output/freereg_d1d/multirep_evidence_7s_control.json','output/freereg_d1d/allrep_candidate_metrics_7s.json'),('sn','output/freereg_d1d/multirep_evidence_scannet.json','output/freereg_d1d/allrep_candidate_metrics_scannet.json')]:
 ev={r['pair_id']:r for r in json.load(open(evf))['rows']}; mt={r['pair_id']:r for r in json.load(open(mtf))['rows']}
 D[ds]=(ev,mt)
chans=['fill.normal_dot','d5','nn','rot','raw.normal_dot','fill.depth_corr','raw.depth_corr','raw.edge_cd']
def val(er,c):
 if c in er and not isinstance(er[c],dict): return np.asarray(er[c],float)
 a,b=c.split('.'); return np.asarray(er[a][b],float)
def z(x): 
 s=np.std(x); return (x-np.mean(x))/(s if s>1e-12 else 1)
def evalset(ds,cs):
 ev,mt=D[ds]; per=collections.defaultdict(lambda:[0,0,[],[],[]])
 for pid,er in ev.items():
  pool=er['pool_unique_indices']; m=mt[pid]
  score=sum(z(val(er,c)) for c in cs)
  bi=pool[int(np.argmax(score[pool]))]
  rr=float(m['RR'][bi]); rre=float(m['RRE'][bi]); rte=float(m['RTE'][bi]); d=per[m['scene']]
  d[0]+=rr; d[1]+=1; d[2].append(rre); d[3].append(rte); d[4].append(1.0 if (rre>=5 or rte>=.1 or rr<1) else 0.0)
 return np.mean([v[0]/v[1] for v in per.values()]),np.mean([np.mean(v[2]) for v in per.values()]),np.mean([np.mean(v[3]) for v in per.values()]),int(sum(sum(v[4]) for v in per.values()))
for n in range(1,5):
 for cs in itertools.combinations(chans,n):
  r7=evalset('7s',cs); rsn=evalset('sn',cs)
  if r7[0]>=.5165 and r7[1]<=7.65 and r7[2]<=.217:
   print('7PASS',cs, '7S',tuple(round(x,4) for x in r7),'SN',tuple(round(x,4) for x in rsn))
