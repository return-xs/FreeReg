import json,numpy as np,collections
for ds,evf,mtf in [('7s','output/freereg_d1d/multirep_evidence_7s_control.json','output/freereg_d1d/allrep_candidate_metrics_7s.json'),('sn','output/freereg_d1d/multirep_evidence_scannet.json','output/freereg_d1d/allrep_candidate_metrics_scannet.json')]:
 ev={r['pair_id']:r for r in json.load(open(evf))['rows']}
 mt={r['pair_id']:r for r in json.load(open(mtf))['rows']}
 chans=[]
 for p in ['fill','raw']:
  for k in ev[next(iter(ev))][p]: chans.append(f'{p}.{k}')
 for k in ['d5','rot','nn']: chans.append(k)
 res={}
 for c in chans:
  per=collections.defaultdict(lambda:[0,0,[],[],[]])
  for pid,er in ev.items():
   m=mt[pid]; pool=er['pool_unique_indices']
   if '.' in c:
    a,b=c.split('.'); vals=np.asarray(er[a][b],float)
   else: vals=np.asarray(er[c],float)
   # choose max for scores; edge_cd likely distance lower better? try max and min
   bi=pool[int(np.argmax(vals[pool]))]
   rr=float(m['RR'][bi]); rre=float(m['RRE'][bi]); rte=float(m['RTE'][bi]); sc=m['scene']
   d=per[sc]; d[0]+=rr; d[1]+=1; d[2].append(rre); d[3].append(rte); d[4].append(1.0 if (rre>=5 or rte>=.1 or rr<1) else 0.0)
  rr=np.mean([v[0]/v[1] for v in per.values()]); rre=np.mean([np.mean(v[2]) for v in per.values()]); rte=np.mean([np.mean(v[3]) for v in per.values()]); bad=int(sum(sum(v[4]) for v in per.values()))
  res[c]=(rr,rre,rte,bad)
 print('\n==',ds)
 for c,(rr,rre,rte,bad) in sorted(res.items(),key=lambda kv:-kv[1][0]):
  print(f'{c:25s} RR {rr:.4f} RRE {rre:.3f} RTE {rte:.4f} bad {bad}')
