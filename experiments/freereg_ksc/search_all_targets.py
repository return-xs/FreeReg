import json,numpy as np,collections,itertools
# load data
D={}
for ds,evf,mtf in [('7s','output/freereg_d1d/multirep_evidence_7s_control.json','output/freereg_d1d/allrep_candidate_metrics_7s.json'),('sn','output/freereg_d1d/multirep_evidence_scannet.json','output/freereg_d1d/allrep_candidate_metrics_scannet.json')]:
 ev=json.load(open(evf))['rows']; mt={r['pair_id']:r for r in json.load(open(mtf))['rows']}; D[ds]=(ev,mt)
sel=json.load(open('output/freereg_rgbdv2/rgbdv2_selection_r0.json'))['rows']; rgm=json.load(open('output/freereg_ksc/rgbdv2_candidate_metrics_all.json'))
def get7(er,c):
 if c in ('d5','rot','nn'): return np.asarray(er[c],float)
 a,b=c.split('.'); return np.asarray(er[a][b],float)
def getrg(ch,c):
 if c in ('d5','rot','nn'): return np.asarray(ch[c],float)
 a,b=c.split('.'); return np.asarray(ch[a][b],float)
def z(x):
 s=np.std(x); return (x-np.mean(x))/(s if s>1e-12 else 1)
def evalds(ds,cs,usez):
 ev,mt=D[ds]; per=collections.defaultdict(lambda:[0,0,[],[],[]])
 for er in ev:
  m=mt[er['pair_id']]; pool=er['pool_unique_indices']
  s=sum((z(get7(er,c)) if usez else get7(er,c)) for c in cs)
  bi=pool[int(np.argmax(s[pool]))]; rr=m['RR'][bi]; rre=m['RRE'][bi]; rte=m['RTE'][bi]; d=per[m['scene']]
  d[0]+=rr; d[1]+=1; d[2].append(rre); d[3].append(rte); d[4].append(1.0 if (rre>=5 or rte>=.1 or rr<1) else 0)
 return (np.mean([v[0]/v[1] for v in per.values()]),np.mean([np.mean(v[2]) for v in per.values()]),np.mean([np.mean(v[3]) for v in per.values()]),int(sum(sum(v[4]) for v in per.values())))
def evalrg(cs,usez):
 per=collections.defaultdict(lambda:[0,0,[],[],[]])
 for r in sel:
  ch=r['channels']; pool=r['pool_unique_indices']; pid=r['pair_id']
  s=sum((z(getrg(ch,c)) if usez else getrg(ch,c)) for c in cs)
  bi=pool[int(np.argmax(s[pool]))]; rr,rre,rte,bad=rgm[pid][bi]; d=per[r['scene']]
  d[0]+=rr; d[1]+=1; d[2].append(rre); d[3].append(rte); d[4].append(bad)
 return (np.mean([v[0]/v[1] for v in per.values()]),np.mean([np.mean(v[2]) for v in per.values()]),np.mean([np.mean(v[3]) for v in per.values()]),int(sum(sum(v[4]) for v in per.values())))
ch=['fill.normal_dot','raw.normal_dot','raw.edge_cd','fill.edge_cd','nn','d5','rot']
out=[]
for usez in [False,True]:
 for k in range(1,6):
  for cs in itertools.combinations(ch,k):
   r7=evalds('7s',cs,usez); rsn=evalds('sn',cs,usez)
   # print strong only
   if r7[0]>=.5165 and r7[1]<=7.66 and r7[2]<=.218 and rsn[0]>=.70 and rsn[1]<=6.0:
    rg=evalrg(cs,usez)
    score=rg[0]-0.05*max(0,rg[1]-5.42)-0.5*max(0,rg[2]-.1548)
    out.append((score,usez,cs,r7,rsn,rg))
out.sort(reverse=True)
for score,usez,cs,r7,rsn,rg in out[:25]:
 print('z' if usez else 'raw',cs,'7',tuple(round(x,4) for x in r7),'SN',tuple(round(x,4) for x in rsn),'RG',tuple(round(x,4) for x in rg))
