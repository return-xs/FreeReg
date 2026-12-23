import json,sys,collections
from pathlib import Path
import numpy as np
sys.path.insert(0,'/home/data/return/paper_exam/FreeReg')
from experiments.freereg_rgbdv2.rgbdv2_binding import load_proposal_bundle,validate_selection_binding
from experiments.freereg_rgbdv2.rgbdv2_common import load_gt_manifest,T_gt_c2i,MANIFEST
from experiments.freereg_coarsepose.eval_agreement_v2 import eval_ours_pair
ROOT=Path('/home/data/return/paper_exam/FreeReg')
sel=json.load(open(ROOT/'output/freereg_rgbdv2/rgbdv2_selection_r0.json'))
meta=sel['meta']; pf=meta['proposal_files']
bundle=load_proposal_bundle(pf['anchor'],pf['d4'],{k:pf.get(k) for k in ('sp_raw','sp_filled','sp_point')},expected_ids={r['pair_id'] for r in sel['rows']},require_complete=True,manifest_sha=meta['inference_manifest_sha256'])
rows_by_id,Ts_by_pid=validate_selection_binding(sel,bundle,meta['inference_manifest_sha256'],require_complete=True,expected_ids={r['pair_id'] for r in sel['rows']})
man={r['pair_id']:r for r in load_gt_manifest(MANIFEST)}
variants={'base':[],'rot':['rot'],'d5':['d5'],'d5_rot':['d5','rot'],'nn':['nn'],'normal_term':['fill.normal_term']}
res={}
for vn,extras in variants.items():
 per=collections.defaultdict(lambda:[0,0,[],[],[]]); n=0
 for r in sel['rows']:
  pid=r['pair_id']; ch=r['channels']; pool=r['pool_unique_indices']
  s=np.asarray(ch['fill']['normal_dot'],float)+np.asarray(ch['raw']['normal_dot'],float)+np.asarray(ch['nn'],float)+np.asarray(ch['raw']['edge_cd'],float)
  for e in extras:
   s=s+(np.asarray(ch[e],float) if e in ('d5','rot','nn') else np.asarray(ch['fill'][e],float))
  bi=pool[int(np.argmax(s[pool]))]; T=Ts_by_pid[pid][bi]
  gt=man[pid]; Tgt=T_gt_c2i(gt); Q=np.load(gt['target_cloud']).astype(np.float64)
  m=eval_ours_pair(T,Tgt,Q); rr=float(m['RR']); rre=float(m['RRE']); rte=float(m['RTE']); sc=gt['scene']; d=per[sc]
  d[0]+=rr; d[1]+=1; d[2].append(rre); d[3].append(rte); d[4].append(1.0 if m.get('bad_pose',False) else 0.0); n+=1
 out=dict(n=n,n_scenes=len(per),RR=float(np.mean([v[0]/v[1] for v in per.values()])),RRE_mean=float(np.mean([np.mean(v[2]) for v in per.values()])),RTE_mean=float(np.mean([np.mean(v[3]) for v in per.values()])),bad_pose_total=int(sum(sum(v[4]) for v in per.values())))
 res[vn]=out; print(vn,round(out['RR'],4),round(out['RRE_mean'],3),round(out['RTE_mean'],4),out['bad_pose_total'],flush=True)
json.dump(res,open(ROOT/'output/freereg_ksc/single_energy_rgbdv2_variants.json','w'),indent=1)
