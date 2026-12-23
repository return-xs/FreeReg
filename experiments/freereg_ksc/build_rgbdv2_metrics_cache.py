import json,sys,multiprocessing as mp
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
def one(args):
 r,gt=args; pid=r['pair_id']; T=Ts_by_pid[pid][0]; Tgt=T_gt_c2i(gt); Q=np.load(gt['target_cloud']).astype(np.float64)
 out=[]
 for T in Ts_by_pid[pid]:
  m=eval_ours_pair(T,Tgt,Q); out.append([float(m['RR']),float(m['RRE']),float(m['RTE']),1.0 if m.get('bad_pose',False) else 0.0])
 return pid,out
if __name__=='__main__':
 tasks=[(r,man[r['pair_id']]) for r in sel['rows']]
 with mp.get_context('fork').Pool(48) as p: res=dict(p.map(one,tasks))
 json.dump(res,open(ROOT/'output/freereg_ksc/rgbdv2_candidate_metrics_all.json','w'))
 print('ok',len(res))
