"""Evaluation-design audit: trivial identity pose vs official RR threshold.

No method code; reads GT to characterize the cached dev pairs.
"""
import json, pickle, sys
from pathlib import Path
import numpy as np
ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_creasepnp import common as C

data = pickle.load(open(ROOT/'output/matchanything/strict_holdout_cache_roma.pkl','rb'))['scannet']
I = np.eye(4)
rows = []
for i, e in enumerate(data):
    T = np.asarray(e['gt'], float)
    rre, rte = C.pose_err(T, I)
    ang = float(np.degrees(np.arccos(np.clip((np.trace(T[:3,:3])-1)/2, -1, 1))))
    tn = float(np.linalg.norm(T[:3, 3]))
    rows.append(dict(pair=i, name=e['pair'], gt_rot=ang, gt_trans=tn,
                     id_rre=rre, id_rte=rte,
                     id_RR_official=bool(rre < 20 and rte < 0.5),
                     id_RR_strict=bool(rre < 5 and rte < 0.2)))
out = dict(n=len(rows), identity_RR_official=sum(r['id_RR_official'] for r in rows),
           identity_RR_strict=sum(r['id_RR_strict'] for r in rows), rows=rows)
json.dump(out, open(ROOT/'output/freereg_edgecorner/identity_baseline.json','w'), indent=1)
print('identity official RR', out['identity_RR_official'], '/', out['n'],
      'strict', out['identity_RR_strict'], '/', out['n'])
print('dev 1-8 identity official RR',
      sum(r['id_RR_official'] for r in rows[1:9]), '/ 8')
