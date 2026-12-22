"""Build independent AGENTS v2 baseline protocol reference on 7Scenes val322."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_swapview.swapview_common import T_gt_s2t
from experiments.freereg_coarsepose.eval_agreement_v2 import eval_ours_pair
MAN = ROOT / 'output/freereg_coarsepose/manifests/7scenes_val_subset300_overlap50.json'
ANC = ROOT / 'output/freereg_swapview/d1a_val_confirm/anchor_tf_global_v2_val.json'
OUT = ROOT / 'output/freereg_swapview/d1a_val_confirm/compare_val_overlap50_agreement_v2_anchor.json'
man = json.load(open(MAN))['pairs']
anc = {r['pair_id']: r for r in json.load(open(ANC))['records']}
rows = []
for p in man:
    pid = p['pair_id']
    r = anc.get(pid)
    if r is None or r.get('error') or r.get('T') is None:
        raise ValueError('missing/error anchor ' + pid)
    Q = np.load(p['target_cloud']).astype(np.float64)
    T_c2i = np.linalg.inv(T_gt_s2t(p))
    m = eval_ours_pair(np.asarray(r['T'], float), T_c2i, Q)
    rows.append(dict(pair_id=pid, scene=p['scene'], ours=m))
out = dict(dataset='7scenes_val_overlap50', protocol='AGENTS v2 eval_ours_pair from independent official module on anchor records; GT only offline',
           n_pairs=len(rows), pairs=rows)
OUT.parent.mkdir(parents=True, exist_ok=True)
json.dump(out, open(OUT, 'w'), indent=1)
print('saved', OUT, 'n', len(rows))
