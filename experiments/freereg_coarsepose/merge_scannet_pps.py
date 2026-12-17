import pickle, json
from pathlib import Path
ROOT=Path('/home/data/return/paper_exam/FreeReg')
BASE=ROOT/'output/freereg_coarsepose/scannet_2d3d'
merged={}
for f in sorted(BASE.glob('freereg_match_pps_shard*.pkl')):
    d=pickle.load(open(f,'rb'))
    for k,v in d.items():
        if k in merged: raise ValueError(f'duplicate {k}')
        merged[k]=v
man=json.load(open(ROOT/'output/freereg_coarsepose/manifests/scannet_test_matchable_overlap50.json'))
expected={p['pair_id'] for p in man['pairs']}
missing=expected-set(merged); extra=set(merged)-expected
print('shards',len(list(BASE.glob('freereg_match_pps_shard*.pkl'))),'merged',len(merged),'missing',len(missing),'extra',len(extra))
if missing or extra: raise SystemExit(1)
pickle.dump(merged, open(BASE/'freereg_match_pps.pkl','wb'))
print('saved', BASE/'freereg_match_pps.pkl')
