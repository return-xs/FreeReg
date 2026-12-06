#!/usr/bin/env bash
# Full-dataset regression: ScanNet 4660 pairs + KITTI-DC 342 pairs.
# Steps 1-2 (features, matchers) are launched separately; this covers 3-6.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY38="$PWD/output/freereg_anchor/runtime-py38"
export PYTHONPATH="$PY38:$PWD"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-2}

# 3. correspondence caches (per dataset, then merge)
for ds in scannet kitti; do
  python experiments/freereg_renderverify/build_cache.py --split full --dataset $ds --matcher roma \
    --matches output/matchanything/full_cnd_roma_$ds --workers 8 \
    --out output/matchanything/full_cache_roma_$ds.pkl
  python experiments/freereg_renderverify/build_cache.py --split full --dataset $ds --matcher eloftr \
    --matches output/matchanything/full_cnd_eloftr_$ds --workers 8 \
    --out output/matchanything/full_cache_eloftr_$ds.pkl
done
python experiments/freereg_renderverify/merge_cache.py --out output/matchanything/strict_full_cache_roma.pkl \
  output/matchanything/full_cache_roma_scannet.pkl output/matchanything/full_cache_roma_kitti.pkl
python experiments/freereg_renderverify/merge_cache.py --out output/matchanything/strict_full_cache_eloftr.pkl \
  output/matchanything/full_cache_eloftr_scannet.pkl output/matchanything/full_cache_eloftr_kitti.pkl

# 4. candidates in 16 shards
N=16
mkdir -p output/matchanything/full_cand
for i in $(seq 0 $((N-1))); do
  OMP_NUM_THREADS=1 python experiments/freereg_renderverify/candidates.py --split full --seeds 4 \
    --extra-tau 0.2 --num-shards $N --shard $i \
    --out output/matchanything/full_cand/shard_$i.json &
done
wait
python experiments/freereg_renderverify/merge_json.py --out output/matchanything/full_cand.json \
  output/matchanything/full_cand/shard_*.json

# 5. selectors and evaluation
python experiments/freereg_renderverify/evaluate.py --split full --candidates output/matchanything/full_cand.json \
  --grid 2 --tiles 4 --viol-w 0 --out output/matchanything/full_eval.json
python experiments/freereg_renderverify/consensus_select.py --split full \
  --candidates output/matchanything/full_cand.json --alpha 0.02 \
  --out output/matchanything/full_cons.json --out-picks output/matchanything/full_picks.json \
  --out-poses output/matchanything/full_sel.json
python experiments/freereg_renderverify/verify_selection.py --split full \
  --poses output/matchanything/full_sel.json --out output/matchanything/full_verify.json

# 6. official metrics per dataset
python experiments/freereg_renderverify/metrics.py --split full --candidates output/matchanything/full_cand.json \
  --eval output/matchanything/full_eval.json --picks output/matchanything/full_picks.json \
  --out output/matchanything/full_metrics.json
