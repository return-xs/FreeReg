#!/usr/bin/env bash
# Third-dataset transfer: 3DMatch full (1210 pairs). Feature extraction is step 0.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY38="$PWD/output/freereg_anchor/runtime-py38"
MADEP="$PWD/output/matchanything_deps:/home/data/return/paper_exam/MatchAnything"
UNICORRN=/mnt/nvme0n1/anaconda3/envs/return-unicorrn/bin/python
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-2}

# 0. FreeReg features
PYTHONPATH="$PY38:$PWD" python -m experiments.freereg_da3.pilot infer --dataset 3dmatch \
  --split full --strict-target --out output/freereg_da3/strict-full-3dmatch

# 1. matchers
for m in matchanything_roma matchanything_eloftr; do
  tag=${m#matchanything_}
  PYTHONPATH="$MADEP:$PWD" "$UNICORRN" freereg_matchanything/extract.py \
    --split full --datasets 3dmatch --model $m --out output/matchanything/full_cnd_${tag}_3dmatch
done

# 2. correspondence caches and merge
for tag in roma eloftr; do
  PYTHONPATH="$PY38:$PWD" python experiments/freereg_renderverify/build_cache.py --split full \
    --dataset 3dmatch --matcher $tag --matches output/matchanything/full_cnd_${tag}_3dmatch \
    --workers 4 --out output/matchanything/full_cache_${tag}_3dmatch.pkl
done
PYTHONPATH="$PY38:$PWD" python experiments/freereg_renderverify/merge_cache.py \
  --out output/matchanything/strict_full_cache_roma_3d.pkl \
  output/matchanything/strict_full_cache_roma.pkl output/matchanything/full_cache_roma_3dmatch.pkl
PYTHONPATH="$PY38:$PWD" python experiments/freereg_renderverify/merge_cache.py \
  --out output/matchanything/strict_full_cache_eloftr_3d.pkl \
  output/matchanything/strict_full_cache_eloftr.pkl output/matchanything/full_cache_eloftr_3dmatch.pkl
