#!/usr/bin/env bash
# Reproduce the frozen strict combo on the novel-scene protocol.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY38="$PWD/output/freereg_anchor/runtime-py38"
MADEP="$PWD/output/matchanything_deps:/home/data/return/paper_exam/MatchAnything"
UNICORRN=/mnt/nvme0n1/anaconda3/envs/return-unicorrn/bin/python

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-2}

# 1. FreeReg features
PYTHONPATH="$PY38:$PWD" python -m experiments.freereg_da3.pilot infer --dataset 3dmatch --split novel \
  --out output/freereg_da3/novel-3dmatch
PYTHONPATH="$PY38:$PWD" python -m experiments.freereg_da3.pilot infer --dataset scannet --split novel \
  --out output/freereg_da3/novel-scannet

# 2. Depth condition image (no generation)
PYTHONPATH="$PY38:$PWD" python experiments/freereg_matchanything/gen_depth_condition.py \
  --split novel --out output/matchanything/cnd_novel

# 3. RoMa correspondences
PYTHONPATH="$MADEP:$PWD" "$UNICORRN" freereg_matchanything/extract.py \
  --split novel --out output/matchanything/novel_cnd_roma \
  --target-image output/matchanything/cnd_novel --model matchanything_roma

# 4. Frozen fusion
PYTHONPATH="$PY38:$PWD" python idea-stage/pilots/fuse2match_pilot.py \
  --split novel --matches output/matchanything/novel_cnd_roma --geometry measured \
  --out output/matchanything/novel_fuse_roma.json
