#!/usr/bin/env bash
# Outdoor re-check of the frozen three-expert fusion on KITTI-Odometry.
# Sequences 00/05/07, 40 frames each (111 pairs per sequence, 333 total).
# Data conversion: idea-stage/pilots/kitti_odom_prepare.py
#   100-frame source at data/kitti_odom, the 40-frame experiment subset at
#   data/kitti_odom40 (hardlinks, frames 0..39).
set -euo pipefail
cd "$(dirname "$0")/../.."
PY38="$PWD/output/freereg_anchor/runtime-py38"
MADEP="$PWD/output/matchanything_deps:/home/data/return/paper_exam/MatchAnything"
UNICORRN=/mnt/nvme0n1/anaconda3/envs/return-unicorrn/bin/python
STAGE=output/freereg_da3/strict-full-kitti_odom

# 1. matcher correspondences (FreeReg features already extracted by freereg_da3.pilot)
if [ "${SKIP_EXTRACT:-0}" != "1" ]; then
  for m in matchanything_roma matchanything_eloftr; do
    tag=${m#matchanything_}
    PYTHONPATH="$MADEP:$PWD" "$UNICORRN" freereg_matchanything/extract.py \
      --split full --datasets kitti_odom --model $m \
      --out output/matchanything/full_cnd_${tag}_kitti_odom
  done
fi

# 2. correspondence caches
for tag in roma eloftr; do
  PYTHONPATH="$PY38:$PWD" python freereg_renderverify/build_cache.py --split full \
    --dataset kitti_odom --matcher $tag \
    --matches output/matchanything/full_cnd_${tag}_kitti_odom \
    --workers 4 --out output/matchanything/full_cache_${tag}_kitti_odom.pkl
done

# 3. candidate pool
PYTHONPATH="$PY38:$PWD" python freereg_renderverify/candidates.py --split full \
  --datasets kitti_odom --seeds 4 --iters 2000 --extra-tau 0.2 \
  --cache-roma output/matchanything/full_cache_roma_kitti_odom.pkl \
  --cache-eloftr output/matchanything/full_cache_eloftr_kitti_odom.pkl \
  --out output/matchanything/full_cand_kitti_odom.json

# 4. frozen three-expert rule (far regime: 0.5 norm + 0.5 sparse - 0.02 log support)
PYTHONPATH="$PY38:$PWD" python idea-stage/pilots/three_expert_dump.py \
  --candidates output/matchanything/full_cand_kitti_odom.json \
  --split full --datasets kitti_odom --workers 8 \
  --cache output/matchanything/full_cache_roma_kitti_odom.pkl \
  --out output/matchanything/three_expert_rows_kitti_odom.json
PYTHONPATH="$PY38:$PWD" python idea-stage/pilots/three_expert_apply.py \
  --rows output/matchanything/three_expert_rows_kitti_odom.json \
  --candidates output/matchanything/full_cand_kitti_odom.json \
  --prefix output/matchanything/three_expert_kitti_odom

# 5. independent scoring + six metrics
PYTHONPATH="$PY38:$PWD" python freereg_renderverify/verify_selection.py --split full \
  --poses output/matchanything/three_expert_kitti_odom_fusion.json \
  --datasets kitti_odom \
  --out output/matchanything/verify_three_expert_kitti_odom.json
for m in fusion plain norm sparse; do
  PYTHONPATH="$PY38:$PWD" python freereg_renderverify/verify_selection.py --split full \
    --poses output/matchanything/three_expert_kitti_odom_${m}.json \
    --datasets kitti_odom \
    --out output/matchanything/verify_three_expert_kitti_odom_${m}.json
done
PYTHONPATH="$PY38:$PWD" python idea-stage/pilots/three_expert_metrics.py \
  --candidates output/matchanything/full_cand_kitti_odom.json \
  --picks output/matchanything/three_expert_kitti_odom \
  --datasets kitti_odom \
  --cache-roma output/matchanything/full_cache_roma_kitti_odom.pkl \
  --cache-eloftr output/matchanything/full_cache_eloftr_kitti_odom.pkl \
  --out output/matchanything/three_expert_metrics_kitti_odom.json
