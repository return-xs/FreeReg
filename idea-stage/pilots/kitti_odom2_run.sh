#!/usr/bin/env bash
# Corrected outdoor re-check (v2): KITTI-Odometry 00/05/07, 40 frames each.
# Per-sequence configs (image size and intrinsics differ); single-scan depth
# projected with the full P2 (color camera 2 frame, baseline kept).
set -euo pipefail
cd "$(dirname "$0")/../.."
PY38="$PWD/output/freereg_anchor/runtime-py38"
MADEP="$PWD/output/matchanything_deps:/home/data/return/paper_exam/MatchAnything"
UNICORRN=/mnt/nvme0n1/anaconda3/envs/return-unicorrn/bin/python
DS=kitti_odom00,kitti_odom05,kitti_odom07

# Data and FreeReg features are produced beforehand:
#   PYTHONPATH=$PWD python idea-stage/pilots/kitti_odom_prepare.py
#   for d in ${DS//,/ }; do python -m freereg_da3.pilot infer --dataset $d \
#       --split full --strict-target --out output/freereg_da3/strict-full-$d; done

# 1. matcher correspondences for all three datasets
if [ "${SKIP_EXTRACT:-0}" != "1" ]; then
  for m in matchanything_roma matchanything_eloftr; do
    tag=${m#matchanything_}
    PYTHONPATH="$MADEP:$PWD" "$UNICORRN" freereg_matchanything/extract.py \
      --split full --datasets "$DS" --model $m \
      --out output/matchanything/full_cnd_${tag}_kitti_odom2
  done
fi

# 2. correspondence caches (one file per matcher, keyed by dataset)
for tag in roma eloftr; do
  PYTHONPATH="$PY38:$PWD" python freereg_renderverify/build_cache.py --split full \
    --datasets "$DS" --matcher $tag \
    --matches output/matchanything/full_cnd_${tag}_kitti_odom2 \
    --workers 4 --out output/matchanything/full_cache_${tag}_kitti_odom2.pkl
done

# 3. candidate pool
PYTHONPATH="$PY38:$PWD" python freereg_renderverify/candidates.py --split full \
  --datasets "$DS" --seeds 4 --iters 2000 --extra-tau 0.2 \
  --cache-roma output/matchanything/full_cache_roma_kitti_odom2.pkl \
  --cache-eloftr output/matchanything/full_cache_eloftr_kitti_odom2.pkl \
  --out output/matchanything/full_cand_kitti_odom2.json

# 4. frozen three-expert rule (tie-aware average ranks)
PYTHONPATH="$PY38:$PWD" python idea-stage/pilots/three_expert_dump.py \
  --candidates output/matchanything/full_cand_kitti_odom2.json \
  --split full --datasets "$DS" --workers 8 \
  --cache output/matchanything/full_cache_roma_kitti_odom2.pkl \
  --out output/matchanything/three_expert_rows_kitti_odom2.json
PYTHONPATH="$PY38:$PWD" python idea-stage/pilots/three_expert_apply.py \
  --rows output/matchanything/three_expert_rows_kitti_odom2.json \
  --candidates output/matchanything/full_cand_kitti_odom2.json \
  --prefix output/matchanything/three_expert_kitti_odom2

# 5. independent scoring + six metrics
for m in fusion plain norm sparse; do
  PYTHONPATH="$PY38:$PWD" python freereg_renderverify/verify_selection.py --split full \
    --poses output/matchanything/three_expert_kitti_odom2_${m}.json \
    --datasets "$DS" \
    --out output/matchanything/verify_three_expert_kitti_odom2_${m}.json
done
PYTHONPATH="$PY38:$PWD" python idea-stage/pilots/three_expert_metrics.py \
  --candidates output/matchanything/full_cand_kitti_odom2.json \
  --picks output/matchanything/three_expert_kitti_odom2 \
  --datasets "$DS" \
  --cache-roma output/matchanything/full_cache_roma_kitti_odom2.pkl \
  --cache-eloftr output/matchanything/full_cache_eloftr_kitti_odom2.pkl \
  --out output/matchanything/three_expert_metrics_kitti_odom2.json
