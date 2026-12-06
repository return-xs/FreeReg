#!/usr/bin/env bash
# Re-tune the fusion on the strict tune split, then evaluate baselines and
# frozen configs on holdout and the historical regression set.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY="$PWD/output/freereg_anchor/runtime-py38:$PWD"
M=output/matchanything
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-2}
export PYTHONPATH="$PY"

for m in roma eloftr; do
  [ -f "$M/strict_${m}_coarse.json" ] || python idea-stage/pilots/tune_fusion.py --split tune --matcher "$m" \
    --matches "$M/tune_cnd_$m" --cache "$M/strict_tune_cache_$m.pkl" \
    --out "$M/strict_${m}_coarse.json" --stage coarse
  [ -f "$M/strict_${m}_conf.json" ] || python idea-stage/pilots/tune_fusion.py --split tune --matcher "$m" \
    --matches "$M/tune_cnd_$m" --cache "$M/strict_tune_cache_$m.pkl" \
    --out "$M/strict_${m}_conf.json" --stage conf --init "$M/strict_${m}_coarse.json"
  [ -f "$M/strict_${m}_fine.json" ] || python idea-stage/pilots/tune_fusion.py --split tune --matcher "$m" \
    --matches "$M/tune_cnd_$m" --cache "$M/strict_tune_cache_$m.pkl" \
    --out "$M/strict_${m}_fine.json" --stage fine --init "$M/strict_${m}_conf.json"
  [ -f "$M/strict_${m}_final.json" ] || python idea-stage/pilots/tune_fusion.py --split tune --matcher "$m" \
    --matches "$M/tune_cnd_$m" --cache "$M/strict_tune_cache_$m.pkl" \
    --out "$M/strict_${m}_final.json" --stage final --init "$M/strict_${m}_fine.json"
  [ -f "$M/strict_tune_base_$m.json" ] || python idea-stage/pilots/baseline_eval.py --cache "$M/strict_tune_cache_$m.pkl" \
    --params "$M/strict_${m}_final.json" --out "$M/strict_tune_base_$m.json"
done

for m in roma eloftr; do
  [ -f "$M/strict_holdout_${m}_final.json" ] || python idea-stage/pilots/tune_fusion.py --split holdout --matcher "$m" \
    --matches "$M/holdout_cnd_$m" --cache "$M/strict_holdout_cache_$m.pkl" \
    --out "$M/strict_holdout_${m}_final.json" --stage final \
    --init "$M/strict_${m}_final.json"
  [ -f "$M/strict_holdout_base_$m.json" ] || python idea-stage/pilots/baseline_eval.py --cache "$M/strict_holdout_cache_$m.pkl" \
    --params "$M/strict_${m}_final.json" --out "$M/strict_holdout_base_$m.json"
done

for m in roma eloftr; do
  matches="$M/novel_cnd_$m"
  [ "$m" = roma ] && matches="$M/novel_cnd_roma_raw"
  [ -f "$M/strict_novel_${m}_final.json" ] || python idea-stage/pilots/tune_fusion.py --split novel --matcher "$m" \
    --matches "$matches" --cache "$M/strict_novel_cache_$m.pkl" \
    --out "$M/strict_novel_${m}_final.json" --stage final \
    --init "$M/strict_${m}_final.json"
  [ -f "$M/strict_novel_base_$m.json" ] || python idea-stage/pilots/baseline_eval.py --cache "$M/strict_novel_cache_$m.pkl" \
    --params "$M/strict_${m}_final.json" --out "$M/strict_novel_base_$m.json"
done
echo RETUNE_DONE
