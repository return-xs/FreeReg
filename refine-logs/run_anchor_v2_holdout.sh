#!/usr/bin/env bash
# Run from the FreeReg root, after the exact six-pair v2 smoke was scored.
set -euo pipefail
out=output/freereg_anchor/fine-v2-nov29
python - <<'PY'
import json
from pathlib import Path
root=Path('output/freereg_anchor/fine-v2-nov29')
rows=[]
for ds in ('3dmatch','kitti','scannet'):
    x=json.loads((root/f'smoke-{ds}'/'metrics.json').read_text())
    assert x['dataset']==ds and x['summary']['pairs']==2
    rows+=x['pairs']
assert sum(x['diagnostics']['matching']['new_image_pixels'] for x in rows)>0
print('All six predictions read by independent scoring; real pixel refinement exercised.')
PY
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader
export CUDA_VISIBLE_DEVICES="${ANCHOR_GPU:-2}" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 HF_HOME="$HOME/.cache/huggingface"
export PYTHONPATH="$PWD/output/freereg_anchor/runtime-py38${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR="$PWD/output/freereg_anchor/runtime-tmp"
for variant in v1 A B; do
  for spec in 3dmatch:453 kitti:132 scannet:119; do
    ds=${spec%:*}; start=${spec#*:}; run="$out/heldout-$variant-$ds"
    mod=freereg_anchor_fine; extra=()
    if [[ $variant == v1 ]]; then mod=freereg_anchor; elif [[ $variant == A ]]; then extra=(--coarse-only); fi
    printf '%s %s\n' "$variant" "$ds"
    python -u -m "$mod.cli" --dataset "$ds" "${extra[@]}" benchmark --out "$run" --start "$start" --limit 12 > "$run.log" 2>&1
    python -m "$mod.cli" --dataset "$ds" score --out "$run" >> "$run.log" 2>&1
  done
done
