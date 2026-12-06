#!/usr/bin/env bash
# Run from the FreeReg root with permission to load local MiDaS.
set -euo pipefail
out=output/freereg_anchor/guard-v3-nov29
python - <<'PY'
from pathlib import Path
import json
root=Path('output/freereg_anchor/guard-v3-nov29')
for ds in ('3dmatch','kitti','scannet'):
    run=root/f'smoke-{ds}'
    m=json.loads((run/'metrics.json').read_text())
    assert m['dataset']==ds and len(m['pairs'])==2
    for row in m['pairs']:
        assert (run/row['file']).is_file()
        assert row['moved']==row['diagnostics']['matching']['moved']
        assert row['coarse_gt_reprojection_le12']+row['rescued']-row['harmed']==row['gt_reprojection_le12']
print('Real-weight smoke artifacts passed independent read-back checks.')
PY
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader
export CUDA_VISIBLE_DEVICES="${ANCHOR_GPU:-2}" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 HF_HOME="$HOME/.cache/huggingface"
export PYTHONPATH="$PWD/output/freereg_anchor/runtime-py38${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR="$PWD/output/freereg_anchor/runtime-tmp"
for spec in 3dmatch:584 kitti:198 scannet:219; do
  ds=${spec%:*}; start=${spec#*:}
  for v in A guard; do
    run="$out/heldout-$v-$ds"; extra=()
    if [[ $v == A ]]; then extra=(--coarse-only); fi
    printf '%s %s\n' "$v" "$ds"
    python -u -m freereg_anchor_guard.cli --dataset "$ds" "${extra[@]}" benchmark --out "$run" --start "$start" --limit 12 > "$run.log" 2>&1
    python -m freereg_anchor_guard.cli --dataset "$ds" score --out "$run" >> "$run.log" 2>&1
  done
done
