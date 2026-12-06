#!/usr/bin/env bash
# Use the original project environment, run from the repository root.
set -euo pipefail
split=${1:?split required}
rule=${2:?support rule required}
gpu=${3:?CUDA GPU index required}
shift 3
root="$PWD/output/freereg_geometry_fusion"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 HF_HOME="$HOME/.cache/huggingface"
export PYTHONPATH="$PWD/output/freereg_anchor/runtime-py38${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR="$root/tmp" CUDA_VISIBLE_DEVICES="$gpu"
mkdir -p "$TMPDIR"
nvidia-smi --query-gpu=index,utilization.gpu,memory.free --format=csv
for d in "$@"; do
    out="$root/$split-$rule-$d"
    args=()
    if [[ ${SHARE_FEATURES:-0} == 1 ]]; then
        cache="$root/$split-$d"
        test -f "$cache/run.json"
        args=(--cache "$cache")
    fi
    (set -o noclobber; timeout 25m python -Bu -m experiments.freereg_geometry_fusion.pilot infer \
        --dataset "$d" --split "$split" --support-rule "$rule" --out "$out" "${args[@]}" > "$out.log") 2>> "$out.stderr"
    CUDA_VISIBLE_DEVICES='' python -Bu -m experiments.freereg_geometry_fusion.pilot score \
        --dataset "$d" --out "$out" >> "$out.log" 2>> "$out.stderr"
done
