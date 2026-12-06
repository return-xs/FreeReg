#!/bin/bash
# 逐阶段诊断：24 对困难集，orig/multi 两臂；真值只用于标签。
set -e
export CUDA_VISIBLE_DEVICES=${1:-0}
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
cd "$(dirname "$0")/../.."

python -m experiments.freereg_multires.diagnose_loststage \
  --split 24 --datasets 3dmatch scannet --arms orig multi \
  --out output/freereg_multires/diagnose24
