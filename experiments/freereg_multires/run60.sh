#!/bin/bash
# 60 对回归：开发集选 B*，确认集只看冻结后的结果。
set -e
export CUDA_VISIBLE_DEVICES=${1:-0}
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
cd "$(dirname "$0")/../.."

python -m experiments.freereg_multires.pilot --split development \
  --datasets 3dmatch kitti scannet --repeats 3 \
  --out output/freereg_multires/run60/dev --save-dir output/freereg_multires/run60/saved

python -m experiments.freereg_multires.score --split development \
  --datasets 3dmatch kitti scannet \
  --saved output/freereg_multires/run60/saved \
  --out output/freereg_multires/run60/dev_score --solver 3d3d

python -m experiments.freereg_multires.select_b \
  --metrics output/freereg_multires/run60/dev_score/metrics_3d3d.json \
  --out output/freereg_multires/run60/b_star.json

python -m experiments.freereg_multires.pilot --split confirmation \
  --datasets 3dmatch kitti scannet --repeats 3 \
  --out output/freereg_multires/run60/conf --save-dir output/freereg_multires/run60/saved

python -m experiments.freereg_multires.score --split confirmation \
  --datasets 3dmatch kitti scannet \
  --saved output/freereg_multires/run60/saved \
  --out output/freereg_multires/run60/conf_score --solver 3d3d

python -m experiments.freereg_multires.analyze_60 \
  --dev output/freereg_multires/run60/dev_score/metrics_3d3d.json \
  --conf output/freereg_multires/run60/conf_score/metrics_3d3d.json \
  --bstar output/freereg_multires/run60/b_star.json \
  --out output/freereg_multires/run60/report_60.md
