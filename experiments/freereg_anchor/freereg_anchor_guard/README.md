# Anchor v3：只替换更可信的粗对应

独立分支；旧版不变。[方案与帧对协议](../refine-logs/ANCHOR_GUARD_PLAN.md)。

1. 按 v2-A 从冻结主干结果产生一对一粗配对，优先保留。
2. 用既有大小的局部窗口，在 RGB 原像素和同深度面真实点上查找。旧/新成对重打分；有效特征类型必须相同，各类余弦不降且均值至少提升 0.015。必须在局部双向最优，两个方向的不同峰分差都达标且比旧端点不差。在竞争或无证据时保留两端原坐标。
3. 最后仍只调用一次原位姿求解。保存粗/新坐标、真实点号、是否移动、分差和得分。独立评分才读取标注，报告救回或破坏多少原配对。

无原生目标深度时不移动，不训练、不增窗口或候选区域。原冻结特征、窗口和位姿文件与 v2 一致。

```bash
nvidia-smi
export CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
export PYTHONPATH="$PWD/output/freereg_anchor/runtime-py38${PYTHONPATH:+:$PYTHONPATH}"
python -m freereg_anchor_guard.cli --dataset 3dmatch benchmark \
  --out output/freereg_anchor/guard-v3-3dmatch-smoke --limit 2
python -m freereg_anchor_guard.cli --dataset 3dmatch score \
  --out output/freereg_anchor/guard-v3-3dmatch-smoke
```

运行从项目根目录启动，按实际 GPU 空闲情况改卡号。加载本地冻结 ZoeDepth 时会执行同级 `MiDaS/hubconf.py`；需本轮执行许可。`--coarse-only` 可把此入口切到只输出 A 粗配对，以做同口径对照。
