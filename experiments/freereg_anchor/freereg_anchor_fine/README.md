# Anchor v2：分证据候选与局部精定位

保留 `freereg_anchor` v1 供对照。v2 复制原流水线后，在独立目录用 `cli.py` 调用 `features.py`、`fine_match.py`、`model.py` 与 `pose.py`。没有训练、区域扩张、多步扩散或位姿反馈；位姿求解函数与 v1 相同。

- `--coarse-only`：留候选后，按相同证据类型统一筛选。几何和扩散分别输出，证据类型 `1` 仅几何、`2` 仅扩散、`3` 双证据。没有该分数用 `NaN` 表示。单证据与双证据不共用竞争分差。
- 默认：在同一粗候选的原生坐标上开小窗口；RGB 查看更细的原图整数像素，目标只选原始真实点号，排除检测到的深度跳变。缺目标投影时不造深度图，直接走分证据候选分支。
- 推理本身只读取图像、深度与内参，独立 `score` 才读取真实标注；预测中存储所有实际使用的配对和两类分数。案例如 [计划](../refine-logs/EXPERIMENT_PLAN.md)。

```bash
# 从 FreeReg 根目录运行，先用 nvidia-smi 选择空闲 GPU。
export CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
export PYTHONPATH="$PWD/output/freereg_anchor/runtime-py38${PYTHONPATH:+:$PYTHONPATH}"
python -m freereg_anchor_fine.cli --dataset 3dmatch benchmark \
  --out output/freereg_anchor/fine-test --limit 2
python -m freereg_anchor_fine.cli --dataset 3dmatch score \
  --out output/freereg_anchor/fine-test
OMP_NUM_THREADS=4 python -m unittest freereg_anchor_fine.test_fine -v
```

`runtime-py38` 是旧 Python 环境的项目内兼容依赖（如无旧库冲突则不需要）；权重沿用已有 FreeReg，运行会加载同级本地 MiDaS。用 `benchmark --start N --limit M` 选择既定帧对区间。`score` 多写 12 像素内真实对应数，供诊断，与官方米制内点率不是同一指标。
