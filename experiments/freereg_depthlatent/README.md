# FreeReg · 目标深度一步取特征

只换 `gen_feat.py` 的目标深度扩散处理器。`depth_latent.py` 用原模型把已归一化深度编码为潜变量、固定时刻直接加噪，并保留原 ControlNet 条件，一次读取原中间层。无训练、微调或新权重。对照和改版从实际输入推理，不复用历史特征；评测可以共享原版本次实际生成的 ZoeDepth，避免其跨进程变化混入。基准沿用原输入、配对、求解和阈值。目标深度没有本身的深度图就无法使用这条分支。

[研究动机、训练与推理图](../refine-logs/FINAL_PROPOSAL_20261129_depthlatent.md) · [留出计划](../refine-logs/EXPERIMENT_PLAN_20261129_depthlatent.md)

## 运行方式

在项目根目录用现有 `return-freereg` 环境运行；选择 `nvidia-smi` 中最空闲的 GPU。代码会调用已存在的 `/home/data/return/paper_exam/MiDaS` 本地实现；既不需要下载另一份论文仓库，也不需要新权重。以下 `GPU_ID` 按实际选卡替换，且 `out` 必须是新目录。

```bash
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
export PYTHONPATH="$PWD/output/freereg_anchor/runtime-py38${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR="$PWD/output/freereg_depthlatent/tmp"
mkdir -p "$TMPDIR"
d=3dmatch                     # 另可用 kitti 或 scannet
out=output/freereg_depthlatent/manual-$d
CUDA_VISIBLE_DEVICES=GPU_ID python -Bu -m experiments.freereg_depthlatent.pilot infer --dataset "$d" --arm original --out "$out/original"
CUDA_VISIBLE_DEVICES=GPU_ID python -Bu -m experiments.freereg_depthlatent.pilot infer --dataset "$d" --arm direct --shared-zoe "$out/original" --out "$out/direct"
CUDA_VISIBLE_DEVICES='' python -Bu -m experiments.freereg_depthlatent.pilot score --dataset "$d" --out "$out/direct" --baseline "$out/original"
```

默认前两对；调整范围时三条命令使用相同 `--start` 与 `--limit`。评分另进程读取保存的预测，检查对应索引、位姿方向、原来两侧几何与图像特征的一致性。计时只含目标深度扩散取特征（包括预处理），不含模型加载或其它阶段。原 Open3D 求解器内部没有本环境能访问的种子接口。
