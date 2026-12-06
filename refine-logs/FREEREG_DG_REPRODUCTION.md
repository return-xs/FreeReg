# 原 FreeReg 3D 配准复现

## 推理流程

[复现过程](../复现过程.md#运行) 选择 `run.py --type dg`，即图像侧与深度侧均用扩散特征和几何特征。这是当前本地仓库的原管线对照，不是 Anchor，也不是将历史缓存重新计分；代码基准为 `cc335bb`，各库按各自配置读层数、权重、内参、深度单位及评测阈值。

1. **输入和配对。** [数据入口](../dataops/metas.py) 从原始清单选图像帧和目标传感器深度帧。3DMatch 用原深度；KITTI-DC 和 ScanNet 用原版设定的补密深度供特征提取。标注相机位姿只供评分。
2. **图像侧深度。** [ZoeDepth](../pipeline/gen_zoe.py) 从彩色图估深度，把图像关键点反投影为相机坐标下的伪三维点。原方案后续会处理这部分尺度偏差。
3. **两类描述子。** [扩散和几何支路](../pipeline/gen_feat.py#L188)：图像用冻结 U-Net 抽固定噪声时刻中间层；目标的 [ControlNet 深度支路](../tools/controlnet/diff_feature/control_dpt.py#L71) 先执行 20 步去噪，保留中途潜变量，再提冻结特征。两侧各自的深度点再提冻结 FCGF 并映射回关键点。
4. **跨模态匹配。** [匹配器](../pipeline/gen_match.py#L104) 对选中的扩散层逐层联合做主成分降维，将处理后的扩散特征和几何特征分别归一化、等权拼接，深度侧先过滤无效值，再做互最近邻匹配。
5. **位姿。** `dg` 是三维点对三维点，不是默认直接 PnP。调用 [三维随机采样与精修](../tools/pose/__init__.py#L173)，打开尺度处理，做两次几何精修，保存 RGB → 目标的变换。
6. **评测。** [原评分](../pipeline/gen_eval.py#L56) 用数据集标注深度和位姿，读回预测计算内点率、特征匹配召回、配准召回和旋转/平移误差。原评分把少于三条可评配对的距离写作 `[0]`，因此可能产生虚高的匹配分数；报告另列修正口径，零配对记零、1–2 条取实际距离。

## 本轮启动与边界

原模型权重与数据已经在本地。复现文档的 MiDaS 老路径不存在；运行器只将这个本地源码路径指向 `../MiDaS`，使用未修改的原 `pipeline/` 和 `tools/` 算法。在独立输出目录复用原版已有的补密输入但重算 ZoeDepth、全部扩散/几何特征、逐对降维、配准与评分，不读取历史模型特征缓存。运行器：[reproduce_dg.py](reproduce_dg.py)。

先跑与 Anchor 真实检查相同的 **6 个有向配对（每库两对）**。这不是正式基准全量；同库下的前两对还共用同一场景和起始帧。原版按帧分别提取并缓存，原版分段耗时包含对应阶段的读写，不能同 Anchor 的单对内存输入延迟直接计算速度比。3DMatch 的深度输入口径一致，另外两库原版用补密而 Anchor 保存的 M0 只用实测深度点。

DeepSeek Flash 已评审对照计划：可以启动，须分开原始/修正评分、补密/原始输入及原缓存/重新提特征。未提交数据、权重或样本。

## 已重跑的结果

| 数据集 | 目标深度 | 配准通过 | 内点率 | 特征匹配召回 | 平均旋转误差 | 平均平移误差 | 匹配数（两对） |
|---|---|---:|---:|---:|---:|---:|---:|
| [3DMatch](../output/freereg_anchor/baseline-dg-nov29/3dmatch/metrics.json) | 原始 | 2/2 | 78.46% | 100% | 6.00° | 0.250 m | 277 / 168 |
| [KITTI-DC](../output/freereg_anchor/baseline-dg-nov29/kitti/metrics.json) | 原版补密 | 2/2 | 69.33% | 100% | 4.78° | 2.369 m | 322 / 317 |
| [ScanNet](../output/freereg_anchor/baseline-dg-nov29/scannet/metrics.json) | 原版补密 | 2/2 | 94.24% | 100% | 7.16° | 0.274 m | 436 / 319 |

本批原评分与修正版的内点率和特征召回完全一致；没有触发少于三条的特例。GPU 2 上，每库 3 个不同帧的 ZoeDepth 阶段共 1.78 / 5.91 / 1.91 秒，扩散与几何特征共 24.48 / 45.19 / 42.24 秒，逐对匹配和位姿共 3.94 / 3.29 / 5.32 秒（按上表顺序，含阶段文件读写）。它们是**批处理阶段总耗时**，不与 Anchor 单对耗时计算倍率。

复现运行：

```bash
export CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 HF_HOME="$HOME/.cache/huggingface"
export PYTHONPATH="$PWD/output/freereg_anchor/runtime-py38${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR="$PWD/output/freereg_anchor/runtime-tmp"
python -u refine-logs/reproduce_dg.py --dataset 3dmatch --limit 2 --out output/freereg_anchor/dg-3dmatch-new
```

命令从 FreeReg 根目录运行；选卡时重新看 `nvidia-smi`。原 `pipeline/` 和旧 `tale_features/` 未写入。
