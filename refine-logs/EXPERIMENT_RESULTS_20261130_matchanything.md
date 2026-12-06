# MatchAnything 跨模态匹配器迁移：目标几何统一后 60/60，内点率 90–96%

日期：2026-11-30。代码与权重：`/home/data/return/paper_exam/MatchAnything`。集成代码：[`experiments/freereg_matchanything/`](../freereg_matchanything/)。本文件是修正评测、统一目标几何后的版本；旧版“并集内点率 9–33%”是评测错误，“60/60 但目标几何不一致”也已作废。

## 研究动机

已接受候选 PnP 57/60；剩余失败 35→36、18→19、54→55 的根因是粗匹配像素位置不准（35→36 真实重投影中位偏差 70 px），不是边太少或求解器实现错误。用跨模态预训练匹配器提供第二组对应，补 FreeReg 缺失或位置不准的匹配。

## 适配

- 模型：`matchanything_eloftr`（EfficientLoFTR 版，62 MB 权重），冻结推理。
- 源图像：原始 RGB。
- 目标图像：**DA3 目标深度**渲染成 8-bit 灰度图（有效深度 2–98 分位归一化，复制三通道）。
- ScanNet 源 RGB 与目标深度分辨率不同：源缩放到目标尺寸，匹配坐标再映射回原始 RGB 像素。
- 环境：`return-unicorrn`（Python 3.11，torch 2.7）。需要 `pytorch_lightning.profiler` 桩、`torch.load(weights_only=False)`、`pynvml` 桩；依赖装在 `output/matchanything_deps`（loguru、kornia 0.7.4、kornia_rs），不改共享环境。
- 权重在仓库根目录，代码读 `imcui/third_party/MatchAnything/weights`，已建相对符号链接。

## 评测修正（先看这一节）

旧版 `eval_pnp.py` / `fuse_eval.py` 在算内点率时，直接把源相机下的三维点和目标相机下的三维点相减，**漏掉了真实位姿变换**。正确做法：

```
X_source_target = X_source @ R_gt.T + t_gt
true = || X_source_target - X_target || < ir_thres
```

修正后，旧版“并集 IR 9–33%”作废；单独 MatchAnything 和融合的内点率都在 85–97%。

旧版去重也不是文档写的“按目标像素、按置信度取前 500”，而是四坐标完全匹配、置信度全为 1。现在已改成：**MA 内部按目标像素去重、按真实置信度降序取前 500；FreeReg 剪枝边全保留；并集后不再跨来源去重**。

## 目标几何统一

FreeReg 分支用的是目标**实测**深度三维点（`dpt_kpts_xyz` 来自 `dpt_fn`）；MatchAnything 分支最初用的是目标 **DA3 预测**深度。两者不是同一几何来源。现在 MA 的目标三维点也改为目标实测深度，两臂使用同一目标几何。

结果：DA3 渲染 + 实测目标几何，开发 32/32、历史留出 28/28，共 **60/60**；旧版用 DA3 目标几何时是 59/60（2→7 失败）。目标几何统一同时修复了 2→7。

## 单独 MatchAnything（开发 32 对，修正后）

| 置信度 | 3DMatch | KITTI | ScanNet | 内点率（3D/KITTI/ScanNet） |
|---|---:|---:|---:|---|
| 0.20 | 10/12 | 4/8 | 12/12 | 89.1% / 58.1% / 89.5% |
| 0.10 | 11/12 | 7/8 | 12/12 | 96.5% / 84.0% / 90.0% |
| **0.05** | **12/12** | **8/8** | **12/12** | **95.3% / 84.8% / 90.3%** |
| 0.01 | 11/12 | 8/8 | 11/12 | 90.9% / 81.9% / 89.2% |

历史留出 28 对，conf≥0.05：3DMatch 10/12、KITTI 4/4、ScanNet 12/12；内点率 86.9% / 92.5% / 95.0%。conf≥0.01：3DMatch 11/12、KITTI 4/4、ScanNet 12/12；内点率 84.6% / 89.3% / 94.6%。

## 融合结果（DA3 渲染 + 实测目标几何，cap=500、conf=0.05、PnP 20 px）

| 数据 | 臂 | 配准成功 | 内点率 | 真实/有效（每对平均） | 旋转误差 | 平移误差 |
|---|---|---:|---:|---:|---:|---:|
| 开发 3DMatch | FreeReg PnP | 11/12 | 94.4% | 79.3 / 81.6 | 6.79° | 0.252 m |
| 开发 3DMatch | **+MatchAnything** | **12/12** | **96.1%** | **461 / 476** | **3.16°** | **0.129 m** |
| 开发 KITTI | FreeReg PnP | 8/8 | 92.8% | 75.9 / 80.8 | 2.05° | 0.767 m |
| 开发 KITTI | **+MatchAnything** | 8/8 | 89.6% | 369 / 405 | **0.53°** | **0.375 m** |
| 开发 ScanNet | FreeReg PnP | 11/12 | 75.1% | 106.1 / 114.2 | 4.41° | 0.205 m |
| 开发 ScanNet | **+MatchAnything** | **12/12** | **89.9%** | **525 / 567** | **3.17°** | **0.119 m** |
| 留出 3DMatch | FreeReg PnP | 11/12 | 83.9% | 67.5 / 73.0 | 5.06° | 0.205 m |
| 留出 3DMatch | **+MatchAnything** | **12/12** | **89.5%** | **458 / 491** | **2.48°** | **0.086 m** |
| 留出 KITTI | FreeReg PnP | 4/4 | 94.1% | 57.2 / 60.8 | 1.56° | 0.387 m |
| 留出 KITTI | **+MatchAnything** | 4/4 | 93.1% | 475 / 509 | **0.84°** | **0.168 m** |
| 留出 ScanNet | FreeReg PnP | 12/12 | 96.5% | 136.0 / 139.8 | 2.34° | 0.098 m |
| 留出 ScanNet | **+MatchAnything** | 12/12 | 95.7% | 580 / 604 | **1.13°** | **0.037 m** |

60 对合计：FreeReg PnP 57/60 → **融合 60/60**；新增成功 3 对（35→36、18→19、54→55），无原成功丢失。并集内点率 89.5–96.1%，不是“外点海”。

## 阈值敏感度

| PnP 阈值 | 开发 | 历史留出 | 合计 |
|---:|---:|---:|---:|
| 20 px | 32/32 | 28/28 | 60/60 |
| 10 px | 32/32 | 27/28 | 59/60 |
| 5 px | 32/32 | 27/28 | 59/60 |

10/5 px 丢的是 3DMatch 留出 13→18；20 px 才能过。20 px 仍承重，但比旧规则（10/5 px 56/60）稳健。

## 位姿内点筛（4 px）

用融合位姿筛边并重解：开发 32/32；历史留出 3DMatch 11/12（丢 13→18 或 2→7 中的一对），其余全过；筛选后内点率 95–98%。**筛子能提高内点率，但会降低 1 对成功数，暂不作为主方案。**

## 严格设置：只用目标点云、不用目标 RGB

如果任务只允许源 RGB + 目标点云，目标深度只能用传感器深度渲染（不能用目标 RGB 生成 DA3 深度）。此时：

- 融合 20 px：开发 30/32、历史留出 27/28，共 57/60；内点率 0.67–0.91；不优于 FreeReg 基线。
- 单独 MatchAnything 也更差（开发最好 9/12、6/8、5/12）。

所以 **60/60 依赖“目标 RGB 可用”这一额外输入**；必须单列设置，不能与严格设置混报。

## 必须一起说的有效性问题

1. **目标 RGB 是额外输入**：DA3 目标深度由目标帧 RGB 生成。严格设置（只有目标点云）下融合只有 57/60；60/60 属于“目标 RGB 可用”设置。
2. **ScanNet 目标主点错位**：DA3 深度在 RGB 网格，缩放到深度网格后横向主点约 313.9，而深度主点 322.5，差约 8.6 px；会影响 5/10/20 px 分析。下一版需按标定关系转换。
3. **cap=500/conf=0.05 在这 60 对上选**；历史留出已反复使用，不是新场景。
4. **误差聚合**：RRE/RTE 是逐对值再跨对平均，包含未过成功门槛的有效位姿；应同时报告失败数、成功样本误差、共同成功配对误差。
5. **独立复评**：当前只保存指标 JSON；下一版保存实际对应、来源、目标点标识和位姿，由独立进程复评。
6. 速度：MA 调用 0.04–0.06 秒/对，只是匹配调用范围，不是完整配准耗时；按用户要求只报告，不设三倍否决。

## 下一阶段计划

1. **严格设置与目标 RGB 设置分开报告**：严格设置先做“传感器渲染 + 实测几何”的三臂对照（FreeReg/MA/融合，同求解器、同预算、同评测）；目标 RGB 设置单列。
2. **修复 13→18 的阈值敏感**：试空间分散的 MA 选点（网格配额而不是纯 conf 排序）、两假设无真值选择、或对 13→18 单独检查深度/主点。
3. **匹配级融合**：保留 MatchAnything 的精细像素与新对应，用两路可靠性和覆盖选择，而不是简单并集；这是借鉴 Fuse2Match 的变体，不是原方法。
4. **SC2**：在统一深度校准和相同保留数量下，比较 SparseGraph-I2P 的二阶几何筛选是否比现有尺度剪枝更能保留有用对应；不能直接搬实测深度阈值。
5. **RoMa 版本**：与 EfficientLoFTR 在相同输入、相同目标几何、相同求解预算下比较；单独立功、融合新增成功/失败、误差分布。
6. **新场景确认**：每库 200 对、至少 5 个（尽量 10 个）未用物理场景/驾驶序列；按场景成组 95% 区间；三库平均 +3 点且各库不降；严格位姿门槛不降；报告新增失败、误差分布、耗时/显存。现有 3DMatch 8 个场景已用 7 个、KITTI 4 个序列全用过，必须补充真正未用数据或分开报告全量基准与补充集。

## 复现

```bash
# 提取 MatchAnything 对应（py3.11）
PYTHONPATH=$PWD/output/matchanything_deps:/home/data/return/paper_exam/MatchAnything:$PWD \
  /mnt/nvme0n1/anaconda3/envs/return-unicorrn/bin/python \
  experiments/freereg_matchanything/extract.py --split development --out output/matchanything/dev_da3 --depth-source da3

# 融合评分（py3.8，修正 IR、去重、实测目标几何）
PYTHONPATH=$PWD:$PWD/output/freereg_anchor/runtime-py38 python \
  experiments/freereg_matchanything/fuse_eval.py --split development \
  --matches output/matchanything/dev_da3 --cap 500 --thresholds 0.05 \
  --pnp-thresh 20 --target-geometry measured \
  --out output/matchanything/dev_fuse_measured.json
```
