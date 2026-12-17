# FreeReg 原始 ScanNet 评测集（overlap≥50%）架构对比（2026-12-17，统一评测协议版）

## 研究动机

在 FreeReg 原始 ScanNet 评测数据上，按 UniCorrn ScanNet builder 的权威口径（直接读取源 `data/scannet/<scene>/query/overlap.txt`）筛选 `overlap >= 0.50` 的 pair，在同一批 2635 对上比较四个方案：
1. **Identity 基线**；
2. **FreeReg raw 架构**：仓库原版 FreeReg 已有全量输出缓存 `tale_features`（原版 ZoeDepth 源深度 + 原版扩散/几何特征 + 原版求解器）；
3. **FreeReg DA3 + 剪枝变体（B）**：之前 `FAIRNESS_DECOMPOSITION_20261203.md` 中的 B 组——DA3 源深度 + 严格 I2P + 尺度一致性剪枝 τ=0.3 + **原版 FreeReg ransacor 求解器**（代码 `idea-stage/pilots/strict_original_prune.py`）；
4. **我们的架构 TF_GLOBAL**：training-free 连续全局配准（D1 连续特征 + D2 概率平面混合 + D3 连续边缘场 + D4 两阶段连续全局优化 + D5 连续似然 MAP；推理仅用源 RGB/DA3 深度与目标 dense 深度，不读 GT、不训练、无手工几何硬阈值、无 FreeReg 特征缓存）。

## 统一评测协议（修正版）

此前对 FreeReg raw 使用 `pipeline/gen_eval.py` 的 IR/IN/FMR + RR/RRE/RTE 口径，与我们的 pose-only 架构不可直接比较。本轮统一为**同一批 pair、同一 GT、同一 pose 误差函数**：

- 数据：`data/scannet` 31 场景，源 `overlap.txt >= 0.50`，共 **2635 对**（`output/freereg_coarsepose/manifests/scannet_original_overlap50.json`）；
- GT 位姿：`T_gt = inv(target_pose) @ source_pose`（四种方法使用完全相同文件）；
- 误差：FreeReg 官方 `utils.r_eval.compute_T_err` 计算 RRE、RTE；
- RR：`RRE < 20° 且 RTE < 0.5 m`；strict RR：`RRE < 5° 且 RTE < 0.2 m`；
- 同时报告**全对平均**（全部 2635 对，失败对计入）和**成功对平均**（仅 RR 成功对），并给出中位数；
- IR/IN/FMR 属于**对应集指标**，只对有显式匹配边的方法有定义，而我们的连续架构只输出位姿；为保证协议统一，主表不再报告 IR/IN/FMR。
- 我们的 TF_GLOBAL 全量评测使用缩减搜索预算 `seeds=(0,1), stage2_top=4`（同一预算在 dev24 上 RR1.0/RRE3.70°/RTE0.150m，默认全预算为 RR1.0/RRE3.23°/RTE0.140m）；FreeReg 变体 B 使用既有 4660 对全量结果按同一 2635 对清单过滤重算；raw 使用既有 `tale_features` 缓存逐对重算。

## 统一协议结果（n=2635，overlap.txt >= 0.5）

| 架构 | RR (20°/0.5m) | strict RR (5°/0.2m) | 全对 RRE | 全对 RTE | 全对 RRE 中位 | 全对 RTE 中位 | 成功对 RRE | 成功对 RTE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Identity 基线 | .6046 | .0353 | 16.67° | .371 m | 14.00° | .260 m | 11.14° | .209 m |
| FreeReg raw（原版缓存） | .5036 | .1674 | 38.56° | .956 m | 12.57° | .470 m | 6.75° | .232 m |
| FreeReg DA3+剪枝（B，原版求解器） | **.9677** | **.7416** | **4.43°** | **.153 m** | **2.98°** | **.114 m** | **3.41°** | **.129 m** |
| 我们的 TF_GLOBAL | .8782 | .5104 | 9.56° | .253 m | 4.16° | .157 m | 4.51° | .164 m |

注：
- FreeReg raw 缓存中有 445/2635 个 `Tpre` 的旋转块 `det < 0`（原版 Open3D `with_scaling`/Kabsch 反射退化），按原版 `compute_T_err` 计为失败并计入全对平均；这是 raw 缓存自身的问题，未做人工修正。
- 变体 B 的 `strict I2P + τ=0.3 剪枝` 是项目已有的统一输入层预处理（不是原版 FreeReg 自带），但求解器保持为原版 `pipeline/gen_match.py` 的 ransacor；其 source depth 为 DA3，`tale_features` raw 的 source depth 为原版 ZoeDepth。
- 变体 B 在本 2635 对上的 RR 为 2550/2635；我们的 TF_GLOBAL 成功 2314/2635。

## 结论（如实）

1. 统一协议下，**FreeReg DA3+剪枝变体 B 是当前最强基线**：RR .9677、strict RR .7416、全对 RRE 4.43°/RTE .153m，均优于我们的 TF_GLOBAL（RR .8782、strict .5104、全对 RRE 9.56°/RTE .253m）。
2. 我们的 TF_GLOBAL 相对 FreeReg raw 原版缓存仍有明显优势（RR .5036 → .8782；全对 RRE 38.56°→9.56°，RTE .956m→.253m；成功对 RRE 6.75°→4.51°，RTE .232m→.164m），也优于 identity（RR .6046→.8782）；但这一优势**不能**归因于比 DA3+剪枝变体更强。
3. 差距来源需后续诊断：B 使用原版 FreeReg 的特征/互选边 + 剪枝，而我们的连续架构没有显式对应集；后续可考虑把 DA3+剪枝对应的结构/特征信号以 training-free 形式接入连续似然，或改进 D4/D5 的全局优化精度与速度。当前不把 B 的成功当作已解决，也不收窄评测集合。

## 产物

- 统一评测脚本：`experiments/freereg_coarsepose/unified_eval_original_overlap50.py`
- 统一结果：`output/freereg_coarsepose/thresholdfree/compare_scannet_original_overlap50_unified.json`
- 原始数据/筛选：`build_original_freereg_manifest.py`、`screen_overlap.py`
- raw 对级评测：`eval_freereg_raw_original.py`（`scannet_original_FREEREG_RAW_metrics.json`）
- DA3+剪枝 B：`idea-stage/pilots/strict_original_prune.py` 及 `output/matchanything/strict_orig_prune_scannet.json`（按 manifest 过滤）
- 我们的 TF_GLOBAL：`run_thresholdfree_original.py`、`eval_thresholdfree_original.py`（`scannet_original_TF_GLOBAL_LITE_metrics.json`）
