---
type: idea
node_id: idea:freereg-multires-source-descriptor
title: "FreeReg 多分辨率源侧几何描述子（Ex-Sim3 尺度假设的候选生成层迁移）"
stage: rejected
outcome: negative
added: 2026-12-05T04:00:00Z
based_on: ["paper:an2026_exsim3_2d3d_pruning", "paper:yu2026_sparsegraphi2p_consistencyguided_hypothesis", "paper:liu2026_crosscoordinate_pruning"]
target_gaps: []
tags: ["freereg", "training-free", "scale", "fcgf", "descriptor"]
---

# FreeReg 多分辨率源侧几何描述子

**stage:** `rejected`  ·  **outcome:** `negative`

## Thesis
FCGF 的输入是 `floor(pc/v)`，所以“源点云乘 ζ、体素不变”等价于“点云不变、体素 v/ζ”：源侧几何描述子的有效分辨率是一个未搜索的自由度。用三档 ζ=(1.0,0.8,1.25) 重算冻结 FCGF，回填到同一批关键点；匹配用距离表 `D(i,j)=min_k d(i,k,j)` 做双向互选；`k*` 只记录，不改源三维坐标、不改剪枝/求解器。它是 Ex-Sim3“保留多个尺度解释”的候选生成层迁移。

## Key evidence
- 24 对困难样本（3DMatch 12 + ScanNet 12，均为原版池缺失/失败对；与 60 对回归集重叠 0）。
- 3DMatch：multi 2/12、top1 0.1095，最好固定参照 orig/fix100 0.1185（Δ−0.0090）；multi IR 0.268 对 0.141、真对应 41 对 31。
- ScanNet：multi 2/12、top1 0.1908、IR 0.338，最好固定参照 fix080 0.2031（Δ−0.0123）；union 4/12、IR 0.360、真对应 167。
- randres top1 0.1076/0.1871，multi 只高 0.0018/0.0037；union 无唯一天然 top1。
- 原档恢复：orig 与 fix100 的剪枝后边集合 24/24 完全一致、top-1 也一致；ScanNet 成功数 2/12 对 3/12 的差异来自 Open3D RANSAC 未固定随机源。
- 首版 ScanNet 目标扩散特征误用源图尺寸（1296×968 vs 640×480），修正后重跑；旧 IR 0.154/0/12 作废。

## Why rejected
预声明门槛“两库 top1 均 ≥ 最佳固定档位 +0.01 且 IR 不降”两库都没过；按协议停止，不进入 60 对。3DMatch 上 multi 的 IR/真对应更高但 top-1 未过线；ScanNet 上 IR 从 0.372 掉到 0.154、真对应 126→18。24 对分析用困难集最高固定档作诊断参照，未执行协议里的开发集 B*；阴性只适用于本实现与本困难集，不外推为多分辨率描述子家族无效。

## Connections
`paper:an2026_exsim3_2d3d_pruning` · `paper:yu2026_sparsegraphi2p_consistencyguided_hypothesis` · `paper:liu2026_crosscoordinate_pruning` · [逐对应尺度一致性剪枝](freereg-scale-consistency-prune.md)

## Artifacts
- 提案/计划/结果：`refine-logs/FINAL_PROPOSAL_20261205_exsim3_transfer.md`、`refine-logs/EXPERIMENT_PLAN_20261205_multires.md`、`refine-logs/EXPERIMENT_RESULTS_20261205_multires.md`
- 代码：`freereg_multires/`
- 输出：`output/freereg_multires/run24_score/`
