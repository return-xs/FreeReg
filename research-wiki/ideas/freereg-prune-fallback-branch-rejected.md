---
type: idea
node_id: idea:freereg-prune-fallback-branch-rejected
title: "FreeReg 剪枝回退与分支仲裁（评估后不立项）"
stage: rejected
outcome: negative
added: 2026-11-30T12:35:00Z
based_on: ["idea:freereg-scale-consistency-prune", "idea:freereg-depth-correction-rejected"]
target_gaps: []
tags: ["freereg", "training-free", "matching", "pruning", "rejected"]
---

# FreeReg 剪枝回退与分支仲裁（评估后不立项）

**stage:** `rejected`  ·  **outcome:** `negative`

## Thesis
已接受候选 `DA3 + 尺度一致性剪枝 τ=0.3` 内点率高但仍有失败帧对。尝试两件事：用推理时可见信号决定何时回退到原匹配；或在匹配层做逐查询分支仲裁/分支一致性过滤。

## Evidence
- 60 对（开发 32 + 历史留出 28），每臂 3 次重复运行取多数：原匹配 55/60、标准内点率 75.8%；剪枝 55/60、88.7%。
- 剪枝剪坏的 ScanNet 9→10（保留比例 .27、尺度 .932、夹角 2.9°）与剪枝救回的 26→27（.12、1.09、夹角 8.6°–10.9°）方向相反；七种事前闸门没有一种净增成功数，救 9→10 的阈值必触发 26→27。事后组合「比例<.30 且夹角<5°」可到 56/60，但属看过数据后的构造，不能冻结或泛化。夹角随 Open3D 采样抖动。
- 分支仲裁（裕量加权/min/max）在开发三库内点率下降 2–25 点；单支持一致性 +3.6/0/+1.7 点，但删 43/48/41% 边；等边预算下 ΔIR −2.3/−9.5/+3.1 点，无证据表明选得更准；与剪枝叠加时 KITTI 丢 1 对、ScanNet 丢 2 对。
- 分支候选扩展：并集增加匹配与正确数但降内点率；交集 k=5 提高 KITTI/3DMatch 内点率（+5.2/+2.8 点）但匹配数减半、3DMatch 丢 1 对；无一臂同时满足成功数不降、内点率升、失败救回。
- 等边预算下剪枝本身在 3DMatch/ScanNet 仍 +9.1/+8.1 点，KITTI −1.6 点：KITTI 的内点率提升主要来自删边。

## Key risks
- 单种子 RR 有 ±1 噪声；一致性带来的匹配数骤降会让 RANSAC 退化，不能把失败全归因于信号。
- 内点率的分母效应必须用等边预算或绝对真边数才能与“选得更准”区分。

## What would change the decision
有独立于当前匹配的几何约束（结构锚点、粗位姿/区域检索）能在剪枝前识别坏子集；或后端改为对极少边仍稳健的求解器，使一致性过滤不会因边数过少退化。

## Connections
`idea:freereg-scale-consistency-prune` · `idea:freereg-depth-correction-rejected`
