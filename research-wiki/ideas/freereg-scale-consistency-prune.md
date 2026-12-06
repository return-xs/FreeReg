---
type: idea
node_id: idea:freereg-scale-consistency-prune
title: "FreeReg 逐对应尺度一致性剪枝"
stage: proposed
outcome: pending
added: 2026-11-30T07:56:00Z
based_on: ["paper:an2026_exsim3_2d3d_pruning", "paper:chen2022_sc2pcr_second_order"]
target_gaps: []
tags: ["freereg", "training-free", "scale", "pruning"]
---

# FreeReg 逐对应尺度一致性剪枝

**stage:** `proposed`  ·  **outcome:** `pending`

## Thesis
在原 dg 互选之后、原位姿之前，用距离比投票估尺度、按尺度兼容图取一致子集并缩放源点，再交原带尺度求解；只改一处，无训练。直接针对“源侧 ZoeDepth 三维点逐点尺度不一致”这一候选瓶颈。

## Key risks
- 已发表在 Ex-Sim(3)-Reg（ECCV 2026），只能算工程移植/变体，不是算法创新。
- 尺度投票在假边占多数时会被带偏；贪心子集对种子与带宽敏感。
- 只读小试的 4/7 恢复同时改变了尺度、局部几何与噪声，归因需靠三臂消融拆开。
- 与 [二阶空间兼容对照](freereg-sc2-compatibility-control.md) 的关系：SC²-PCR 假设刚体兼容，伪三维会破坏它；本想法把“刚体兼容”放宽为“某个尺度下的兼容”。

## Connections
`paper:an2026_exsim3_2d3d_pruning` · `paper:chen2022_sc2pcr_second_order` · `paper:yu2026_sparsegraphi2p_consistencyguided_hypothesis`
