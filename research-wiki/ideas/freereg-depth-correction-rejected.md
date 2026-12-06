---
type: idea
node_id: idea:freereg-depth-correction-rejected
title: "FreeReg 逐点深度校正（评估后不立项）"
stage: rejected
outcome: negative
added: 2026-11-30T20:05:00Z
based_on: ["paper:halperin2026_founref_metric_refinement", "paper:iros2025_testtime_metric_depth"]
target_gaps: []
tags: ["freereg", "training-free", "depth", "rejected"]
---

# FreeReg 逐点深度校正（评估后不立项）

**stage:** `rejected`  ·  **outcome:** `negative`

## Thesis
在 DA3 深度上估计一个平滑的逐区域对数深度修正场，再重解位姿，期望救回剩余失败对。

## Evidence
- 5 个剩余失败对中 3 个即使换成评测真值深度仍失败；2 个对深度敏感的对主要败在剪枝删掉真边。
- 平滑场/全局偏移/直接目标点替换三种原型在 60 个帧对上内点率与配准成功数完全不变；位姿误差变化混合，5 个失败对无一救回。
- 锚点来自匹配与初始位姿；初始位姿错时锚点也错，校正形成循环。

## Key risks
- 用同一匹配集做位姿后处理不会改变内点率，评价口径错配。
- FounRef 等方法的锚点前提（可靠米制三维点）在本项目失败帧对上不成立。

## What would change the decision
有与匹配独立的粗位姿/区域检索（约 <5°、<0.2 m），或目标深度能在图像分区内独立建立锚点。

## Connections
`paper:halperin2026_founref_metric_refinement` · `paper:iros2025_testtime_metric_depth` · `idea:freereg-scale-consistency-prune`
