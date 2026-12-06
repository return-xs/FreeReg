---
type: idea
node_id: idea:freereg-local-affine-refine-rejected
title: "FreeReg 局部仿射匹配精修（评估后不立项）"
stage: rejected
outcome: negative
added: 2026-11-30T13:20:00Z
based_on: ["idea:freereg-pnp-reprojection", "paper:edm2025_efficient_feature_matching"]
target_gaps: []
tags: ["freereg", "training-free", "matching", "refinement", "rejected"]
---

# FreeReg 局部仿射匹配精修（评估后不立项）

**stage:** `rejected`  ·  **outcome:** `negative`

## Thesis
PnP 诊断显示粗匹配像素中位偏差约 70 px。用每条匹配的 k=4 邻域拟合稳健二维仿射，预测目标像素并吸附到最近目标关键点，期望在不换特征、不训练的前提下修复这类像素偏差。

## Evidence
- 开发 32 对：PnP 30/32→29/32，三维—三维 30/32 不变；内点率三库降 2.3–2.9 点。
- 历史留出 28 对：PnP 27/28→25/28；内点率降 1.0–4.1 点。
- 60 对合计：PnP 57→54，三维—三维 55 不变。
- 修复 3DMatch 35→36（PnP 旋转 35.15°→约 10°），但改坏 ScanNet 9→10、26→27，3DMatch 13→18、44→45。
- 严格重投影内点选择器在 35→36 上两边都只有 1 条严格内点，无法选择；并集把匹配翻倍后也失败。

## Key risks
- 局部仿射拟合的是邻域平均位移，会移动本来可靠的匹配，破坏 PnP 的稳定支持。
- 轻量几何后处理无法区分“有偏差但大致正确”与“可靠”的匹配。

## What would change the decision
有像素级置信度（例如亚像素特征峰值、跨模态局部相关）能只对真正有偏差的匹配施加精修，并保持其余匹配不动。

## Connections
`idea:freereg-pnp-reprojection` · `paper:edm2025_efficient_feature_matching`
