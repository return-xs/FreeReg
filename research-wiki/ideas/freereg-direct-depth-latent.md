---
type: idea
node_id: idea:freereg-direct-depth-latent
title: "FreeReg 目标深度一步取特征"
stage: piloted
outcome: mixed
added: 2026-11-29T14:50:06Z
based_on: ["paper:tang2023_emergent_correspondence_from", "paper:wang2023_freereg_imagetopoint_cloud"]
target_gaps: []
tags: ["freereg", "training-free"]
---

# FreeReg 目标深度一步取特征

**stage:** `piloted`  ·  **outcome:** `mixed`

## Thesis
观测深度编码后按原时刻直接加噪，一次冻结特征前向替代二十步反向采样和未使用的最终解码。

## Key risks
目标分支显著省时但 KITTI-DC 留出内点率下降 12.87 个百分点并触发人为预设停线；不替换默认、不扩量、不作统计显著性主张。

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

