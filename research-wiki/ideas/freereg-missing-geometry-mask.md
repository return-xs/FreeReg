---
type: idea
node_id: idea:freereg-missing-geometry-mask
title: "FreeReg 几何缺失融合修正"
stage: proposed
outcome: pending
added: 2026-11-30T03:38:29Z
based_on: ["paper:wang2023_freereg_imagetopoint_cloud"]
target_gaps: []
tags: ["freereg", "training-free", "fusion"]
---

# FreeReg 几何缺失融合修正

**stage:** `proposed`  ·  **outcome:** `pending`

## Thesis
双方几何有效才加入几何距离，否则只算扩散距离并恢复有效分支总权重。

## Key risks
工程基线而非创新；可能退化为扩散匹配，尚未实验。

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

