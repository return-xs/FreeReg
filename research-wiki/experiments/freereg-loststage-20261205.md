---
type: experiment
node_id: exp:freereg-loststage-20261205
title: "FreeReg 逐阶段诊断：真对应在哪一步消失"
idea_id: "idea:freereg-multires-source-descriptor"
verdict: no
confidence: high
date: "2026-12-05"
hardware: "1× RTX 4090（缓存特征，CPU/GPU 混合）"
duration: "约 20 分钟"
provenance: ""
added: 2026-12-05T04:54:35Z
tags: ["freereg", "diagnostic", "candidate-pool", "ranking"]
---

# FreeReg 逐阶段诊断：真对应在哪一步消失

**verdict:** `no`  ·  **confidence:** `high`  ·  tests `idea:freereg-multires-source-descriptor`

## Metrics
24 对困难样本（3DMatch 12 + ScanNet 12），orig 宏平均：3DMatch 池 0.740、top1 0.1185、互选 0.0158、剪枝 0.0021；ScanNet 池 0.615、top1 0.1987、互选 0.0302、剪枝 0.0077。阶段分解：3DMatch 池缺 26.0%、池有但不在前16 45.7%、前16非首选 16.5%、互选丢 10.2%、剪枝丢 1.4%；ScanNet 38.5%/22.4%/19.2%/16.9%/2.2%。multi 未改变丢失阶段，top1 略低。

## Reasoning
最大损失在完整池有正确目标但排不进前16，以及池里没有可确认正确目标；互选/剪枝只占很小一部分。结论支持下一步改候选生成/描述子排序，不支持继续调 Ex-Sim3 剪枝或多分辨率。真值只用于标签；复现检查通过。

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

