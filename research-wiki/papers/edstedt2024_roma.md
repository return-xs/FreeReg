---
type: paper
node_id: paper:edstedt2024_roma
title: "RoMa: Robust Dense Feature Matching"
authors: ["Johan Edstedt", "Qiyu Sun", "Georg Bökman", "Mårten Wadenbäck", "Michael Felsberg"]
year: 2024
venue: "CVPR 2024"
external_ids:
  arxiv: "2305.15404"
  doi: null
  s2: null
tags: ["matching", "dense", "frozen-matcher", "uncertainty"]
added: 2026-11-30T13:25:00Z
---

# RoMa: Robust Dense Feature Matching

## One-line thesis
冻结的稠密匹配器，融合 DINOv2 特征与粗/细匹配，输出稠密对应与不确定性；推理即用，但需要预训练权重。

## Relevance to This Project
- 可作为“第二匹配源”：输出稠密对应和置信度，用来校准/过滤 FreeReg 的粗匹配。
- 不是免训练；跨 RGB-深度模态的零样本表现需先验证，且推理成本/显存可能超过三倍约束。

## Limitations
- 训练式权重；RGB-RGB 预训练，深度条件图像未验证。

## Source
- https://arxiv.org/abs/2305.15404
