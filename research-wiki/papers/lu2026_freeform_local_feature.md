---
type: paper
node_id: paper:lu2026_freeform_local_feature
title: "Toward Free-Form Local Feature Matching"
authors: ["Xiaoyong Lu", "待补"]
year: 2026
venue: "IEEE TPAMI 2026"
external_ids:
  arxiv: null
  doi: null
  s2: null
tags: ["matching", "position-agnostic", "trained"]
added: 2026-11-30T13:15:00Z
---

# Toward Free-Form Local Feature Matching

## One-line thesis
把匹配器与位置先验解耦：位置无关编码器 + 参数无关解码器，面向自由形态的局部特征匹配。

## Method (from summary)
- position-agnostic encoder 去掉对固定网格/位置的依赖。
- parameter-free decoder 做匹配解码。

## Relevance to This Project
- 与本项目“关键点在固定 14×15 网格、匹配位置粗糙”的瓶颈直接相关；但论文是训练式方法。
- 可借鉴“位置无关”思想：把匹配从网格单元解耦，评估连续位置；但需要重新训练编码器，不符合免训练约束。

## Limitations
- 训练式；未验证跨 RGB-深度模态。

## Source
- 检索摘要（IEEE TPAMI 2026）；卷期/DOI 待补。
