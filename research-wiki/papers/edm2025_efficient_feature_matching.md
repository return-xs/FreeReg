---
type: paper
node_id: paper:edm2025_efficient_feature_matching
title: "EDM: Efficient Deep Feature Matching"
authors: ["待补"]
year: 2025
venue: "ICCV 2025"
external_ids:
  arxiv: "2503.05122"
  doi: null
  s2: null
tags: ["matching", "subpixel", "refinement", "trained"]
added: 2026-11-30T13:15:00Z
---

# EDM: Efficient Deep Feature Matching

## One-line thesis
无检测器匹配流水线，用轻量双向轴回归头在精修阶段预测亚像素级对应。

## Method (from abstract/summary)
- detector-free 粗匹配后接精修。
- 双向轴回归头输出亚像素级对应，降低量化误差。

## Relevance to This Project
- 直接说明“亚像素精修”是匹配层的有效杠杆；但 EDM 是训练式网络，不能直接移植。
- 若做免训练稠密/亚像素重定位，可把“轴回归/局部峰值 + 亚像素插值”作为结构参考。

## Limitations
- 需要训练权重与匹配专用数据；与本项目冻结特征空间不一致。

## Source
- https://arxiv.org/abs/2503.05122
