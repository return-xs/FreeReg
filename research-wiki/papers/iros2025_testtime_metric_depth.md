---
type: paper
node_id: paper:iros2025_testtime_metric_depth
title: "A Simple yet Effective Test-Time Adaptation for Zero-Shot Monocular Metric Depth Estimation"
authors: []
year: 2025
venue: "IROS 2025"
external_ids:
  arxiv: null
  doi: null
  s2: null
tags: ["depth", "training-free", "test-time", "metric-alignment"]
added: 2026-11-30T20:05:00Z
---

# A Simple yet Effective Test-Time Adaptation for Zero-Shot Monocular Metric Depth Estimation

## One-line thesis
测试时用低分辨率 LiDAR 或 SfM+IMU 的三维点重标定 Depth Anything 的米制尺度，不微调模型；对稀疏深度噪声与标定误差做鲁棒处理。

## Problem / Gap
零样本单目米制深度在跨数据集时尺度不稳；微调会损失泛化。

## Method
摘要级：用稀疏三维点对预测深度做测试时重标定/对齐，保持模型冻结。

## Key Results
摘要级：报告在多个数据集上改善零样本米制深度，不牺牲泛化。

## Assumptions
有可信的稀疏三维锚点；锚点与图像几何对齐。

## Limitations / Failure Modes
同样依赖锚点质量；本项目里锚点来自可能错误的初始位姿，不满足前提。

## Reusable Ingredients
测试时重标定的鲁棒损失与噪声处理思路。

## Open Questions
无正式 DOI/全文，本轮只作机制参考。

## Links
- 检索来源：WebSearch（2025 IROS），未取得全文与 DOI
