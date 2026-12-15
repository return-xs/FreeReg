---
type: paper
node_id: paper:eepnet2024_edge_pixel
title: "EEPNet: Efficient Edge Pixel-based Matching Network for Cross-Modal Dynamic Registration between LiDAR and Camera"
authors: ["待补"]
year: 2024
venue: "arXiv 2409.19305"
external_ids:
  arxiv: "2409.19305"
  doi: null
tags: ["edge-based", "image-lidar", "registration", "trained"]
added: 2026-12-14T00:00:00Z
---

# EEPNet

## One-line thesis
把点云投影成反射率图以缩小模态差，再用**边缘像素**做特征匹配和高效匹配优化层，实现实时 LiDAR-相机配准。

## Problem / Gap
- 跨模态差异大、计算开销高；点云在相机视场内空间信息有限时性能下降。
- 稠密匹配慢；边缘像素更稀疏、更快。

## Method
点云→反射率投影 → 边缘像素匹配 → 高效匹配优化层 → 位姿。

## Assumptions
- 点云有反射率；边缘像素提供足够约束。
- 训练式。

## Limitations / Failure Modes
- 依赖反射率；无色点云不适用。
- 边缘稀疏时约束不足；动态场景/遮挡未充分处理。

## Reusable Ingredients
- “点云投影 + 边缘像素匹配”的工程路线。
- 边缘稀疏性对速度有利，但对位姿可观测性有风险，需要条件数/覆盖率门控。

## Relevance to This Project
外部证据：边缘像素匹配是公认的加速/提精路线；但它是训练式且依赖反射率。我们的设定是无色点云 + 单张 RGB + 无训练，因此只能把边缘当**锚定/验证**，不能当唯一匹配源。

## Source
- https://arxiv.org/abs/2409.19305
