---
type: paper
node_id: paper:edgeregnet2025_edge_multimodal
title: "EdgeRegNet: Edge Feature-based Multimodal Registration Network between Images and LiDAR Point Clouds"
authors: ["待补"]
year: 2025
venue: "arXiv 2503.15284"
external_ids:
  arxiv: "2503.15284"
  doi: null
tags: ["edge-based", "image-lidar", "registration", "trained"]
added: 2026-12-14T00:00:00Z
---

# EdgeRegNet

## One-line thesis
用边缘信息替代稠密像素/点特征做图像—LiDAR 配准：先提两侧边缘，再在边缘上建立跨模态对应并解位姿，避免下采样带来的精度损失。

## Problem / Gap
- 现有 2D-3D 配准依赖高维跨模态特征相似度，计算量大，必须下采样点云/图像，精度受损。
- 不同模态的特征提取器带来域差异，需要额外技巧弥合。

## Method
边缘检测/边缘特征 → 边缘像素-点对应 → 鲁棒位姿估计。具体网络结构与训练细节需读全文。

## Assumptions
- 边缘在两侧都可检测且可对应。
- 训练式（有任务内监督）。

## Limitations / Failure Modes
- 边缘对应身份歧义（重复结构、纹理边）未解决。
- 训练式，跨数据集泛化未知。

## Reusable Ingredients
- “在边缘上而不是在稠密像素上建立对应”的动机与我们的结构锚定一致。
- 可作为“边缘通道有效”的外部证据，但不能作为 training-free 方案。

## Relevance to This Project
与本文的“结构边锚定”最接近的**训练式**工作；差异：我们不做任务训练，且不把边缘当唯一匹配源，而是把冻结匹配器的对应锚定到边缘，避免身份歧义。

## Source
- https://arxiv.org/abs/2503.15284
