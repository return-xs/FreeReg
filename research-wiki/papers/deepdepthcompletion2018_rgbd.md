---
type: paper
node_id: paper:deepdepthcompletion2018_rgbd
title: "Deep Depth Completion of a Single RGB-D Image"
authors: ["Yinda Zhang", "Thomas Funkhouser"]
year: 2018
venue: "CVPR 2018"
external_ids:
  arxiv: "1803.09326"
  doi: null
  s2: null
tags: ["深度补全", "RGB引导深度", "遮挡边界", "法向"]
added: 2026-12-15T00:00:00Z
---

# Deep Depth Completion of a Single RGB-D Image

## One-line thesis

利用 RGB 图像预测稠密表面法向与遮挡边界，再和 RGB-D 相机的原始稀疏深度结合求解缺失深度；核心是 RGB 提供的法向/遮挡边界结构比直接深度插值更可靠。

## Problem / Gap

- 消费级 RGB-D 相机在反光/透明/明亮/远处表面缺失深度；直接 inpaint 填补会跨边界抹平。
- 难点：RGB 可提供表面法向与遮挡边界，但需要学习，且需与原始深度一致。

## Method

训练网络从 RGB 预测稠密表面法向和遮挡边界，然后作为几何先验与原始深度观测联合优化补全深度；在 ScanNet 类数据集上评估并做大量消融（输入、深度表示、损失、ICP/优化等）。

## Key Results

- 论文报告法向+遮挡边界引导明显优于直接深度 inpainting/不同输入（具体数字未抄录）。

## Assumptions

- 需要训练数据；RGB 与深度已配准同一视角；静态室内场景。

## Limitations / Failure Modes

1. 需要训练/数据；对未见场景、跨传感器泛化未知。
2. 训练后网络可能产生与真实几何不一致的法向/边界（hallucination）。
3. 失效：无纹理表面 RGB 无法预测边界/法向；反光/透明；RGB 与深度错位。
4. 失败条件：域外、相机标定误差、动态物体。

## Reusable Ingredients

- **RGB 引导深度结构**：RGB 提供遮挡边界与法向，深度提供尺度/几何；与本方案 Branch 2（RGB+DA3 为主帮助 target 深度边缘提取）思想一致。
- 但我们是 training-free，且还要反过来用 target 几何帮助 RGB；不能直接搬网络。

## Open Questions

- 无训练条件下，RGB 梯度/线段 + 已知深度/法向能否替代学习预测的遮挡边界？
- 如何防止 RGB 纹理/阴影假边界被当遮挡边界？需要几何支持门控。

## Claims

- RGB 法向/遮挡边界先验可显著改善单张 RGB-D 深度补全（证据强度：中；学习式）。

## Connections

与 `twinsurface2021_occlusion_depth_completion`、`modot2025_occlusion_boundary_depth`、`edgeextraction` 系列相关。

## Relevance to This Project

- Branch 2 的直接思想来源；迁移时只保留“RGB 提供结构边界/法向，深度提供尺度与观测支持”，用 training-free 过滤器实现，并显式保留 provenance/几何门控避免纹理/阴影假边。
