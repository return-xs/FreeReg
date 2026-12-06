---
type: paper
node_id: paper:refine2026_refiner_splatting
title: "ReFineR: Single image to dense point cloud registration at pixel level with point splatting"
authors: []
year: 2026
venue: "arXiv 2026"
external_ids:
  arxiv: "2611.16583"
  doi: null
  s2: null
tags: ["i2p", "splatting", "fine-registration"]
added: 2026-12-03T19:00:00Z
---

# ReFineR: Single image to dense point cloud registration at pixel level with point splatting

## One-line thesis
在已有粗位姿的前提下，用点溅射渲染把单张图像与稠密点云做像素级精配准，专门消除几像素的重投影残差。

## Problem / Gap
机器人上相机与激光的时间不同步、机械振动和点云重建误差会让标定后的粗位姿仍有数像素残差，在中距离变成分米级几何偏差，影响跨模态监督、纹理映射和标签迁移。

## Method
离线框架：用点溅射（point splatting）把点云渲染成与图像对齐的稠密表示，在像素级建立图像—点云对应并优化位姿；面向“已有大致位姿”的精修场景。

## Key Results
摘要层面报告在单图—稠密点云上把像素级重投影误差显著压低；具体数值需读全文核实。

## Assumptions
已有一个误差有限的粗位姿；点云足够稠密；离线允许较慢的优化。

## Limitations / Failure Modes
不是全局位姿估计；粗位姿落错盆地时无法救回。也没有回答“稠密点云缺失区域如何评分”。

## Reusable Ingredients
点溅射渲染器（软投影、可微、密度自适应）；像素级对应与位姿精修的闭环比硬 z-buffer 更稳定。

## Open Questions
把点溅射换进我们的渲染评分后，稀疏激光（KITTI 远处）和室内稀疏点云的评分方差是否下降？软渲染能否同时给出每像素可见性，用于遮挡建模？

## Relevance to This Project
与本项目“单图 + 点云 + 渲染评分”最接近的近期工作。差异：它假设粗位姿可靠，我们的大量失败是粗位姿落错盆地；它做精修，我们需要“补候选 + 评分”。可直接借用其溅射渲染模块作为评分头。

## Source
- https://arxiv.org/abs/2611.16583
