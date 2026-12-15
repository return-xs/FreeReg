---
type: paper
node_id: paper:padloc2026_sparse_geometric
title: "PadLoc: Training-Free Floor-Plan Localization by Sparse Geometric Matching"
authors: ["Marian Bookhahn", "Frank Neumann"]
year: 2026
venue: "arXiv 2611.05172"
external_ids:
  arxiv: "2611.05172"
  doi: null
tags: ["training-free", "floorplan", "sparse-matching", "geometric", "bayes-filter"]
added: 2026-12-14T00:00:00Z
---

# PadLoc

## One-line thesis
训练-free 的楼层平面定位后端：保留可替换的深度前端，用**稀疏几何匹配**替代稠密 (x,y,θ) 位姿网格——主导墙面方向生成小候选集，masked NCC 评分自由空间，GMM Bayes 滤波 + 一致性读出解轨迹。

## Problem / Gap
- 楼层平面图便宜、持久、抗外观变化；但学习式深度方法要对每帧深度在稠密位姿网格上滤波，代价高。
- 需要训练-free、状态不随轨迹增长的稀疏后端。

## Method
1. 深度前端（可换）→ 观测自由空间。
2. 主导墙面方向 → 小规模位姿候选集。
3. masked normalized cross-correlation：观测自由空间 vs 平面图。
4. 移动位姿 GMM Bayes 滤波 + consensus readout 解码轨迹。
5. 与 UnLoc/F3Loc/Z-FLoc 比较；Bonn LiLocBench、Hilti。

## Assumptions
- 有楼层平面图；运动近似平面 (x,y,θ)；重力/尺度已知。
- 墙面方向主导且可检测。

## Limitations / Failure Modes
- **2D 平面运动 + 平面图**，不是 6-DoF 3D 配准；不处理未知尺度、倾斜、楼层间。
- 仍依赖深度前端质量；自由空间 NCC 对家具/动态遮挡敏感。
- 无结构元素图/对应理论；歧义处理靠 Bayes/consensus，非可辨识性分析。

## Reusable Ingredients
- “主导方向 → 小候选集 → 稀疏几何评分”的**降搜索空间**思路，可迁移到 3D 平面法向/Manhattan 框架。
- 训练-free 后端的模块化与状态紧凑性论证。
- 一致的评测口径（SR@1m 等）。

## Relevance to This Project
又一个训练-free 几何匹配的强先例，但任务是 2D 平面图定位。我们的贡献必须落在 3D 结构图对应 + 可辨识性，而不是“训练-free + 稀疏几何”本身。它提示我们：**用主导方向把连续旋转搜索离散化**是可行且必要的工程步骤。

## Source
- https://arxiv.org/abs/2611.05172
