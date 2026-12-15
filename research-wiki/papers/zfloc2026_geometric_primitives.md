---
type: paper
node_id: paper:zfloc2026_geometric_primitives
title: "Z-FLoc: Zero-Shot Floorplan Localization via Geometric Primitives"
authors: ["Ayumi Umemura", "Toshinori Kuwahara", "Marc Pollefeys", "Daniel Barath"]
year: 2026
venue: "arXiv 2606.04788"
external_ids:
  arxiv: "2606.04788"
  doi: null
tags: ["geometric-primitives", "zero-shot", "minimal-solver", "floorplan", "training-free"]
added: 2026-12-14T00:00:00Z
---

# Z-FLoc

## One-line thesis
零样本楼层平面定位：从单目 3D 重建的 **BEV 投影**中提取主导几何基元（直线、圆），用专用**最小解算器 + 鲁棒估计**与楼层平面图匹配；不需要重训练、跨环境固定超参。

## Problem / Gap
- 相机观测与楼层平面图之间存在严重域差；现有方法靠数据驱动学习，需大规模训练与逐环境重训。
- 人造环境中的主导几何基元（线/圆）是 appearance-invariant 的结构约束，可跨环境复用。

## Method
1. 单目 3D 重建 → BEV 投影。
2. 提取主导直线与圆（几何基元）。
3. 与楼层平面图做基于最小解算器的假设生成。
4. 鲁棒估计框架选解/精化。
5. 单一超参集跨数据集；代码将开源。

## Assumptions
- 有楼层平面图（2D 地图），且重力/尺度可用（BEV 度量化）。
- 场景以直线/圆为主（Manhattan/规则建筑）。
- 单目重建的 BEV 几何足够准。

## Limitations / Failure Modes
- **2D 平面图 + 重力对齐 BEV**：不是 3D 点云 6-DoF 配准；平面图给出强先验。
- 只建模线/圆，不含平面区域、折棱、交点图；对非规则/曲线结构弱。
- 尺度/重力依赖重建与平面图约定；不是未知尺度 Sim(3)。
- 摘要未讨论歧义/可辨识性；重复结构可能仍失败。

## Reusable Ingredients
- **“几何基元 + 最小解算器 + 鲁棒估计”**的训练-free范式，可直接迁移到平面/折棱/交点。
- 固定超参跨环境的评测思路。
- 最小解算器的设计思想：用少量结构对应生成假设，再用一致集验证。

## Relevance to This Project
证明“零样本几何基元配准”在 2026 已是现实，但局限于 2D 楼层平面图。我们的差异：3D 结构元素图、6-DoF + 未知尺度、原始点云、无地图/无重力先验，并补上可辨识性理论。Z-FLoc 是我们“训练-free”主张的最强先例，不能把“几何基元 + 最小解”当首创。

## Source
- https://arxiv.org/abs/2606.04788
