---
type: paper
node_id: paper:linepose2019_line_based
title: "Line-based Camera Pose Estimation in Point Cloud of Structured Environments"
authors: ["待补"]
year: 2019
venue: "arXiv 1912.05013"
external_ids:
  arxiv: "1912.05013"
  doi: null
tags: ["line-based", "vanishing-point", "training-free", "structured"]
added: 2026-12-14T00:00:00Z
---

# Line-based Camera Pose Estimation in Point Cloud of Structured Environments

## One-line thesis
在无纹理结构化点云中，用**消失点 + 3D 平行线**枚举可行旋转，再用假设检验估 2D-3D 线对应与平移，最后非线性优化；全程几何、无训练。

## Problem / Gap
- 无纹理点云缺少可匹配的局部描述子；稠密 2D-3D 配准在结构化环境（重复墙/平行线）中歧义大。
- 需要不依赖纹理的 2D-3D 配准。

## Method
1. 图像消失点 + 点云 3D 平行线 → 所有可行相机旋转；
2. 假设检验：对每个旋转，估 2D-3D 线对应与平移；
3. 用对应一致性选最佳旋转；
4. 所有线对应做非线性优化精化位姿。

## Assumptions
- 场景有主导平行线/消失点（结构化环境）。
- 点云线特征可稳定提取；图像线可检测。

## Limitations / Failure Modes
- 非结构化/曲线场景失效；线提取在遮挡/短边下不稳。
- 需要 2D-3D 线对应；重复平行线仍有歧义。
- 尺度：点云米制、图像无深度；该方法假设已知/可估平移尺度（需读全文确认）。

## Reusable Ingredients
- **Track B 的直接模板**：消失点/平行线枚举旋转 + 假设检验定对应/平移 + 线残差精化。
- “旋转候选离散化 + 数据验证”的选择方式，可避免平面偏移定尺度的病态。

## Relevance to This Project
如果要把“结构图粗位姿”做成真正 training-free 的方法，这是最接近的经典路线。差异：我们的源侧只有单目深度（尺度未知）、目标是无色点云，且要与冻结匹配器提案合并；尺度必须显式估，不能假设已知。

## Source
- https://arxiv.org/abs/1912.05013
