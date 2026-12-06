---
type: paper
node_id: paper:halperin2026_founref_metric_refinement
title: "FounRef: Robust, Structure-Preserving, and Fast Metric Refinement of Frozen Monocular Foundation Priors with Sparse Anchors"
authors: ["Dan Halperin", "Mirko Mählisch"]
year: 2026
venue: "arXiv"
external_ids:
  arxiv: "2609.29224"
  doi: null
  s2: null
tags: ["depth", "training-free", "metric-alignment", "anchors"]
added: 2026-11-30T20:05:00Z
---

# FounRef: Robust, Structure-Preserving, and Fast Metric Refinement of Frozen Monocular Foundation Priors with Sparse Anchors

## One-line thesis
对冻结单目深度先验做训练无关的米制细化：全局对数深度鲁棒标定 → 用局部参考面剔除坏锚点 → 在图像位置+对数深度网格上用双边拉普拉斯求平滑修正场。

## Problem / Gap
单目基础模型的深度有尺度/偏移和空间非均匀误差；全局仿射对齐会在表面边界与遮挡处失败，且稀疏锚点可能跨传感器错配。

## Method
全局 `log D = α log D_prior + β` 鲁棒拟合；锚点按与局部参考面的对数差阈值剔除；局部修正为纯 shift 场 `log D(x)=log D_cal(x)+b(x)`，能量 `Σ w_i (b(u_i)-t_i)^2 + λ bᵀLb`，L 为图像位置+对数深度的双边拉普拉斯，半分辨率 PCG，约 14 ms。

## Key Results
摘要/网页层面报告最高 24% 深度误差下降、92% 表面法向噪声下降，KITTI/nuScenes/Waymo/GOOSE/NYU；速度约 14 ms。

## Assumptions
锚点是可靠的米制三维点，且与相机几何一致；先验本身没有大面积缺失。

## Limitations / Failure Modes
受先验质量限制，无法恢复先验完全缺失的几何；锚点错配会污染校正（论文用参考面验证来缓解）。

## Reusable Ingredients
对数深度全局标定、锚点一致性验证、双边拉普拉斯平滑修正场、半分辨率求解。

## Open Questions
当“锚点”来自匹配与一个可能错误的初始位姿时，锚点误差与失败相关，是否还能用？本项目的原型显示不能。

## Links
- https://arxiv.org/abs/2609.29224
