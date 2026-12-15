---
type: paper
node_id: paper:strlpose2024_dual_graph
title: "Str-L Pose: Integrating Point and Structured Line for Relative Pose Estimation in Dual-Graph"
authors: ["Zherong Zhang", "Chunyu Lin", "Shujuan Huang", "Shangrong Yang", "Yao Zhao"]
year: 2024
venue: "arXiv 2024"
external_ids:
  arxiv: "2408.15750"
  doi: null
  s2: null
tags: ["相对位姿", "结构化线", "双图", "学习式"]
added: 2026-12-15T00:00:00Z
---

# Str-L Pose: Integrating Point and Structured Line for Relative Pose Estimation in Dual-Graph

## One-line thesis

把点特征与结构化线段放进双图网络（Geometric Correspondence Graph + Feature Weighted Fusion），用图神经网络聚合几何/视觉特征做相对位姿估计。

## Problem / Gap

- 点匹配外点多、单靠点对应位姿不稳；线段提供额外几何约束，但如何与点联合利用尚不充分。

## Method

学习式双图：点和结构化线段作为节点，网络学习对应与特征加权融合，输出位姿。训练于 DeMoN / KITTI Odometry。无训练-free 结论；结构与我们的“边交点角点图”不同（它是线段端点/结构化线）。

## Key Results

- 论文声称在 DeMoN/KITTI 与 SOTA 竞争；未在 I2P 验证。

## Assumptions

- 需要训练；图象线段可稳定提取；两视图重叠/场景动态可控。

## Limitations / Failure Modes

1. 未解决：跨模态、单目深度偏差、无纹理点云；未报告图节点缺失/重复结构消歧。
2. 回避：学习图对应的泛化/可解释性；FPS 不是主指标。
3. 失效场景：线段稀疏/重复、低纹理、跨域。
4. 失败条件：训练分布外、线段提取错误比例高时图消息传递放大错误。

## Reusable Ingredients

- “点+线方向联合约束”的设计动机；但我们 training-free，用几何二阶一致性 + 鲁棒残差实现。
- 双图（对应图 + 特征图）概念可对照：我们的图是结构边-角点图，非学习特征图。

## Open Questions

- 点位置与线方向联合残差的相对权重如何按方差确定？
- 线方向在单目深度相干偏差下是否比点位置更可靠？

## Claims

- 点-线联合双图学习相对位姿有竞争力（证据强度：弱-中；仅论文自报，未复现）。

## Connections

与 `graffmatch2022_lines_planes_graph`、`tim2025_edges_normals` 同属线/几何约束位姿估计。

## Relevance to This Project

- 借鉴点+方向联合约束；不采用其学习式双图/训练。
- 最小改造：training-free 结构边-交点图，点残差+无向方向软残差，协方差归一化。
