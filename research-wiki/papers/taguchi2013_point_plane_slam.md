---
type: paper
node_id: paper:taguchi2013_point_plane_slam
title: "Point-Plane SLAM for Hand-Held 3D Sensors"
authors: ["Yuichi Taguchi", "Yong-Dian Jian", "Suresh Ramalingam", "Chen Feng"]
year: 2013
venue: "IEEE ICRA 2013"
external_ids:
  doi: "10.1109/ICRA.2013.6631318"
tags: ["point-plane", "SLAM", "plane-landmark", "degeneracy"]
added: 2026-12-14T00:00:00Z
---

# Taguchi et al. 2013 — Point-Plane SLAM

## One-line thesis
把平面作为 landmark 与点特征联合做 hand-held 3D SLAM：平面提供低参数、低噪声的几何约束，点到面/面到面残差参与位姿与地图优化；平面数据关联与退化是核心问题。

## Problem / Gap
- 纯点 ICP/视觉 SLAM 在无纹理、平面主导室内环境中约束不足、漂移。
- 平面是稳定、紧凑的几何基元，可作为 landmark 提供额外约束。

## Method
1. 从深度/RGB-D 提取平面；平面参数化（法向+偏移）与不确定性。
2. 平面数据关联（法向/偏移/支撑门控）。
3. 点位姿 + 平面 landmark 联合优化（点到面/面到面）。
4. 处理平面观测不完整/退化。

## Assumptions
- 有时序深度/点云；平面可持续观测。
- 平面参数化与关联阈值可标定。

## Limitations / Failure Modes
- 平面关联依赖初始位姿/最近邻；重复/平行平面歧义。
- 连续退化（平行/共面）需额外约束；无离散对应搜索/多模态输出。
- 时序 SLAM，不是单图 vs 独立点云的全局配准。

## Reusable Ingredients
- 平面 landmark 的参数化/协方差/关联门控；
- 连续退化（信息矩阵零空间）的标准处理；
- 点到面残差与鲁棒优化。

## Relevance to This Project
v2 的“平面约束 + Jacobian 秩/零空间”与之一脉相承，但我们的问题是**单图 vs 独立点云的全局结构对应**，且把对应搜索与多模态输出作为核心；Taguchi 的平面关联是时序最近邻，不解决重复结构的多模态。引用它可说明“平面约束/退化”不是新问题，差异化在对应搜索与可观测性后端。

## Source
- DOI: 10.1109/ICRA.2013.6631318
