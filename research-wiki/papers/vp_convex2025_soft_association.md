---
type: paper
node_id: paper:vp_convex2025_soft_association
title: "Convex Relaxation for Robust Vanishing Point Estimation in Manhattan World"
authors: ["Anonymous (arXiv)"]
year: 2025
venue: "arXiv 2505.04788"
external_ids:
  arxiv: "2505.04788"
  doi: null
  s2: null
tags: ["消失点", "软关联", "凸松弛", "无阈值"]
added: 2026-12-12T00:00:00Z
---

# Convex Relaxation for Robust Vanishing Point Estimation in Manhattan World

## One-line thesis

把"线—消失点关联"与"消失点位置"**联合**求解，用截断多选误差实现**软关联**，避免先硬分组的阈值。

## Problem / Gap

- 传统做法先按阈值把线分给三个 VP，再估计 VP；分组一错，VP 就错；
- 全局最优的搜索代价大；
- 为什么难：关联与参数互相依赖（鸡生蛋）。

## Method

输入线段 → 截断多选误差（每条线可"软"地属于某个 VP 或判为外点）→ 原问题化为 QCQP → 凸松弛求解 →
同时得到 VP 位置与线的软关联。

## 对我们的直接启发

1. **软关联替代硬阈值**正是用户第 1 点：不要用"对边比>1.30"这种规则判一个四边形合不合法，
   而是让"它属于结构模型"的程度是**连续的**（残差越小权重越大），并与模型参数联合估计。
2. 我们的结构模型可以是：两桶竖直棱共享重力方向 + 顶面共享水平面 + 墙上边共享水平消失点。
   一个歪掉的四边形在联合估计里会被拉向模型，而不是被阈值判死。

## Limitations

- 需要至少 2-3 条线才能定 VP；我们的场景有 4 条可靠竖棱 + 墙-地线，够用。

## 对应我们的哪个实验

E57（软关联 + 结构模型联合估计）。
