---
type: paper
node_id: paper:asada1985_fixturing_kinematics
title: "Kinematic Analysis of Workpart Fixturing for Flexible Assembly with Automatically Reconfigurable Fixtures"
authors: ["Haruhiko Asada", "Andre By"]
year: 1985
venue: "IEEE Journal on Robotics and Automation"
external_ids:
  doi: "10.1109/JRA.1985.1087007"
tags: ["fixturing", "3-2-1", "screw-theory", "form-closure", "datum"]
added: 2026-12-14T00:00:00Z
---

# Asada & By 1985 — Workpart Fixturing Kinematics

## One-line thesis
用**旋量/约束**分析夹具定位：工件与夹具的接触约束构成 wrench 集合；判定完全约束/形封闭，并给出定位点配置与可重构夹具的运动学分析。制造中的 **3-2-1 定位原则**（3 点主基准平面、2 点次基准、1 点第三基准）是其直观特例。

## Problem / Gap
- 柔性装配需要自动重配置夹具；必须知道一组 locator 是否完全约束工件、是否过/欠约束。
- 需要不依赖试错的运动学判定。

## Method / Formalism
- 刚体瞬时运动用 twist ξ∈se(3)；每个接触/locator 施加 wrench w，约束 wᵀξ=0。
- 约束矩阵 W 的 rank 判定可动自由度；nullspace = 未被约束的运动。
- 形封闭/完全约束：wrench 正张成 R⁶；3-2-1 给出最小/经典 locator 组合。
- 定位误差传播与 locator 布局分析。

## Assumptions
- 刚体、理想接触、已知接触几何；locator 位置可配置。
- 准静态、无摩擦或已知摩擦锥。

## Limitations / Failure Modes
- 接触几何精确已知；感知场景中平面/线有噪声、部分观测。
- 形封闭是几何条件，不处理对应错误（wrong datum）。
- 3-2-1 依赖基准选择；重复/对称结构仍有离散歧义。

## Reusable Ingredients
- **结构元素 = datum locator**：平面提供 3 个约束（1 平移 + 2 旋转），线/点提供各自约束；组合 rank 判定位姿可辨识性。
- **nullspace = 歧义方向**：与我们的连续退化分析完全一致。
- **3-2-1 故事**：用最少结构元素定位刚体，直观解释为什么 3 个非平行平面（或 2 平面 + 1 线/点）能定姿。
- wrench/twist 线性化使 rank 分析可计算。

## Relevance to This Project
这是论文“机制故事”的最佳跨学科锚点：**把跨模态结构对应视为 datum 选择，把位姿求解视为 fixture 约束满足**。3-2-1 给审稿人一个一眼懂的直觉；wrench rank 给可辨识性理论；nullspace 解释此前 PnL 的切向自由。我们不需要照搬夹具设计，只借用其约束代数。

## Source
- DOI: 10.1109/JRA.1985.1087007
