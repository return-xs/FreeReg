---
type: paper
node_id: paper:jermann2006_constraint_decomposition
title: "Decomposition of Geometric Constraint Systems: A Survey"
authors: ["Christophe Jermann", "Gilles Trombettoni", "Bertrand Neveu", "Pascal Mathis"]
year: 2006
venue: "International Journal of Computational Geometry & Applications"
external_ids:
  doi: "10.1142/S0218195906002105"
tags: ["geometric-constraint-solving", "CAD", "DOF", "rigidity", "decomposition"]
added: 2026-12-14T00:00:00Z
---

# Jermann et al. 2006 — Geometric Constraint System Decomposition

## One-line thesis
CAD/几何约束求解的系统综述：把约束系统分解为可独立求解的子问题（DR-planner、witness configuration、DOF/rigidity 分析），并给出 well-/under-/over-constrained 的判定框架。

## Problem / Gap
- 大规模几何约束系统直接数值求解不稳定、慢；需要结构分解。
- 需要判定系统是否约束充分（rigid）、欠约束（有连续解流形）或过约束（矛盾）。

## Method / Formalism
- 约束图：几何实体为节点，距离/角度/重合/平行等约束为边。
- 结构刚性/DOF 计数：Grübler/Kutzbach、Laman 图、pebble game；witness configuration 检测非一般位置退化。
- 分解：三角形/子图分解、DR-plan；对每个子系统独立求解再组合。
- 数值（Newton）、符号（Gröbner/吴方法）、区间/continuation 作为子求解器。

## Assumptions
- 约束是代数/几何等式；实体与约束类型有限。
- 一般位置假设之外需 witness 处理特殊/退化构型。

## Limitations / Failure Modes
- 主要针对 CAD 精确约束，不是含噪声的感知数据；不确定性与外点不在框架内。
- 3D 刚性判定比 2D 复杂（Laman 不直接推广），一般位置假设常不成立。
- 组合复杂度高；实时感知需裁剪。

## Reusable Ingredients
- **约束图 + DOF/rank 分析**：把结构元素对应写成约束块，判定位姿是否被确定。
- **欠约束 = 连续解流形**：正是平面/线对应的切向自由、单平面 3 DoF 等退化。
- **过约束/矛盾检测**：可用于拒绝错误结构对应。
- witness/退化检测思想：采样特殊构型验证 rank，而非只看一般位置。

## Relevance to This Project
这是“结构对应 → 位姿约束”最直接的形式化来源。我们把 CAD 的“精确约束系统”换成“带噪声的结构元素对应”，用约束矩阵的 rank/nullspace 做可辨识性分析；把 DR/分解思想用于把大结构图拆成可解子图（basis/circuit）。论文可引用它作为 DOF 分析的理论根基，而不必照搬其符号求解器。

## Source
- DOI: 10.1142/S0218195906002105
