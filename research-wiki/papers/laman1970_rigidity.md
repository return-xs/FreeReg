---
type: paper
node_id: paper:laman1970_rigidity
title: "On Graphs and Rigidity of Plane Skeletal Structures"
authors: ["Gerard Laman"]
year: 1970
venue: "Journal of Engineering Mathematics"
external_ids:
  doi: "10.1007/BF01534980"
tags: ["rigidity-theory", "graph", "DOF", "combinatorics"]
added: 2026-12-14T00:00:00Z
---

# Laman 1970 — Generic Rigidity of Plane Frameworks

## One-line thesis
平面 bar-joint framework 的一般位置刚性有纯组合刻画：n 个顶点需 2n−3 条边，且每个子图满足 e'≤2n'−3；满足者（Laman graph）一般位置刚性。

## Problem / Gap
- 判断一个杆系结构是否刚性，避免解非线性方程。
- 需要组合/图论判据。

## Method / Formalism
- 图 G=(V,E)，|V|=n；Laman 条件：|E|=2n−3 且任意子图 |E'|≤2n'−3。
- 等价于 (2,3)-sparsity matroid；pebble game 可在 O(n²) 判定。
- 3D 推广不成立（generic rigidity 无简单组合刻画；需 matroid/代数方法）。

## Assumptions
- 一般位置（无特殊共线/共面）；杆长约束精确。
- 2D。

## Limitations / Failure Modes
- 3D 不直接适用；感知场景常处特殊位置（共面、平行）。
- 不含噪声/外点/对应错误；不是配准算法。
- 只判定“是否刚性”，不给位姿。

## Reusable Ingredients
- **约束独立性 = matroid**：我们的 correspondence constraint rows 也构成线性 matroid；basis/circuit 语言与 Laman 一脉相承。
- 子图 sparsity 检查 → 检测“局部过约束/欠约束”的结构子集。
- pebble game 的增量独立性判定可用于快速 rank 维护。

## Relevance to This Project
为“约束 matroid”提供组合数学根基，但**不能直接套 Laman 条件**（我们是 3D 平面/线约束，不是 2D 杆长）。正确做法：用线性化 wrench 矩阵的 rank/独立性，把 Laman 作为“约束独立性决定可辨识性”的范式引用，并明确指出 3D 特殊位置的差异。审稿人若问“为什么不用 Laman”，答案是我们用的是 3D 线性 matroid + 特殊构型处理。

## Source
- DOI: 10.1007/BF01534980
