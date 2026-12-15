---
type: paper
node_id: paper:degeneracy2025_field_analysis
title: "Informed, Constrained, Aligned: A Field Analysis on Degeneracy-Aware Point Cloud Registration in the Wild"
authors: ["待补"]
year: 2025
venue: "IEEE Transactions on Field Robotics"
external_ids:
  doi: "10.1109/TFR.2025.3576053"
tags: ["degeneracy", "point-cloud-registration", "observability", "field-robotics"]
added: 2026-12-14T00:00:00Z
---

# Degeneracy-Aware PCR Field Analysis

## One-line thesis
系统评估“退化感知”点云配准：在几何退化环境（长走廊、隧道、平面主导）中，配准的某些自由度不可观测；需要检测退化方向并约束/回退，而不是盲信 ICP。

## Problem / Gap
- 在野外/结构化环境中，点云配准常因几何退化而产生沿退化方向的漂移，误差指标却看似很小。
- 现有方法缺少统一的退化检测与处理评测。

## Method / Formalism
- 退化检测：配准 Hessian/信息矩阵的特征值分析；最小特征值/条件数 → 弱可观测方向。
- 约束/回退：在退化方向加先验、降维、切换传感器/策略。
- 野外数据集上的 field analysis。

## Assumptions
- 局部线性化有效；退化由几何结构决定。
- 有点云重叠与初始位姿。

## Limitations / Failure Modes
- 主要针对 point-to-plane/ICP 的连续退化，不含离散对应歧义（重复结构交换）。
- 需要初始位姿；不是全局结构对应。
- 退化检测阈值需标定。

## Reusable Ingredients
- **连续退化 = 信息矩阵零空间** 的标准做法，可直接用于我们的 constraint Jacobian。
- 评测口径：按退化方向分解误差，而不是只看 RRE/RTE 均值。
- “检测到退化后约束/弃配”的工程原则。

## Relevance to This Project
证明“退化/可辨识性”在配准中已是公认问题，我们不能把“检测退化”本身当首创。差异化：我们把它扩展到**结构元素对应选择**与**离散 automorphism 歧义**，并用 rank/circuit 驱动对应搜索，而不是仅在 ICP 后处理。论文需引用此类工作，避免被审稿人指为重复。

## Source
- DOI: 10.1109/TFR.2025.3576053
