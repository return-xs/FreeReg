---
type: paper
node_id: paper:pharmacophore1997_clique
title: "Clique-Detection Algorithms for Matching Three-Dimensional Molecular Structures"
authors: ["待补"]
year: 1997
venue: "Journal of Molecular Graphics and Modelling"
external_ids:
  doi: "10.1016/S1093-3263(97)00089-2"
tags: ["pharmacophore", "clique", "geometric-matching", "chemoinformatics"]
added: 2026-12-14T00:00:00Z
---

# Clique-Detection for 3D Molecular Matching

## One-line thesis
把 3D 分子/药效团匹配写成**带几何兼容边的关联图最大 clique**：节点=候选原子/特征对应，边=距离/角度兼容，clique=互相一致的一一对应集合；用 clique 检测找最优叠加。

## Problem / Gap
- 3D 结构匹配是组合爆炸；需要在不依赖序列的情况下找一致对应。
- 药效团是少量 3D 特征点 + 几何约束，天然适合图/ clique 形式化。

## Method / Formalism
- 关联图：每个候选特征对 (i,j) 为节点；若两对的距离/角度差在容差内则连边。
- 最大 clique = 最大互相兼容的对应集（隐式一一对应）。
- 分支定界/回溯检测；clique 大小/权重作为匹配分数。
- 几何哈希（Lamdan & Wolfson）是其近亲：用不变量索引假设。

## Assumptions
- 特征点可检测；几何约束（距离/角度）在容差内稳定。
- 刚性变换；无部分匹配时 clique 覆盖全部。

## Limitations / Failure Modes
- 关联图规模 O(n²)，clique NP-hard；需要剪枝。
- 容差敏感：噪声大时兼容边爆炸或真对应断边。
- 只给对应，不给不确定性/尺度（分子无尺度）。

## Reusable Ingredients
- **关联图 + clique** 是把“成对兼容”提升为“全局一一一致”的经典机制，适合我们的平面/折棱候选对应。
- 允许部分匹配：最大权 clique 而非最大 clique；未匹配元素留在外面。
- 几何不变量索引假设，避免全枚举。

## Relevance to This Project
与蛋白对齐互补：DALI 给“元素级结构签名 + 全局对齐”，clique 给“离散对应的组合求解”。我们的结构图匹配可借鉴关联图/最大权 clique，但需处理连续位姿（clique 后解 Sim(3)）与尺度。论文可把它作为“对应一致性”的跨学科方法学来源。

## Source
- DOI: 10.1016/S1093-3263(97)00089-2
