---
type: paper
node_id: paper:hansen2019_sheaf
title: "Toward a Spectral Theory of Cellular Sheaves"
authors: ["Jakob Hansen", "Robert Ghrist"]
year: 2019
venue: "Journal of Applied and Computational Topology"
external_ids:
  doi: "10.1007/s41468-019-00038-7"
tags: ["sheaf-theory", "consistency", "spectral", "distributed"]
added: 2026-12-14T00:00:00Z
---

# Hansen & Ghrist 2019 — Cellular Sheaves

## One-line thesis
把网络上局部数据的**一致性**写成 cellular sheaf：每个节点/边带局部向量空间与限制映射；全局一致性由 sheaf Laplacian 的核/谱刻画，谱隙度量不一致程度。

## Problem / Gap
- 多智能体/传感器网络中，局部估计需全局一致；传统图 Laplacian 只能处理标量同质数据。
- 需要能表达异构局部状态与约束的拓扑工具。

## Method / Formalism
- Cellular sheaf：节点 stalk（局部状态空间）+ 边 stalk + 限制映射。
- 全局截面（global section）= 满足所有边约束的局部状态集合；其存在性/维度由 sheaf Laplacian 的核决定。
- 谱：最小非零特征值 = 一致性谱隙；特征向量定位不一致区域。

## Assumptions
- 线性限制映射；网络拓扑已知。
- 噪声可用最小二乘/谱方法处理。

## Limitations / Failure Modes
- 线性/固定拓扑；非线性几何约束（旋转）需李代数局部化。
- 不是配准算法；不直接给对应。
- 谱方法对离群边敏感。

## Reusable Ingredients
- **一致性作为全局截面**：我们的结构对应 + 位姿可写成 sheaf，节点=元素局部位姿/属性，边=几何兼容约束；全局截面存在 ⇔ 存在一致对应/位姿。
- **谱隙 = 可辨识性/置信度**：小谱隙 → 近歧义/不一致，可作为弃配信号。
- 分布式/可扩展求解。

## Relevance to This Project
给“整体、联合”一个严格语言：不是逐元素打分，而是求**全局一致截面**；sheaf Laplacian 的核维度对应连续歧义，谱隙对应置信度。可作为理论包装的备选（若 matroid 语言太重，sheaf 提供另一种整体性叙事）。风险：CV 审稿人不熟，需用约束图/最小二乘语言解释。

## Source
- DOI: 10.1007/s41468-019-00038-7
