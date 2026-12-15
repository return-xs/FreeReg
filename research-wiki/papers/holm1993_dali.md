---
type: paper
node_id: paper:holm1993_dali
title: "Protein Structure Comparison by Alignment of Distance Matrices"
authors: ["Liisa Holm", "Chris Sander"]
year: 1993
venue: "Journal of Molecular Biology"
external_ids:
  doi: "10.1006/jmbi.1993.1489"
tags: ["protein-alignment", "structural-alignment", "distance-matrix", "correspondence"]
added: 2026-12-14T00:00:00Z
---

# Holm & Sander 1993 — DALI

## One-line thesis
蛋白质结构比较不靠序列，而靠**距离矩阵对齐**：用局部 Cα–Cα 距离模式（六元组）做相似性打分，再用 Monte Carlo/分支定界找一致的结构对应；对应由几何而非外观定义。

## Problem / Gap
- 序列同源很低的蛋白仍可能有相同折叠；需要纯结构比较。
- 结构对应是 NP-hard 的组合问题；噪声与插入/缺失需容忍。

## Method / Formalism
1. 每个残基用邻域 Cα 距离矩阵（6×6）作为局部结构描述。
2. 两两残基相似性 → 距离矩阵对齐得分。
3. 在对应空间搜索一致对齐（Monte Carlo + 分支定界），允许 gaps。
4. 输出结构对应、RMSD、显著性。

## Assumptions
- 结构由残基坐标给出；距离矩阵对旋转/平移不变。
- 局部邻域足够描述结构环境。

## Limitations / Failure Modes
- 需要已知残基顺序/链；插入缺失与柔性环处理复杂。
- 计算重；不是实时。
- 相似性基于距离模式，重复/对称结构仍可能多解。

## Reusable Ingredients
- **元素级对应 + 距离/角度不变量**：把平面/折棱/交点当作“残基”，用相对几何模式做兼容性，而非外观。
- **允许 gaps 的全局对齐**：部分重叠/缺失元素是常态，不能强制一一全匹配。
- **局部环境描述子**：每个元素用其邻域结构（相邻元素的距离/角度/类型）做签名，天然跨模态。
- 结构对应的显著性/置信度思想。

## Relevance to This Project
蛋白结构对齐是“结构元素对应”最成熟的跨学科范式：**先定义元素，再用元素间几何关系做全局对齐，允许缺失，最后用一致对应求变换**。它直接支持我们的“图匹配 + 部分重叠 + 几何不变量”设计，也给论文一个自然的故事：registration 不是找像素，而是做 two scenes 的结构对齐。注意差异：蛋白有链顺序，室内场景没有；我们不能用序列 DP，需图匹配/组合搜索。

## Source
- DOI: 10.1006/jmbi.1993.1489
