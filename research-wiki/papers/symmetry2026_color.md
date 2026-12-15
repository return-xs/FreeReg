---
type: paper
node_id: paper:symmetry2026_color
title: "Does Color Resolve Symmetry Ambiguities in 3D Point Cloud Registration? Literature Survey and Adversarial Test"
authors: ["待补"]
year: 2026
venue: "Computers & Graphics"
external_ids:
  doi: "10.1016/j.cag.2026.104696"
tags: ["symmetry", "ambiguity", "point-cloud-registration", "color"]
added: 2026-12-14T00:00:00Z
---

# Color vs Symmetry Ambiguity in PCR

## One-line thesis
系统审视 3D 配准中的**对称歧义**：几何上多个位姿同样合理；颜色/纹理是否能消解？文献综述 + 对抗测试表明颜色有帮助但不总可靠。

## Problem / Gap
- 对称物体/场景（重复墙面、成排家具）使配准多解；几何损失无法区分。
- 现有评测常忽略歧义，把“某个解”当唯一真值。

## Method / Formalism
- 综述对称感知配准方法（对称检测、多假设、颜色/特征消歧）。
- 构造对抗测试：对称几何 + 颜色变化/无色，比较方法。
- 评估多解/错误对称解的比例。

## Assumptions
- 对称可由几何/颜色检测；评测有真值位姿（可能多解）。

## Limitations / Failure Modes
- 颜色在无色点云/跨模态下不可用——正是我们的场景。
- 对称检测本身是难点；连续对称（圆柱）与离散对称不同。
- 不提供结构对应理论。

## Reusable Ingredients
- **对称歧义必须作为一等公民**：输出歧义集/弃配，而非单一位姿。
- 评测应报告“错误但同样合理的解”比例；无色条件是对抗测试。
- 与我们的 automorphism 分析直接对应：离散对称 = 图自同构导致的位姿多解。

## Relevance to This Project
支持我们的核心论点：在无色跨模态配准中，几何对称歧义不能靠颜色解决，必须显式建模。我们的 graph automorphism/circuit 分析正是给出“哪些解等价”的机制；评测应包含对称场景与无色条件。引用它可避免“对称歧义是新问题”的错误主张。

## Source
- DOI: 10.1016/j.cag.2026.104696
