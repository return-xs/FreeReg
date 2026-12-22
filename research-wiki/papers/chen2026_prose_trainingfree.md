---
type: paper
node_id: paper:chen2026_prose_trainingfree
title: "PROSE: Training-Free Egocentric Scene Registration with Vision-Language Models"
authors: Zhiang Chen et al.
year: 2026
venue: "arXiv 2026"
external_ids:
  arxiv: "2606.16569"
  doi: null
  s2: null
tags: ['training-free', 'object-level scene graph', 'VLM', 'indoor registration']
added: 2026-12-20T00:00:00Z
evidence_level: abstract+metadata (arXiv API, 2026-12-20)
---

# PROSE: Training-Free Egocentric Scene Registration with Vision-Language Models

## One-line thesis
不训练参数，用预训练 VLM + 现成分割/几何模型把每条 RGB 序列提升为 object-level 3D scene graph，再 prompt 同一 VLM 做跨扫描实例匹配、高度先验与 same/different 验证，最后由匹配对象假设刚体变换并选最强几何共识。

## Problem / Gap
egocentric RGB 序列模糊、遮挡、重叠低、几何差；经典配准依赖干净点云，学习的 scene-graph 方法需预构图与鲁棒性差。

## Method
Foundation models 提 RGB→object-level 3D scene graph；VLM 匹配实例（高度先验 + paired verification）；每匹配对象生成候选变换，几何共识选最优。

## Modules / Interface
| 模块 | 输入 | 输出 | 解决的问题 |
|---|---|---|---|
| RGB→object-level 3D scene graph | RGB 序列 | 对象节点+3D 布局 | 将低质 egocentric 输入提升到对象层 |
| VLM 实例匹配+验证 | 两图对象 | 对象匹配 | 跨扫描语义匹配并抑制错配 |
| rigid hypothesis + consensus | 对象匹配 | 刚体变换 | 由对象对应生成与选择位姿 |

## Key Results
论文声称在 Aria Digital Twin / Aria Everyday Activities 上优于几何与学习 scene-graph baselines，且无训练/无需深度/人工图标注（摘要级）。

## Assumptions
两侧都能从 RGB 重建 object-level 3D 图；VLM 能匹配同实例；对象高度/语言语义可区分。

## Limitations / Failure Modes (未解决/回避/失效条件)
- 我们的 target 是无色点云/深度，没有 RGB，VLM 匹配无法直接在双侧建立同实例身份。
- 依赖 VLM 与 foundation segmentation 质量，遮挡/重复对象/尺度误差会破坏对象级对应；未报告室内稀疏单帧挑战。
- 对象级匹配成功后仍需处理场景中对象少/语义不可分/错配。

## Reusable Ingredients
object-level 图、same/different 验证和几何共识是强基线，可作实例场验证的对比；但需替换 VLM 跨模态身份机制以适应无色 target。

## Open Questions
- 如何将该论文的实例/对象级机制与当前 training-free 2D-3D 单帧粗配准及无色 target 约束结合？需用最小可证伪实验验证。

## Relevance to This Project
证明 training-free object-level 图配准在 RGB 双侧可行，同时凸显我们两侧不对称（RGB vs 无色云）是核心难点，不能直接照搬。
