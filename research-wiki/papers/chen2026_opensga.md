---
type: paper
node_id: paper:chen2026_opensga
title: "OpenSGA: Efficient 3D Scene Graph Alignment in the Open World"
authors: Gang Chen et al.
year: 2026
venue: "arXiv 2026"
external_ids:
  arxiv: "2605.10484"
  doi: null
  s2: null
tags: ['scene graph alignment', 'open-world', 'object-level']
added: 2026-12-20T00:00:00Z
evidence_level: abstract+metadata (arXiv API, 2026-12-20)
---

# OpenSGA: Efficient 3D Scene Graph Alignment in the Open World

## One-line thesis
统一高效 3D scene graph alignment：融合 vision-language/text/geometric 特征与空间上下文，用 distance-gated spatial attention encoder + minimum-cost-flow allocator + global scene embedding，做 F2S/S2S 对象对应；发布 ScanNet-SG。

## Problem / Gap
现有 scene graph alignment 偏 subscan-to-subscan、依赖几何特征，frame-to-scan 与开放集视觉语言特征不足；数据规模小。

## Method
多模态特征 + spatial context encoder；min-cost-flow 分配对象对应；global scene embedding；ScanNet-SG 数据集。

## Modules / Interface
| 模块 | 输入 | 输出 | 解决的问题 |
|---|---|---|---|
| spatial attention encoder | object nodes + VLM/text/geo features | 上下文对象嵌入 | 融合开放语义与几何 |
| min-cost-flow allocator | 两图节点嵌入 | 对象对应 | 全局分配避免局部冲突 |
| ScanNet-SG | 自动标注管线 | 大规模 F2S/S2S 数据 | 支撑训练/评测 |

## Key Results
论文声称 F2S/S2S SOTA（摘要级，未抄数字）。

## Assumptions
需要预建对象图、训练与视觉语言特征；对象类别/标签可获；不是 image-to-cloud 无色单帧配准。

## Limitations / Failure Modes (未解决/回避/失效条件)
- 训练式，依赖对象图与标签；object-level relocalization 不是像素/点级 6DoF；跨模态 noisy segmentation 失效未详细讨论。

## Reusable Ingredients
min-cost-flow 全局分配与空间 attention 可作对象级匹配参考；但我们的目标是无训练、无 target 语义标签，需转向连续几何/可见性验证。

## Open Questions
- 如何将该论文的实例/对象级机制与当前 training-free 2D-3D 单帧粗配准及无色 target 约束结合？需用最小可证伪实验验证。

## Relevance to This Project
object-level relocalization 已成熟且多用学习；我们的差异化应是“training-free source instance field + target geometry 验证/场互补”，不是再训对象图对齐。
