---
type: paper
node_id: paper:warrier2026_crossweave
title: "CrossWeave: Cross-Modal Scene and Instance Retrieval from Sparse 2D-3D Alignment"
authors: Aadith Warrier et al.
year: 2026
venue: "arXiv 2026"
external_ids:
  arxiv: "2610.40525"
  doi: null
  s2: null
tags: ['2D-3D alignment', 'instance retrieval', 'optimal transport']
added: 2026-12-20T00:00:00Z
evidence_level: abstract+metadata (arXiv API, 2026-12-20)
---

# CrossWeave: Cross-Modal Scene and Instance Retrieval from Sparse 2D-3D Alignment

## One-line thesis
仅用稀疏 2D-3D 对应监督训练单一模型同时做 scene/instance retrieval；optimal-transport 聚合对齐特征以聚类结构冗余区域。

## Problem / Gap
现有跨模态检索只在 scene/instance 粒度做对比学习，缺局部结构监督，需分任务多模型。

## Method
稀疏 patch-point 对齐监督 + OT-based feature aggregator；ScanNet/3RScan scene & instance retrieval。

## Modules / Interface
| 模块 | 输入 | 输出 | 解决的问题 |
|---|---|---|---|
| sparse 2D-3D alignment | 稀疏 2D-3D 对应 | 对齐 patch/point 特征 | 局部细粒度监督 |
| OT aggregator | 对齐特征 | 聚合描述子 | 压缩冗余区域、突出语义区 |

## Key Results
论文声称单模型在 scene/instance retrieval 上 SOTA（摘要级）。

## Assumptions
需要训练与稀疏 2D-3D 对应对；检索仅是 descriptor matching 任务，不直接输出 6DoF 位姿。

## Limitations / Failure Modes (未解决/回避/失效条件)
- 训练式；instance retrieval 而非位姿估计；依赖训练域 3D 点云特征，不解决 target 无色域的实例分割与姿态验证。

## Reusable Ingredients
“稀疏局部对应监督 + OT 区域聚合”是相关对照；从训练约束看不可直接迁移。

## Open Questions
- 如何将该论文的实例/对象级机制与当前 training-free 2D-3D 单帧粗配准及无色 target 约束结合？需用最小可证伪实验验证。

## Relevance to This Project
related work：instance-level cross-modal retrieval 已有人做，但我们的问题是 training-free 6DoF 与结构场互补机制。
