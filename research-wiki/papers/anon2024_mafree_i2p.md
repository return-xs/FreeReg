---
type: paper
node_id: paper:anonymous2024_mafree_i2p
title: "MaFreeI2P: A Matching-Free Image-to-Point Cloud Registration Paradigm with Active Camera Pose Retrieval"
authors: ["arXiv authors"]
year: 2024
venue: "arXiv 2408.02392"
external_ids:
  arxiv: "2408.02392"
  doi: null
  s2: null
tags: ["i2p-recent", "pose-retrieval", "freereg"]
added: 2026-12-01T18:00:00Z
---

# MaFreeI2P: A Matching-Free Image-to-Point Cloud Registration Paradigm with Active Camera Pose Retrieval

## One-line thesis
不做 2D-3D 对应，直接在 SE(3) 里采候选位姿，用跨模态代价体检索最优位姿。

## Problem / Gap
基于对应的方法有信息损失（只在离散关键点/匹配上决策），作者主张用代价体保留更多信息。

## Method
采样候选相机位姿，构造跨模态代价体，对比几何特征，主动检索最优位姿。

## Key Results
摘要未给公开指标；属于训练式或需要训练的代价体。

## Assumptions
需要可训练的跨模态特征/代价体。

## Limitations / Failure Modes
- 训练式，候选位姿采样范围限制大。
- 不直接适用于冻结特征。

## Reusable Ingredients
- “候选位姿 + 全局打分”的框架：与本项目设想的深度渲染验证器一致，但我们的打分是免训练的几何一致性。

## Open Questions
用免训练深度渲染一致性替代学习代价体，能否在相同候选上稳定选出正确位姿？

## Relevance to This Project
与本项目提出的“多假设 + 深度渲染一致性选择”方向最接近；差异在于我们用目标实测点云渲染回源视角、与源单目深度比较，不需要训练。
