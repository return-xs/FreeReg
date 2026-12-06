---
type: paper
node_id: paper:cegc2025_overlap_confidence
title: "Robust Partial 3D Point Cloud Registration via Confidence Estimation under Global Context"
authors: []
year: 2025
venue: "arXiv 2025"
external_ids:
  arxiv: "2509.24275"
  doi: null
  s2: null
tags: ["overlap", "confidence", "partial-registration"]
added: 2026-12-03T19:00:00Z
---

# Robust Partial 3D Point Cloud Registration via Confidence Estimation under Global Context

## One-line thesis
在全局上下文里同时估计“重叠区域置信度”和“对应可靠性”，用软置信度引导加权 SVD。

## Problem / Gap
部分可见、结构重复和噪声会让对应关系不可靠；先检测重叠再匹配的做法把两个耦合问题拆开，重叠检测错了后面全错。

## Method
混合重叠置信度模块（语义描述子 + 几何相似度）早筛外点；全局注意力给对应打软置信度；置信度引导可微加权奇异值分解。

## Key Results
摘要层面报告在部分配准基准上更稳；具体数值需读全文。

## Assumptions
需要训练；点云局部描述子可学习；重叠区域有可区分性。

## Limitations / Failure Modes
训练式，不能直接冻结迁移；单目深度/图像—点云跨模态未覆盖；置信度校准依赖训练分布。

## Reusable Ingredients
“重叠置信度先于匹配”的思路；软置信度加权求解；把重叠估计和对应可靠性放在同一个上下文里。

## Open Questions
在免训练设定下，能否用渲染可见性替代学习式重叠置信度，得到同样的早筛效果？

## Relevance to This Project
本项目的失败集中在低重叠/大基线；C-EGC 说明重叠置信度应是匹配的前置信号而非事后分数。可作为“可见性掩码 + 加权求解”的对照文献。

## Source
- https://arxiv.org/abs/2509.24275
