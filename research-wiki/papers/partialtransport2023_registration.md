---
type: paper
node_id: paper:partialtransport2023_registration
title: "Partial Transport for Point-Cloud Registration"
authors: []
year: 2023
venue: "arXiv 2023"
external_ids:
  arxiv: "2309.15787"
  doi: null
  s2: null
tags: ["optimal-transport", "partial-overlap", "registration"]
added: 2026-12-03T19:00:00Z
---

# Partial Transport for Point-Cloud Registration

## One-line thesis
用非平衡/部分最优传输处理“只有一部分点能匹配上”的配准，把外点和遮挡点显式建成可丢弃的质量。

## Problem / Gap
经典 ICP 和平衡最优传输假设两边点集一一对应；真实场景有遮挡、噪声和部分可见，强制全匹配会把外点拉进解。

## Method
把点云看作经验测度，用部分最优传输（只运输一部分质量）或非平衡熵正则传输建软对应；对丢弃质量加罚，得到对部分重叠稳健的匹配。

## Key Results
摘要层面报告在非刚性/部分可见点云上比经典配准更稳，并提供理论性质；具体数值需读全文。

## Assumptions
点云密度大致可比；传输代价能反映几何相似；正则参数可调。

## Limitations / Failure Modes
主要是三维—三维；二维—三维、带单目尺度噪声的情形没有覆盖；Sinkhorn 迭代对大规模点云较慢。

## Reusable Ingredients
“可丢弃质量 + 软对应”的建模；用 dustbin 吸收外点，避免强迫每个源点都找目标。

## Open Questions
把 FreeReg 的互选最近邻换成带 dustbin 的部分传输，能否在低重叠对上保住更多真对应、同时不引入大量模糊匹配？

## Relevance to This Project
当前匹配是硬互选最近邻，低重叠时真对应被“最近邻唯一性”挤掉；部分传输提供成熟的软分配替代，且可与现有冻结描述子直接组合。

## Source
- https://arxiv.org/abs/2309.15787
