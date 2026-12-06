---
type: paper
node_id: paper:anonymous2025_adaptive_agent_selection_i2p
title: "Adaptive Agent Selection and Interaction Network for Image-to-point cloud Registration"
authors: ["arXiv authors"]
year: 2025
venue: "arXiv 2511.05965"
external_ids:
  arxiv: "2511.05965"
  doi: null
  s2: null
tags: ["i2p-recent", "learned", "feature-selection", "freereg"]
added: 2026-12-01T18:00:00Z
---

# Adaptive Agent Selection and Interaction Network for Image-to-point cloud Registration

## One-line thesis
用可学习的 Agent 选择与交互模块挑出跨模态里信息量大、可靠的表示，缓解噪声导致的错误对应。

## Problem / Gap
检测无关的 transformer 方法在挑战场景下，噪声会破坏相似度计算，产生错误对应；缺少跨模态“选哪些表示”的机制。

## Method
Iterative Agents Selection + Reliable Agent Interaction 两个模块：迭代筛选信息量高且跨模态相关的表示，并做交互聚合。

## Key Results
摘要只给方向，未见公开指标；属于训练式框架。

## Assumptions
需要训练；与本项目“冻结特征、免训练”的设定不同。

## Limitations / Failure Modes
- 训练式，不能直接嵌入 FreeReg 的冻结链路。
- 没有给出失败模式分析（低重叠、深度噪声）。

## Reusable Ingredients
- “按可靠性选择表示/对应”的思想可以借鉴为免训练的打分器（不搬网络）。

## Open Questions
能否用冻结特征上的统计量替代可学习 Agent，做对应可靠性选择？

## Relevance to This Project
支持“先筛可靠对应再求解”的方向；但本项目已证明简单门控/选择器不稳定，需要更强的验证信号（如深度渲染一致性）。
