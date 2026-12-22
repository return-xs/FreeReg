---
type: paper
node_id: paper:mutual_observation2026_multirobot
title: "I See You: Initial Multi-Robot LiDAR Registration with Mutual-Observation Checks"
authors: []
year: 2026
venue: "arXiv 2611.26276"
external_ids:
  arxiv: "2611.26276"
  doi: null
  s2: null
tags: ["point-cloud-registration", "robust-estimation", "paper-review"]
added: 2026-12-18T00:00:00Z
---

# I See You: Initial Multi-Robot LiDAR Registration with Mutual-Observation Checks

> 仅摘要级笔记（2026-12-18 arXiv 检索，未读全文）；数值/方法细节以原文为准。

## 解决的问题与核心思路

多机器人初始 LiDAR 全局配准在 aliased/退化环境会静默失败；提出 pairwise coarse-to-fine + deterministic plausibility checks 主动拒绝不可能 pose hypotheses，并用 mutual observation（机器人互相观测/观测关系一致性）作为检查；真实四机器人数据集验证拒绝大量不可行假设。
- 对本项目：支持 D5 候选选择不应仅靠一个相似度分数，应加入“双向/互相观测/可见性一致性”的连续可行性检查（而非硬阈值）；但其检查依赖多机器人在同一场景中的互相观测与 LiDAR 可见性，单对跨模态 source/target 只能借由渲染深度与源深度构造软双向可见性，且需处理 DA3 深度系统偏差，风险已在前期评审指出。

## 对本项目 D1–D5 改动的启示

- 总结见正文；不把单篇论文的阈值/训练式模块直接搬入 training-free 流程，需做无阈值、无 GT、跨数据集验证。
