---
type: paper
node_id: paper:sparsegraph2026_i2p_hypothesis
title: "SparseGraph-I2P: Consistency-Guided Hypothesis Selection for Efficient Image-to-Point-Cloud Registration"
authors: []
year: 2026
venue: "arXiv 2611.04591"
external_ids:
  arxiv: "2611.04591"
  doi: null
  s2: null
tags: ["point-cloud-registration", "robust-estimation", "paper-review"]
added: 2026-12-18T00:00:00Z
---

# SparseGraph-I2P: Consistency-Guided Hypothesis Selection for Efficient Image-to-Point-Cloud Registration

> 仅摘要级笔记（2026-12-18 arXiv 检索，未读全文）；数值/方法细节以原文为准。

## 解决的问题与核心思路

I2P coarse-to-fine 注册中粗阶段候选歧义导致正确 patch 对被丢弃；用 Coarse Hypothesis Graph 将外观与深度导出一阶/二阶兼容性结合，选择一个固定预算的 patch pair 集合；稀疏 fine matching 每个 query pixel 只解码一次，避免重复；有 sensor depth 时用 SC2 spectral support 排序对应后单次 EPnP；monocular depth 时先用对应几何校准 depth/inverse depth 再过滤。在 RGB-D Scenes V2/7-Scenes 上 sensor depth 最高 recall/最低延迟。
- 对本项目：明确提示跨模态 2D-3D 的核心是“候选保留/假设选择”，并且 monocular depth 必须先处理尺度/偏差再作为几何约束；其假设图兼容性 + 固定预算选择可借鉴到 D5 多候选/区域证据，但方法依赖训练式 patch 匹配器，不能直接迁移；连续几何分数仍需保留多变体候选而不是单点 argmax。

## 对本项目 D1–D5 改动的启示

- 总结见正文；不把单篇论文的阈值/训练式模块直接搬入 training-free 流程，需做无阈值、无 GT、跨数据集验证。
