---
type: paper
node_id: paper:cab2026_correspondence_budgets
title: "Not All Pairs Need All Correspondences: Correspondence-Adaptive Budgets with Calibrated Risk for Robust Point Cloud Registration"
authors: []
year: 2026
venue: "arXiv 2612.27150"
external_ids:
  arxiv: "2612.27150"
  doi: null
  s2: null
tags: ["point-cloud-registration", "robust-estimation", "paper-review"]
added: 2026-12-18T00:00:00Z
---

# Not All Pairs Need All Correspondences: Correspondence-Adaptive Budgets with Calibrated Risk for Robust Point Cloud Registration

> 仅摘要级笔记（2026-12-18 arXiv 检索，未读全文）；数值/方法细节以原文为准。

## 解决的问题与核心思路

稳健配准中大量时间在兼容结构/对应集上；CAB 根据几何一致性排序后的短前缀，用轻量门控把难 pair 送全预算，其余递增前缀直到 controller 停止；用 Learn-then-Test 分组校准风险，在盲测 2623 对保持与全估计器 recall 相同并 CPU/GPU 加速；风险可校准但需训练式轻量门控与分组校准。
- 对本项目：说明“候选/对应预算”可以按 pair 自适应分配；但本方法不得训练/用阈值，且已尝试的粗到细降预算掉点，不能直接搬用其学习门控；可作为下游扩展思路：若连续分数能给出可证明的候选上界，才做候选筛选，否则保持固定预算。

## 对本项目 D1–D5 改动的启示

- 总结见正文；不把单篇论文的阈值/训练式模块直接搬入 training-free 流程，需做无阈值、无 GT、跨数据集验证。
