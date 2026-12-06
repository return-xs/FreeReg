---
type: paper
node_id: paper:ransac_scoring2025_reality_check
title: "RANSAC Scoring Functions: Analysis and Reality Check"
authors: []
year: 2025
venue: "arXiv 2025"
external_ids:
  arxiv: "2512.19850"
  doi: null
  s2: null
tags: ["robust-estimation", "scoring", "likelihood"]
added: 2026-12-03T19:00:00Z
---

# RANSAC Scoring Functions: Analysis and Reality Check

## One-line thesis
系统比较 RANSAC 的评分函数，指出 MAGSAC++ 的推导并不严格，并给出基于混合噪声模型的似然评分统一视角。

## Problem / Gap
RANSAC 的模型质量分数长期靠经验（内点数、MSAC、MAGSAC++）；不同评分在不同噪声下表现不一致，缺乏统一的理论依据。

## Method
从高斯/球面噪声的几何误差出发，扩展到“内点高斯 + 外点均匀”的混合模型；把阈值参数化的似然和稳健 M 估计统一；重新审视 MAGSAC++ 的假设。

## Key Results
指出 MAGSAC++ 的评分与推导不一致；给出更自洽的似然评分，并在基准上做对照。具体数值需读全文。

## Assumptions
残差噪声分布可用参数族描述；外点近似均匀。

## Limitations / Failure Modes
面向点对应残差；没有处理“渲染深度误差”这种空间相关、遮挡污染的残差。

## Reusable Ingredients
“把评分写成似然/混合模型，而不是手工阈值聚合”的方法论；对本文档提出的可见性一致似然是直接支撑。

## Open Questions
渲染误差的空间相关性（同一块内的遮挡、同一条深度边缘）如何进入似然？独立同分布假设显然不成立。

## Relevance to This Project
当前 FreeReg 的评分是“分块中位数 + 保留 80% + 平均名次”，没有概率解释；这篇说明应把评分写成显式混合模型，并给出了可照搬的推导框架。

## Source
- https://arxiv.org/abs/2512.19850
