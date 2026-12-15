---
type: paper
node_id: paper:consac2019_multi_model_fitting
title: "CONSAC: Robust Multi-Model Fitting by Conditional Sample Consensus"
authors: ["Anonymous (arXiv)"]
year: 2020
venue: "arXiv 2001.02643"
external_ids:
  arxiv: "2001.02643"
  doi: null
  s2: null
tags: ["多模型拟合", "RANSAC", "条件采样", "消失点"]
added: 2026-12-12T00:00:00Z
---

# CONSAC: Robust Multi-Model Fitting by Conditional Sample Consensus

## One-line thesis

多个同类型模型（多个消失点、多个平面）应**联合地、逐个**拟合：用一个条件在已检出模型上的采样器把 RANSAC 引到不同子集。

## Problem / Gap

- 经典 RANSAC 只找一个模型；多模型需要手工设计搜索策略（逐个剔除、贪心）；
- 会出现"两个模型抢同一批内点"或"漏掉小模型"；
- 为什么难：模型的**数量未知**，且模型之间互相竞争内点。

## Method

输入测量 → 已检出模型作为条件 → 网络/采样器引导 RANSAC 找到**新的**内点子集 → 逐个输出模型。

## 对我们的直接启发

1. 我们的元素就是**多个同类模型**（多个四边形/棱柱）；现在每个元素独立拟合、独立设阈值，
   正是 CONSAC 要解决的"多模型互相竞争、需要联合"的问题。
2. 可借鉴的机制：**用已检出的元素条件化地去检下一个**（"左边这个桶检出来了，右边那个桶应该长什么样"）——
   这就是用户说的"看到其他矩形规整，就多考虑矫正"。

## Limitations

- CONSAC 需要训练采样器（我们是 training-free）；但"条件采样"的思想可以无训练实现：
  用已检出元素的**尺寸/朝向/高度**作为先验，缩小下一个元素的搜索空间（正是"互相帮助"）。

## 对应我们的哪个实验

E57（联合拟合）。
