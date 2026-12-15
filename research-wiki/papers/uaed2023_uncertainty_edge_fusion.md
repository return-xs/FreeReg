---
type: paper
node_id: paper:uaed2023_uncertainty_edge_fusion
title: "The Treasure Beneath Multiple Annotations: An Uncertainty-aware Edge Detector"
authors: ["Anonymous (arXiv)"]
year: 2023
venue: "arXiv 2303.11828"
external_ids:
  arxiv: "2303.11828"
  doi: null
  s2: null
tags: ["边缘检测", "不确定性", "多标注融合"]
added: 2026-12-12T00:00:00Z
---

# The Treasure Beneath Multiple Annotations: An Uncertainty-aware Edge Detector

## One-line thesis

多个标注者的边缘标签应通过**学习到的不确定性**融合，而不是简单投票；方差即歧义度量。

## Problem / Gap

- 边缘本身有歧义（不同人标的地方略有不同）；简单投票/平均忽略歧义与标注者偏差；
- 为什么难：歧义是**空间变化**的（有些地方所有人一致，有些地方分歧大）。

## Method

把确定性标签空间变成可学习的高斯分布；方差度量歧义；用方差作为预测不确定性的估计并参与融合。

## 对我们的直接启发

1. **"多来源 → 不确定性加权融合"**是用户第 4 点的直接方法论。我们的多来源是：
   RGB 梯度边、深度不连续边、法向不连续边、平面标签边界、点云平面交线、点云凸包边。
2. 我们没有多标注者，但可以构造**多通道的边概率图**，用通道间的**一致性**当不确定性：
   一致处高置信，冲突处低置信，低置信处不参与拟合（而不是被阈值删掉）。
3. 关键差别：UAED 是学习的，我们是 training-free；可以用**手工的、可解释的**不确定性（如局部对比度、通道一致性）。

## 对应我们的哪个实验

E56（多通道边证据 + 不确定性融合）。
