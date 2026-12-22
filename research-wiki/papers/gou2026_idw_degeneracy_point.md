---
type: paper
node_id: paper:gou2026_idw_degeneracy_point
title: "Inverse Density Weighting for Degeneracy-Robust Point Cloud Registration in Information Imbalance Scenarios"
authors: []
year: 2026
venue: "arXiv 2612.03804"
external_ids:
  arxiv: "2612.03804"
  doi: null
  s2: null
tags: ["point-cloud-registration", "robust-estimation", "paper-review"]
added: 2026-12-18T00:00:00Z
---

# Inverse Density Weighting for Degeneracy-Robust Point Cloud Registration in Information Imbalance Scenarios

> 仅摘要级笔记（2026-12-18 arXiv 检索，未读全文）；数值/方法细节以原文为准。

## 解决的问题与核心思路

点云 point-to-plane 配准在结构化环境中因法向分布各向异性（如地面/墙面主导）导致信息矩阵病态；提出 inverse density weighting (IDW)：对法向方向密度做双向软投票估计，并给对应/方向分配归一化逆密度权重来平衡信息矩阵各向异性，不依赖辅助传感器或额外几何约束。应用于 least-squares 优化与 information-form filtering，并用 subvoxel-statistics normal estimator。核心：不是简单加正则，而是按法向方向密度倒权重参数化信息贡献；在弱方向仍有稀疏非零支持时改善水平信息条件数与轨迹精度。
- 对本项目：D4/D5 连续似然在平面主导/重复结构下也有“密集方向支配 score”问题；IDW 的直接启示是分数应按结构方向/法向密度做连续归一化（密度均衡/逆密度权重），而非使用原始边缘权重平方和单一全局分数。其局限：仍需已有初值/对应，面向 LiDAR point-to-plane 连续优化，不解决跨模态图像—点云全局歧义；IDW 的密度估计对方向采样分布未在跨模态下验证。

## 对本项目 D1–D5 改动的启示

- 总结见正文；不把单篇论文的阈值/训练式模块直接搬入 training-free 流程，需做无阈值、无 GT、跨数据集验证。
