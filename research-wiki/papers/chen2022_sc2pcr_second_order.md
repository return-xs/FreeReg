---
type: paper
node_id: paper:chen2022_sc2pcr_second_order
title: "SC^2-PCR: A Second Order Spatial Compatibility for Efficient and Robust Point Cloud Registration"
authors: ["Zhi Chen", "Kun Sun", "Fan Yang", "Wenbing Tao"]
year: 2022
venue: "arXiv"
external_ids:
  arxiv: "2203.14453"
  doi: null
  s2: null
tags: ["freereg", "training-free", "geometry"]
added: 2026-11-30T03:24:42Z
---

# SC^2-PCR: A Second Order Spatial Compatibility for Efficient and Robust Point Cloud Registration

## One-line thesis
免训练的二阶空间一致性，用可靠种子扩展一致集合并加权 SVD；迁移前需检查 FreeReg 伪三维坐标是否满足刚体几何。

## Problem / Gap
初对应里外点比例高、局部一致性（如邻域投票）在早期难以把内外点分开；随机采样需要很多次才能抽到无外点子集。

## Method
1. 定义二阶空间兼容 `SC²`：不是只看一对对应自身，而是看它们与其他对应的一致性，得到更可分的相似度矩阵；2. 在 `SC²` 矩阵上做全局谱排序，选可靠种子；3. 每个种子按两阶段策略扩展成一致集合；4. 每个一致集合做加权 SVD 得一个候选刚体变换，最后选最优模型。

## Key Results
摘要层面报告在 3DMatch/3DLoMatch/KITTI 等基准上比当时 SOTA 更稳、采样更少；具体数字未读全文，不引用。

## Assumptions
初始对应里存在足够多的内点结构；刚体兼容在所用三维坐标上成立（伪三维/尺度不一致会破坏）。

## Limitations / Failure Modes
假设刚体兼容；在 FreeReg 的伪三维/跨模态外点下，兼容图可能被假边主导；谱排序与一致集合扩展对参数/密度敏感。

## Reusable Ingredients
二阶兼容矩阵、谱种子、多个一致集合分别求位姿再选最佳（本身就是“多一致集合/多位姿”，不能简化成“只做剪枝”）。

## Open Questions
在冻结跨模态描述子的候选上，二阶兼容是否比 top-K + 多假设更有效；计算预算如何。

## Claims
_TODO._

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

## Relevance to This Project
历史在本管道做过简化版/官方版 SC2 对照，未超过原基线；它提供“多种子 + 多一致集合 + 多位姿 + 选最佳”的直接先例，新方向不能把“多假设”本身当首创。

## Abstract (original)

> In this paper, we present a second order spatial compatibility (SC^2) measure based method for efficient and robust point cloud registration (PCR), called SC^2-PCR. Firstly, we propose a second order spatial compatibility (SC^2) measure to compute the similarity between correspondences. It considers the global compatibility instead of local consistency, allowing for more distinctive clustering between inliers and outliers at early stage. Based on this measure, our registration pipeline employs a global spectral technique to find some reliable seeds from the initial correspondences. Then we design a two-stage strategy to expand each seed to a consensus set based on the SC^2 measure matrix. Finally, we feed each consensus set to a weighted SVD algorithm to generate a candidate rigid transformation and select the best model as the final result. Our method can guarantee to find a certain number of outlier-free consensus sets using fewer samplings, making the model estimation more efficient and robust. In addition, the proposed SC^2 measure is general and can be easily plugged into deep learning based frameworks. Extensive experiments are carried out to investigate the performance of our method. Code will be available at \url{https://github.com/ZhiChen902/SC2-PCR}.

