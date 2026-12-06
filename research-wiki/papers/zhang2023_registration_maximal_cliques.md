---
type: paper
node_id: paper:zhang2023_registration_maximal_cliques
title: "3D Registration with Maximal Cliques"
authors: ["Xiyu Zhang", "Jiaqi Yang", "Shikun Zhang", "Yanning Zhang"]
year: 2023
venue: "arXiv"
external_ids:
  arxiv: "2305.10854"
  doi: null
  s2: null
tags: ["freereg", "training-free", "geometry"]
added: 2026-11-30T03:24:46Z
---

# 3D Registration with Maximal Cliques

## One-line thesis
用兼容图的多个**极大团**（maximal clique，不是最大团 maximum clique）产生三维位姿假设，无需训练 MAC 本身。

## Problem / Gap
最大团约束太强：只取一个全局最大团，会丢掉很多局部一致信息；外点多时最大团也不一定对应正确位姿。

## Method
1. 在初始对应上建兼容图（节点=对应，边=兼容）；2. 搜索多个**极大团**，每个代表一个一致集合；3. 做节点引导的团选择：每个节点对应图中权重最大的极大团；4. 对选中的团用 SVD 算变换假设，选最优假设做配准。

## Key Results
摘要层面报告在 U3M/3DMatch/3DLoMatch/KITTI 上提高精度，并与深度学习方法结合达到 3DMatch/3DLoMatch RR 95.7%/78.9%；具体表未读全文，不细引。

## Assumptions
兼容图能反映刚体一致性；极大团里的对应足够准确；SVD 对团的几何分布不退化。

## Limitations / Failure Modes
兼容图在跨模态伪点云/尺度不一致时可能失真；极大团数量与图规模相关，计算可能上升；局部团也可能由假边自洽形成。

## Reusable Ingredients
“多个极大团 → 多个位姿 → 选最佳”的直接先例；节点引导的团选择；与本研究“多假设”重叠，不能当首创。

## Open Questions
在冻结跨模态候选上，极大团的多假设是否优于 top-K 采样 + 验证；预算如何控制。

## Claims
_TODO._

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

## Relevance to This Project
它是“多一致集合产生多位姿”的直接先例；新方向若只做“多假设 + 选最佳”，创新性不足。可借鉴的是“团/一致集合的组织方式”，但要说明它处理不了的跨模态候选问题。

## Abstract (original)

> As a fundamental problem in computer vision, 3D point cloud registration (PCR) aims to seek the optimal pose to align a point cloud pair. In this paper, we present a 3D registration method with maximal cliques (MAC). The key insight is to loosen the previous maximum clique constraint, and mine more local consensus information in a graph for accurate pose hypotheses generation: 1) A compatibility graph is constructed to render the affinity relationship between initial correspondences. 2) We search for maximal cliques in the graph, each of which represents a consensus set. We perform node-guided clique selection then, where each node corresponds to the maximal clique with the greatest graph weight. 3) Transformation hypotheses are computed for the selected cliques by the SVD algorithm and the best hypothesis is used to perform registration. Extensive experiments on U3M, 3DMatch, 3DLoMatch and KITTI demonstrate that MAC effectively increases registration accuracy, outperforms various state-of-the-art methods and boosts the performance of deep-learned methods. MAC combined with deep-learned methods achieves state-of-the-art registration recall of 95.7% / 78.9% on 3DMatch / 3DLoMatch.

