---
type: paper
node_id: paper:xie2024_sg_pgm
title: "SG-PGM: Partial Graph Matching Network with Semantic Geometric Fusion for 3D Scene Graph Alignment and Its Downstream Tasks"
authors: Yaxu Xie et al.
year: 2024
venue: "arXiv 2024"
external_ids:
  arxiv: "2403.19474"
  doi: null
  s2: null
tags: ['scene graph alignment', 'partial graph matching', 'point cloud registration']
added: 2026-12-20T00:00:00Z
evidence_level: abstract+metadata (arXiv API, 2026-12-20)
---

# SG-PGM: Partial Graph Matching Network with Semantic Geometric Fusion for 3D Scene Graph Alignment and Its Downstream Tasks

## One-line thesis
把 3D scene graph 对齐视作 partial graph matching：融合点云配准网络几何特征与节点语义特征，学 top-k 节点匹配；用节点对齐重加权下游点匹配。

## Problem / Gap
低重叠/随机位姿下点对应误差；节点语义与几何分离。

## Method
语义-几何特征融合 + partial graph matching GNN + node-wise rescoring 下游点匹配。

## Modules / Interface
| 模块 | 输入 | 输出 | 解决的问题 |
|---|---|---|---|
| semantic-geometric fusion | 3D graph nodes + point geometric features | 节点融合特征 | 连接语义与底层几何 |
| partial graph matching | 两图节点特征 | 节点匹配 | 处理部分重叠 |
| point-matching rescoring | 节点对齐 + 候选点匹配 | 重加权匹配 | 抑制错误点对应 |

## Key Results
论文声称低重叠与随机旋转下提升 10–20% 并下游任务优于基线（摘要级）。

## Assumptions
需要预构建 3D scene graphs、语义标签与训练；两模态都是 3D 图（非同模态 image-to-cloud）。

## Limitations / Failure Modes (未解决/回避/失效条件)
- 训练式、3D-3D 场景图对齐；依赖预建图/语义；没有 image-to-cloud 单帧无色 target 解法。

## Reusable Ingredients
node-wise rescoring 下游点匹配的思想可借鉴：实例区域一致性可用于重加权结构场/固定场候选评分，但需 training-free 可观测替代。

## Open Questions
- 如何将该论文的实例/对象级机制与当前 training-free 2D-3D 单帧粗配准及无色 target 约束结合？需用最小可证伪实验验证。

## Relevance to This Project
场景图/对象对齐的成熟代表；说明“实例图对齐”非新，但 training-free 实例场作为连续验证信号仍是空白。
