---
type: paper
node_id: paper:zhang2024_3dfmnet
title: "3D Focusing-and-Matching Network for Multi-Instance Point Cloud Registration"
authors: Liyuan Zhang et al.
year: 2024
venue: "arXiv 2024"
external_ids:
  arxiv: "2411.07740"
  doi: null
  s2: null
tags: ['multi-instance', '3D object focusing', 'point cloud registration']
added: 2026-12-20T00:00:00Z
evidence_level: abstract+metadata (arXiv API, 2026-12-20)
---

# 3D Focusing-and-Matching Network for Multi-Instance Point Cloud Registration

## One-line thesis
3D focusing-and-matching：先用多对象 focusing 模块定位每个对象中心和 object proposals，用 self/cross-attention 关联模型与相似对象；再用 dual masking instance matching 估计每对象与 proposal 的位姿（instance mask + overlap mask）。

## Problem / Gap
cluttered/遮挡多实例场景全局对应不准、聚类出多实例位姿困难。

## Method
3D multi-object focusing（中心回归/proposal）+ 3D dual masking instance matching（instance/overlap mask 对应）+ pair-wise 位姿。

## Modules / Interface
| 模块 | 输入 | 输出 | 解决的问题 |
|---|---|---|---|
| 3D multi-object focusing | 场景点云+模型点云 | 对象中心/proposals | 定位可能匹配实例 |
| dual masking instance matching | 模型+对象 proposal | 实例/重叠 mask 对应 | 抑制跨实例/遮挡污染 |
| pair-wise pose estimation | 对象对应 | 实例位姿 | 逐对象输出位姿 |

## Key Results
论文声称 Scan2CAD/ROBI SOTA（摘要级）。

## Assumptions
需要训练、有 3D 实例级监督数据；任务为已知模型点云多实例配准。

## Limitations / Failure Modes (未解决/回避/失效条件)
- 训练式，且是 3D-3D 多实例；不适用于单帧 image-to-cloud 和目标无色无类别身份。
- object center/proposal 依赖看到足够物体几何；遮挡/截断/少对象会失败。

## Reusable Ingredients
多对象 focusing/双 mask 说明“实例级 mask 能抑制背景污染”；可以用作反例边界，不重复训练式路线。

## Open Questions
- 如何将该论文的实例/对象级机制与当前 training-free 2D-3D 单帧粗配准及无色 target 约束结合？需用最小可证伪实验验证。

## Relevance to This Project
与 MIRETR 同属多实例 learned registration；对“实例场”的启发是 mask-aware correspondence，但需 training-free 跨模态替代。
