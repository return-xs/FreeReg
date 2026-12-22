---
type: paper
node_id: paper:yu2024_miret
title: "Learning Instance-Aware Correspondences for Robust Multi-Instance Point Cloud Registration in Cluttered Scenes"
authors: Zhiyuan Yu et al.
year: 2024
venue: "CVPR 2024"
external_ids:
  arxiv: "2404.04557"
  doi: null
  s2: null
tags: ['multi-instance', '3D registration', 'instance-aware correspondences']
added: 2026-12-20T00:00:00Z
evidence_level: abstract+metadata (arXiv API, 2026-12-20)
---

# Learning Instance-Aware Correspondences for Robust Multi-Instance Point Cloud Registration in Cluttered Scenes

## One-line thesis
MIRETR：粗阶段联合学习 instance-aware superpoint 特征和每实例 mask；用 mask 压掉其他实例/背景污染，提可靠 superpoint 对应；细阶段基于 mask 扩展实例候选，候选选择精化输出多实例位姿。

## Problem / Gap
多实例场景中把 scene cloud 当整体会混入背景/其他实例，对应被污染，尤其 cluttered scenes。

## Method
coarse-to-fine transformer：instance-aware superpoint features + per-instance mask -> superpoint correspondences -> instance candidates -> selection/refinement。

## Modules / Interface
| 模块 | 输入 | 输出 | 解决的问题 |
|---|---|---|---|
| coarse instance-aware correspondence | 场景点云+模型点云 | superpoint 特征+实例 mask+对应 | 隔离实例内特征，减少背景污染 |
| fine candidate generation | superpoint 对应+mask | 实例候选 | 把粗对应扩成实例级候选 |
| selection & refinement | 实例候选 | 多实例位姿 | 筛选/精修 |

## Key Results
论文声称在 ROBI 等三 benchmark 优于 SoTA（F1 +16.6 等；摘要级）。

## Assumptions
需要监督训练（Scan2CAD/ROBI 类数据）；测试是同一模型点云多实例匹配（3D-3D），不是 image-to-cloud。

## Limitations / Failure Modes (未解决/回避/失效条件)
- 需要训练，且设定是已知模型点云在场景中找多实例，不是图像与无色场景点云单实例全局配准。
- 实例 mask 由网络预测，对 unseen 场景/跨域迁移及无纹理实例可能不稳。
- 不是 training-free，且没有说明实例场如何提供跨模态证据。

## Reusable Ingredients
“用实例 mask 隔离特征/对应污染”可借为连续实例场对结构场的互补动机；但其 learned mask 不能直接搬。

## Open Questions
- 如何将该论文的实例/对象级机制与当前 training-free 2D-3D 单帧粗配准及无色 target 约束结合？需用最小可证伪实验验证。

## Relevance to This Project
证明 cluttered/multi-instance 场景下实例隔离有机制价值，但属于有训练 3D-3D 多实例任务，不能直接作为本项目方法。
