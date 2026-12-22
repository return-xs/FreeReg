---
type: paper
node_id: paper:wu2025_consistent_instance_field
title: "Consistent Instance Field for Dynamic Scene Understanding"
authors: Junyi Wu et al.
year: 2025
venue: "arXiv 2025"
external_ids:
  arxiv: "2512.14126"
  doi: null
  s2: null
tags: ['instance field', 'continuous representation', 'dynamic scene']
added: 2026-12-20T00:00:00Z
evidence_level: abstract+metadata (arXiv API, 2026-12-20)
---

# Consistent Instance Field for Dynamic Scene Understanding

## One-line thesis
提出 Consistent Instance Field：连续概率时空表示，每时空点用 occupancy 概率 + conditional instance distribution 建模；用 instance-embedded deformable 3D Gaussians 从 RGB+instance masks 可微 rasterization 学习。

## Problem / Gap
动态场景中离散 tracking/视图特征难分离可见性与持久实例身份。

## Method
连续时空 instance field（occupancy + instance distribution）；deformable 3D Gaussian instance embedding；differentiable rasterization。

## Modules / Interface
| 模块 | 输入 | 输出 | 解决的问题 |
|---|---|---|---|
| continuous probabilistic instance field | 时空点 | occupancy + instance distribution | 将实例身份表示为连续分布而非离散 mask |
| instance-embedded Gaussian representation | RGB+masks | 可微渲染编码 | 联合编码 radiance 与语义/身份 |
| identity calibration/resampling | 场参数 | 一致实例表示 | 跨时间稳定实例身份 |

## Key Results
论文声称在 HyperNeRF/Neu3D 上新视角 panoptic segmentation 与 open-vocab 4D querying 优于 SoTA（摘要级）。

## Assumptions
需要逐场景训练（可微 rasterization 优化）与输入实例 masks；动态多视图 RGB；不涉及跨模态图像-点云配准。

## Limitations / Failure Modes (未解决/回避/失效条件)
- 需要训练且依赖输入 mask；连续 instance field 是场景特定 learned 表示，不能直接用于当前 training-free single-pair registration。
- 未处理无色点云侧实例场或无标签实例身份。

## Reusable Ingredients
“连续实例场”术语/形式（occupancy × instance distribution）可作为概念参考；我们必须做 training-free、跨模态可观测的场，不能照搬 learned Gaussian。

## Open Questions
- 如何将该论文的实例/对象级机制与当前 training-free 2D-3D 单帧粗配准及无色 target 约束结合？需用最小可证伪实验验证。

## Relevance to This Project
用户“实例场”概念可借其连续/概率思路，但该文不是配准方法，不能作为直接 baseline/novelty 阻挡。
