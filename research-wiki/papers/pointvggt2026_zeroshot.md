---
type: paper
node_id: paper:pointvggt2026_zeroshot
title: "PointVGGT: Zero-shot Multi-view RGB-D Point Cloud Registration with Visual Geometry Foundation Priors"
authors: ["待补"]
year: 2026
venue: "arXiv 2026"
external_ids:
  arxiv: "2610.11612"
  doi: null
  s2: null
tags: ["zero-shot", "rgbd", "foundation-model", "refinement"]
added: 2026-11-30T13:15:00Z
---

# PointVGGT: Zero-shot Multi-view RGB-D Point Cloud Registration with Visual Geometry Foundation Priors

## One-line thesis
用 VGGT 视觉几何基础先验做零样本多视角 RGB-D 配准，后接体素空间哈希对应精修与 IRLS 运动-only bundle adjustment。

## Method (from summary)
- foundation-then-refinement：VGGT 提供几何先验，空间哈希体素化精修对应。
- IRLS motion-only BA 优化位姿。

## Relevance to This Project
- “对应精修 + 鲁棒位姿”与本项目 PnP/三维—三维对照同层；但依赖 VGGT 大模型，推理成本高。
- 体素空间哈希精修是训练无关的工程点，可用于大场景稀疏点云；室内小场景收益待验证。

## Limitations
- 重型基础模型；不是轻量匹配后处理。
- 需要多视角 RGB-D，不是单图—点云。

## Source
- https://arxiv.org/abs/2610.11612
