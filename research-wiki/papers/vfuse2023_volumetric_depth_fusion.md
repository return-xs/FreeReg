---
type: paper
node_id: paper:vfuse2023_volumetric_depth_fusion
title: "V-FUSE: Volumetric Depth Map Fusion with Long-Range Constraints"
authors: []
year: 2023
venue: "arXiv 2023"
external_ids:
  arxiv: "2308.08715"
  doi: null
  s2: null
tags: ["depth-fusion", "volumetric", "visibility", "free-space"]
added: 2026-12-03T19:00:00Z
---

# V-FUSE: Volumetric Depth Map Fusion with Long-Range Constraints

## One-line thesis
把多张深度图融进体素占用场，用可见性/自由空间约束（而不只是深度差）判断一个表面是否被支持。

## Problem / Gap
逐像素深度融合对噪声和离群深度敏感，深度差小不等于几何一致；遮挡和自由空间没有被显式建模。

## Method
把深度图转成沿射线的占用/自由空间证据，融合成长程约束的体素场，再由体素场提取表面。

## Key Results
摘要层面报告在深度补全/融合基准上改善完整度与精度；具体数值需读全文。

## Assumptions
多视角位姿已知；深度图密度足够；体素分辨率可接受。

## Limitations / Failure Modes
需要多视角；单张单目深度 + 单帧点云的自由空间证据很稀疏；体素化有分辨率/内存代价。

## Reusable Ingredients
“自由空间 vs 表面 vs 被遮挡”的三态占用建模；沿射线的可见性证据，而不是逐像素深度差。

## Open Questions
把三态占用用到“目标点云渲染回源视角”的评分上：渲染表面在观测深度之前 = 自由空间冲突；之后 = 可能被遮挡；接近 = 表面支持。这个三态模型能否替代当前的双边误差？

## Relevance to This Project
直接支撑本文档提出的“可见性一致深度似然”：当前评分把“之后（遮挡）”也算成误差，V-FUSE 的体素占用视角给出了正确的三态处理。

## Source
- https://arxiv.org/abs/2308.08715
