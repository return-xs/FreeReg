---
type: paper
node_id: paper:dvpmvs2024_visibility_prior
title: "DVP-MVS: Synergize Depth-Edge and Visibility Prior for Multi-View Stereo"
authors: []
year: 2024
venue: "arXiv 2024"
external_ids:
  arxiv: "2412.11578"
  doi: null
  s2: null
tags: ["visibility", "occlusion", "mvs", "depth"]
added: 2026-12-03T19:00:00Z
---

# DVP-MVS: Synergize Depth-Edge and Visibility Prior for Multi-View Stereo

## One-line thesis
用深度边缘和可见性先验约束多视角立体匹配，把“被前景挡住、不应参与代价聚合”的像素显式排掉。

## Problem / Gap
多视角立体在遮挡、深度不连续和弱纹理处，对称的匹配代价会把“背景在另一视角被挡住”误判成几何不一致；传统左右一致性只能事后剔点，不能指导代价聚合。

## Method
从参考视角的深度边缘出发构造变形/可见性先验，在代价聚合前把不可见区域降权或排除；与边缘对齐的深度恢复结合，减少遮挡边界处的错误。

## Key Results
摘要层面报告在多个 MVS 基准上改善完整度和边界精度；具体数值需读全文。

## Assumptions
多视角图像已标定；参考视角深度大致可用；遮挡主要由深度不连续造成。

## Limitations / Failure Modes
面向稠密图像 MVS，不处理“单目深度 + 稀疏点云”的跨模态情形；可见性来自图像深度边缘，不来自点云渲染。

## Reusable Ingredients
“可见性先验 → 代价聚合前降权”的机制；深度边缘作为遮挡边界线索；左右一致性的软版本（不是硬剔点）。

## Open Questions
把可见性先验从图像 MVS 迁到“点云渲染回源视角”的评分里，能否修复本项目发现的“遮挡像素被当成误差”问题？

## Relevance to This Project
直接支撑本轮的可见性一致评分模块：当前 FreeReg 的归一化渲染分把所有被渲染到的像素都计入误差，遮挡背景被当成错误；DVP-MVS 说明这类像素应在代价聚合前排除或降权。

## Source
- https://arxiv.org/abs/2412.11578
