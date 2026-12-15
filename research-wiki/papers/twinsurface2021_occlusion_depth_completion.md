---
type: paper
node_id: paper:twinsurface2021_occlusion_depth_completion
title: "Depth Completion with Twin Surface Extrapolation at Occlusion Boundaries"
authors: ["Saif Imran", "et al."]
year: 2021
venue: "arXiv 2021"
external_ids:
  arxiv: "2104.02253"
  doi: null
  s2: null
tags: ["深度补全", "遮挡边界", "双表面", "深度图"]
added: 2026-12-15T00:00:00Z
---

# Depth Completion with Twin Surface Extrapolation at Occlusion Boundaries

## One-line thesis

稀疏深度补全在遮挡边界处不应插值（会把前景/背景糊在一起），而应用“双表面外推”：在遮挡边界区域同时表示前景和背景两个深度假设，再用 RGB 融合成单一深度。

## Problem / Gap

- 现有深度补全多按插值建模，在遮挡边界把深度插进物体之间的空隙，产生跨边界拖影/错误深度。
- 难点：遮挡边界处同一像素邻域有两个物理表面（前景/背景），单值回归无法表达双峰。

## Method

多假设双表面表示 + 非对称损失；网络学习在遮挡边界外推前景/背景表面并利用图像数据融合。推理从稀疏深度和 RGB 预测补全深度。

## Key Results

- 在深度补全 benchmark 上优于插值基线（具体数字未抄录；训练式）。

## Assumptions

- 需要训练；输入配对稀疏深度 + RGB；遮挡边界可从学习特征识别。

## Limitations / Failure Modes

1. 需要训练数据/GPU；测试时未见遮挡模式可失败。
2. 未讨论跨传感器尺度偏差/相机外参未知。
3. 失效场景：极稀疏、无纹理、遮挡边界非常宽、动态场景。
4. 失败条件：训练域外；双表面假设不成立（透明/镜面）。

## Reusable Ingredients

- **遮挡边界双表面原则**：target 深度孔洞/边缘处不能简单 inpaint/median（会把前后景糊在一起，制造假边）；应显式考虑前景/背景两个表面假设。
- 可用 training-free 版本：对 target 深度依赖的深度跳变/遮挡边，分别在前景和背景侧拟合局部平面/法向，不跨边界插值；用 RGB/DA3 分支判断边界归属。

## Open Questions

- training-free 的双表面外推在稀疏 target 深度上是否能比 inpaint+median 更好保留遮挡边？
- 如何避免把不可见的背景表面当观测？

## Claims

- 遮挡边界双表面表示比单值插值深度补全好（证据强度：中；学习式 benchmark）。

## Connections

与 `modot2025_occlusion_boundary_depth`、`deepdepthcompletion2018_rgbd`、`depthcut2017_multi_channel_depth_edges` 相关。

## Relevance to This Project

- 直接警示并改进 target 深度预处理：当前 `clean_depth` 的 inpaint+median 会跨深度跳变抹平/拖影，破坏结构边；下一步在 target 深度图边缘处用双表面/不跨边插值，并用 RGB 分支补全缺失侧。
- training-free 可做：局部平面拟合 + 侧别归属 + 不跨跳变插值。
