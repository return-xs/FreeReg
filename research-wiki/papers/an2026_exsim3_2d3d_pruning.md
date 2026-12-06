---
type: paper
node_id: paper:an2026_exsim3_2d3d_pruning
title: "Ex-Sim(3)-Reg: 2D-3D Correspondence Pruning via Extended Sim(3) Registration"
authors: ["Pei An", "Muyao Peng", "Junfeng Ding", "Jiaqi Yang", "Liangliang Nan"]
year: 2026
venue: "ECCV 2026"
external_ids:
  arxiv: "2608.28096"
  doi: null
  s2: null
tags: ["freereg", "training-free", "geometry", "scale"]
added: 2026-11-30T07:56:00Z
---

# Ex-Sim(3)-Reg: 2D-3D Correspondence Pruning via Extended Sim(3) Registration

## One-line thesis
把带单目深度先验的 2D-3D 对应剪枝写成“逐对应尺度扰动”的扩展 Sim(3)：距离比投票估粗尺度、尺度参数化兼容图、最大团、稳健 SE(3)、P3P 细化；方法本身无学习参数，外围用预训练 2D3D-MATR。

## Problem / Gap
单目深度有尺度歧义和空间非均匀误差；标准 Sim(3) 只允许一个全局尺度，会把受局部深度噪声扰动的真内点当外点剪掉。

## Method
p_i = s_i R q_i + t, s_i = s·δ_i；自适应投票估全局尺度；在尺度参数化兼容图上搜最大团；降到稳健 SE(3)；RANSAC-P3P 细化。

## Key Results
摘要层面报告最高 24.7% 配准召回提升（7-Scenes、RGBD-V2、ScanNet、TUM）。本轮只取得摘要与项目页，全文 PDF 未下载。

## Assumptions
深度先验可用；对应关系由外部匹配器给出；兼容性在某个共同尺度下近似成立。

## Limitations / Failure Modes
作者 README 提示其数据由 RGB-D 生成、真值位姿为单位阵，非单位真值时可能不稳；外围匹配器为预训练模型，不是严格全链路训练无关。

## Reusable Ingredients
距离比投票、尺度参数化兼容图、一致子集选择；可接到 FreeReg 的 3D-3D 带尺度求解，但需在真实非单位真值上验证。

## Open Questions
在 ZoeDepth 这类逐点误差更大的深度上，粗尺度投票是否仍能选对子集；M≤400 时最大团的时延是否满足三倍上限。

## Links
- 代码：https://github.com/anpei96/ex-sim3-demo
- 项目页：https://eccv.ecva.net/virtual/2026/poster/4129
