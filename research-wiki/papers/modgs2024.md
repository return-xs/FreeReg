---
type: paper
node_id: paper:modgs2024
title: "MoDGS: Dynamic Gaussian Splatting from Casually-captured Monocular Videos with Depth Priors"
authors: MoDGS authors
year: 2024
venue: "arXiv 2406.00434 (ICLR 2025)"
evidence_level: arXiv metadata
added: 2026-12-20T00:00:00Z
---

# MoDGS: Dynamic Gaussian Splatting from Casually-captured Monocular Videos with Depth Priors

## One-line thesis
单目随意视频动态 Gaussian splatting + depth priors；包含预测深度与渲染深度成对顺序/一致性处理（§3.3）。

## Problem / Gap
动态重建中深度先验与渲染深度一致性。

## Method / Modules
depth priors + pairwise/ordinal depth consistency + Gaussian splatting.

## Key Results
本笔记为 novelty-check 对标记录；具体数字未在本轮独立核对（证据级别见 frontmatter）。

## Limitations / Failure Modes / 与本任务区别
说明成对深度顺序一致性已有先例；directed occlusion ownership 数学上可写成边界加权深度残差局部差分（Δs−Δt = r(u+δn)−r(u−δn), r=h(Ds)−h(Dt)），必须正面承认并证明不只是换名。

## Reusable Ingredients / 强制区分
- 本任务为 training-free、单帧 RGB+DA3 预测深度 → 无色 target 点云的全局 SE(3) 粗配准；不训练、无 GT/标签/ROI、无硬阈值分类、无 RoMa/FreeReg 分支。
- 不能仅凭“使用了 instance mask/投影几何/有向深度”主张首创；必须用同支持/同预算对照（无方向、方向打乱、单侧符号翻转、DA3-only、伪分组、现有结构通道）证明新增信息。
