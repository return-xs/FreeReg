---
type: paper
node_id: paper:foundationpose2023
title: "FoundationPose: Unified 6D Pose Estimation and Tracking of Novel Objects"
authors: FoundationPose authors
year: 2023
venue: "arXiv 2312.08344 (CVPR 2024)"
evidence_level: arXiv metadata
added: 2026-12-20T00:00:00Z
---

# FoundationPose: Unified 6D Pose Estimation and Tracking of Novel Objects

## One-line thesis
统一新物体 6D 姿态估计/跟踪；包含 render–refine–rank 与生成式位姿假设。

## Problem / Gap
新物体零样本 6DoF 需要模型/渲染与多假设排序。

## Method / Modules
render-refine-rank + neural object field 等（含训练组件）。

## Key Results
本笔记为 novelty-check 对标记录；具体数字未在本轮独立核对（证据级别见 frontmatter）。

## Limitations / Failure Modes / 与本任务区别
render/refine/rank 验证机制相关；但其设定一般有对象模型/训练，不是 training-free 单帧 RGB→无色点云全局位姿；需明确区分且不能忽略其验证机制先例。

## Reusable Ingredients / 强制区分
- 本任务为 training-free、单帧 RGB+DA3 预测深度 → 无色 target 点云的全局 SE(3) 粗配准；不训练、无 GT/标签/ROI、无硬阈值分类、无 RoMa/FreeReg 分支。
- 不能仅凭“使用了 instance mask/投影几何/有向深度”主张首创；必须用同支持/同预算对照（无方向、方向打乱、单侧符号翻转、DA3-only、伪分组、现有结构通道）证明新增信息。
