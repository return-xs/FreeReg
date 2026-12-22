---
type: paper
node_id: paper:freeze2023
title: "FreeZe: Training-free zero-shot 6D pose estimation with geometric and vision foundation models"
authors: FreeZe authors
year: 2023
venue: "arXiv 2312.00947"
evidence_level: arXiv metadata
added: 2026-12-20T00:00:00Z
---

# FreeZe: Training-free zero-shot 6D pose estimation with geometric and vision foundation models

## One-line thesis
用几何+视觉基础模型做 training-free 零样本 6D 位姿估计；含假设生成/匹配和验证。

## Problem / Gap
无需训练的零样本对象位姿。

## Method / Modules
frozen foundation models + geometric correspondence/pose scoring。

## Key Results
本笔记为 novelty-check 对标记录；具体数字未在本轮独立核对（证据级别见 frontmatter）。

## Limitations / Failure Modes / 与本任务区别
已经是 training-free 位姿代表性工作；但其对象设定/模型/多视图等条件与本任务不同；不能以 training-free 本身作新颖点。

## Reusable Ingredients / 强制区分
- 本任务为 training-free、单帧 RGB+DA3 预测深度 → 无色 target 点云的全局 SE(3) 粗配准；不训练、无 GT/标签/ROI、无硬阈值分类、无 RoMa/FreeReg 分支。
- 不能仅凭“使用了 instance mask/投影几何/有向深度”主张首创；必须用同支持/同预算对照（无方向、方向打乱、单侧符号翻转、DA3-only、伪分组、现有结构通道）证明新增信息。
