---
type: paper
node_id: paper:phosa2020
title: "PHOSA: A 3D Human-Object Pose Estimation Method"
authors: PHOSA authors
year: 2020
venue: "ECCV 2020"
evidence_level: secondary citation from novelty reviewer
added: 2026-12-20T00:00:00Z
---

# PHOSA: A 3D Human-Object Pose Estimation Method

## One-line thesis
实例掩码 + 渲染深度 + ordinal depth loss 联合约束人物/物体位姿和空间排列；有可分别渲染的实例 mesh 和身份。

## Problem / Gap
单图人物-物体相对位姿/遮挡关系推断。

## Method / Modules
实例 mask/渲染深度/ordinal depth 约束对象位姿与排列。

## Key Results
本笔记为 novelty-check 对标记录；具体数字未在本轮独立核对（证据级别见 frontmatter）。

## Limitations / Failure Modes / 与本任务区别
说明“实例掩码+渲染深度+有序深度约束”已有先例；本计划无目标实例 mesh/分解/身份，只有单帧无色点云；必须证明在该更弱观测条件下的有效性。

## Reusable Ingredients / 强制区分
- 本任务为 training-free、单帧 RGB+DA3 预测深度 → 无色 target 点云的全局 SE(3) 粗配准；不训练、无 GT/标签/ROI、无硬阈值分类、无 RoMa/FreeReg 分支。
- 不能仅凭“使用了 instance mask/投影几何/有向深度”主张首创；必须用同支持/同预算对照（无方向、方向打乱、单侧符号翻转、DA3-only、伪分组、现有结构通道）证明新增信息。
