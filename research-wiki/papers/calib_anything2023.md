---
type: paper
node_id: paper:calib_anything2023
title: "Calib-Anything: Zero-training LiDAR-Camera Extrinsic Calibration Method Using Segment Anything"
authors: Calib-Anything authors
year: 2023
venue: "arXiv 2306.02656"
evidence_level: arXiv metadata + reviewer full-text citation
added: 2026-12-20T00:00:00Z
---

# Calib-Anything: Zero-training LiDAR-Camera Extrinsic Calibration Method Using Segment Anything

## One-line thesis
零训练利用 SAM 单侧掩码；候选外参投影点云；按掩码内点云法向、反射强度和几何分组一致性评分，无需目标实例对应或额外训练。

## Problem / Gap
LiDAR-camera 外参标定需人工/专用目标；SAM 提供无需训练的类无关 mask。

## Method / Modules
SAM mask + 候选位姿投影 + mask 内属性一致性评分/优化。

## Key Results
本笔记为 novelty-check 对标记录；具体数字未在本轮独立核对（证据级别见 frontmatter）。

## Limitations / Failure Modes / 与本任务区别
与“source mask + 投影 target geometry 一致性”极接近；本计划区别是 directed occlusion boundary side depth order + single-frame global 6DoF + DA3；不能宣称 source-mask/target-geometry verification 首创。

## Reusable Ingredients / 强制区分
- 本任务为 training-free、单帧 RGB+DA3 预测深度 → 无色 target 点云的全局 SE(3) 粗配准；不训练、无 GT/标签/ROI、无硬阈值分类、无 RoMa/FreeReg 分支。
- 不能仅凭“使用了 instance mask/投影几何/有向深度”主张首创；必须用同支持/同预算对照（无方向、方向打乱、单侧符号翻转、DA3-only、伪分组、现有结构通道）证明新增信息。
