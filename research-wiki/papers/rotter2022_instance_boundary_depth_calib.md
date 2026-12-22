---
type: paper
node_id: paper:rotter2022_instance_boundary_depth_calib
title: "Rotter et al., Remote Sensing 2022 — instance boundary directional depth calibration"
authors: Rotter et al.
year: 2022
venue: "Remote Sensing 14(11):2531 (DOI 10.3390/rs14112531)"
evidence_level: secondary citation from novelty-check reviewer (not independently full-text verified)
added: 2026-12-20T00:00:00Z
---

# Rotter et al., Remote Sensing 2022 — instance boundary directional depth calibration

## One-line thesis
冻结预训练 Mask R-CNN 分割车辆掩码；比较掩码上沿内外两带 LiDAR 深度，最大化“外侧远、内侧近”的有向差校准旋转；target 不需要 RGB/实例身份/CAD。

## Problem / Gap
单目相机-LiDAR外参/旋转校准缺少几何对应；车辆上沿有稳定近远结构。

## Method / Modules
单侧实例掩码 + 投影 LiDAR + 边界两侧有向深度差目标；多帧/硬筛选/只旋转。

## Key Results
本笔记为 novelty-check 对标记录；具体数字未在本轮独立核对（证据级别见 frontmatter）。

## Limitations / Failure Modes / 与本任务区别
②有向遮挡所有权最直接机制先例；必须正面区分：依赖车辆上沿固定近远先验、多帧统计、硬筛选、只校正旋转；本计划面向任意边界、单帧、完整 SE(3)、不完整目标几何，且用 DA3 局部深度顺序而非固定先验。

## Reusable Ingredients / 强制区分
- 本任务为 training-free、单帧 RGB+DA3 预测深度 → 无色 target 点云的全局 SE(3) 粗配准；不训练、无 GT/标签/ROI、无硬阈值分类、无 RoMa/FreeReg 分支。
- 不能仅凭“使用了 instance mask/投影几何/有向深度”主张首创；必须用同支持/同预算对照（无方向、方向打乱、单侧符号翻转、DA3-only、伪分组、现有结构通道）证明新增信息。
