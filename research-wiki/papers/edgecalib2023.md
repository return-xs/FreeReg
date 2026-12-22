---
type: paper
node_id: paper:edgecalib2023
title: "EdgeCalib: Multi-Frame Weighted Edge Features for Automatic Targetless LiDAR-Camera Calibration"
authors: EdgeCalib authors
year: 2023
venue: "arXiv 2310.16629"
evidence_level: arXiv metadata + reviewer citation
added: 2026-12-20T00:00:00Z
---

# EdgeCalib: Multi-Frame Weighted Edge Features for Automatic Targetless LiDAR-Camera Calibration

## One-line thesis
SAM 边界特征 + 距离场/几何边缘权重，做无目标 LiDAR-Camera 外参标定；多帧优化。

## Problem / Gap
无标定板自动外参标定；边缘在跨模态对齐中可用。

## Method / Modules
SAM 边缘、投影对齐、距离场/掩码一致性优化。

## Key Results
本笔记为 novelty-check 对标记录；具体数字未在本轮独立核对（证据级别见 frontmatter）。

## Limitations / Failure Modes / 与本任务区别
不能把“SAM 抑制纹理杂边 + 几何边界对齐”当创新；需证明 directed ownership/单帧 global 6DoF 超出已有边缘/距离场标定。

## Reusable Ingredients / 强制区分
- 本任务为 training-free、单帧 RGB+DA3 预测深度 → 无色 target 点云的全局 SE(3) 粗配准；不训练、无 GT/标签/ROI、无硬阈值分类、无 RoMa/FreeReg 分支。
- 不能仅凭“使用了 instance mask/投影几何/有向深度”主张首创；必须用同支持/同预算对照（无方向、方向打乱、单侧符号翻转、DA3-only、伪分组、现有结构通道）证明新增信息。
