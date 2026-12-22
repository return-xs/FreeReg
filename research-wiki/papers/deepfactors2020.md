---
type: paper
node_id: paper:deepfactors2020
title: "DeepFactors: Real-Time Probabilistic Dense Monocular SLAM"
authors: DeepFactors authors
year: 2020
venue: "arXiv 2001.05049"
evidence_level: arXiv metadata
added: 2026-12-20T00:00:00Z
---

# DeepFactors: Real-Time Probabilistic Dense Monocular SLAM

## One-line thesis
实时概率稠密单目 SLAM，低维深度/位姿联合概率估计并处理深度不确定性。

## Problem / Gap
实时稠密SLAM的深度不确定性与尺度/位姿耦合。

## Method / Modules
low-dimensional depth factors + probabilistic dense SLAM.

## Key Results
本笔记为 novelty-check 对标记录；具体数字未在本轮独立核对（证据级别见 frontmatter）。

## Limitations / Failure Modes / 与本任务区别
⑥协方差/低维深度变量与位姿联合估计先例；不能把低秩相关误差模型自身当新算法。

## Reusable Ingredients / 强制区分
- 本任务为 training-free、单帧 RGB+DA3 预测深度 → 无色 target 点云的全局 SE(3) 粗配准；不训练、无 GT/标签/ROI、无硬阈值分类、无 RoMa/FreeReg 分支。
- 不能仅凭“使用了 instance mask/投影几何/有向深度”主张首创；必须用同支持/同预算对照（无方向、方向打乱、单侧符号翻转、DA3-only、伪分组、现有结构通道）证明新增信息。
