---
type: paper
node_id: paper:depthcov2023
title: "DepthCov: Learning a Depth Covariance Function"
authors: DepthCov authors
year: 2023
venue: "CVPR 2023"
evidence_level: secondary citation from novelty reviewer
added: 2026-12-20T00:00:00Z
---

# DepthCov: Learning a Depth Covariance Function

## One-line thesis
学习深度协方差函数，用于深度相关误差建模、概率推断与几何/位姿估计。

## Problem / Gap
逐像素独立假设忽略深度空间相关误差；需协方差建模。

## Method / Modules
depth covariance function / probabilistic inference for pose & geometry.

## Key Results
本笔记为 novelty-check 对标记录；具体数字未在本轮独立核对（证据级别见 frontmatter）。

## Limitations / Failure Modes / 与本任务区别
⑥实例相关深度误差场的直接先例（深度相关性/协方差/概率推断）；新意只能是冻结实例成员场构造误差分组 vs 深度协方差/空间分区。

## Reusable Ingredients / 强制区分
- 本任务为 training-free、单帧 RGB+DA3 预测深度 → 无色 target 点云的全局 SE(3) 粗配准；不训练、无 GT/标签/ROI、无硬阈值分类、无 RoMa/FreeReg 分支。
- 不能仅凭“使用了 instance mask/投影几何/有向深度”主张首创；必须用同支持/同预算对照（无方向、方向打乱、单侧符号翻转、DA3-only、伪分组、现有结构通道）证明新增信息。
