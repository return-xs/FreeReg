---
type: paper
node_id: paper:keetha2025_mapanything
title: "MapAnything: Universal Feed-Forward Metric 3D Reconstruction"
authors: ["Nikhil Keetha", "Norman Müller", "Johannes Schönberger", "Lorenzo Porzi"]
year: 2025
venue: "arXiv 2509.13414"
external_ids:
  arxiv: "2509.13414"
tags: ["feed-forward", "metric reconstruction", "geometric conditioning", "multi-view"]
added: 2026-12-18T00:00:00Z
---

# MapAnything: Universal Feed-Forward Metric 3D Reconstruction

## 核心贡献与模块
- 统一 transformer 输入一或多张图像 + 可选几何（内参、位姿、深度、部分重建），直接回归 metric 3D 场景几何和相机；分解表示为 depth maps、local ray maps、camera poses、global metric scale。
- 支持多任务：无标定 SfM、标定 depth completion、多视图重建等；提示可作为单视图 RGB+稀疏深度条件的几何先验。
- 原文明确限制：部分视图无图像的情况不在支持范围；本项目只有源视图有 RGB、目标点云无 RGB，因此不能直接把 target 当无图视图塞入。

## 局限与失效
- 错误初值/错误投影可被模型合理化；不是配准算法本身；重量级模型与未验证延迟；不处理目标无色点云的无图视图。
- 本机无代码/权重；训练数据污染与 7Scenes/ScanNet 重叠需审计。

## 对本项目
- 若做“源 RGB 视图内稀疏深度条件反馈更新位姿”探索，必须用目标原始点留出分组/打乱 RGB 对照证明模型真的在解释观测而非复制条件；当前不列为可立即 pilot 的 top。
