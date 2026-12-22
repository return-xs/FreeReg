---
type: paper
node_id: paper:khafizov2026_robust3r
title: "Robust3R: Feed-Forward 3D Reconstruction from Unreliable Multimodal Data"
authors: ["Ramil Khafizov", "Artem Komarichev", "Ruslan Rakhimov", "Matvey Zaitsev"]
year: 2026
venue: "arXiv 2612.06591"
external_ids:
  arxiv: "2612.06591"
tags: ["feed-forward reconstruction", "missing RGB", "multimodal", "depth prior"]
added: 2026-12-18T00:00:00Z
---

# Robust3R: Feed-Forward 3D Reconstruction from Unreliable Multimodal Data

## 核心贡献与模块
- 面向不可靠多模态序列的 recurrent feed-forward 重建；depth 既可在 RGB 缺失时作为主要观测，也可在有 RGB 时作为辅助几何先验；interleaved evidence-to-prior feedback 条件化几何先验特征。
- 在 7Scenes/NeuralRGBD/TUM/ScanNet/Bonn 等做模态缺失/先验可靠性/序列长度鲁棒性基准；是训练式模型，不是 training-free。
- 与本项目关系：若权重可下载，来源 RGB-D+目标缺 RGB 深度帧的两帧非对称推断可作为工程基线；原文主要长序列，两帧大基线未证。

## 局限与失效
- 训练式、依赖长序列/状态，token/显存大；两帧与任意大视角基线性能未知；数据污染风险；官方权重可得性未核实（项目页访问失败）。
- 单帧无色目标点云需渲染为稀疏深度并缺 RGB mask；真的能按目标 scale 输出尚待验证。

## 对本项目
- 只作为“缺 RGB 的原生基础模型”远期候选/外部基线；若权重未核实下载，不进入可立即执行的 top3，也不能把直接调用包装为新算法。
