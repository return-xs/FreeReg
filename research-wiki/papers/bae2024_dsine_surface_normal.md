---
type: paper
node_id: paper:bae2024_dsine_surface_normal
title: "Rethinking Inductive Biases for Surface Normal Estimation (DSINE)"
authors: ["Gwangbin Bae", "Andrew J. Davison"]
year: 2024
venue: "CVPR 2024; arXiv 2403.00712"
external_ids:
  arxiv: "2403.00712"
tags: ["surface normal", "monocular", "inductive bias", "geometry prior"]
added: 2026-12-18T00:00:00Z
---

# DSINE: Rethinking Inductive Biases for Surface Normal Estimation

## 核心贡献与模块
- 单张 RGB 估计稠密表面法向；关键 inductive bias：(1) 每像素射线方向输入，(2) 学习相邻法向之间的相对旋转，得到清晰且分段平滑的预测；训练数据规模较小但有强跨域泛化。
- 模块：ray-conditioned feature backbone + 相邻相对旋转预测/迭代 refinement；不需要场景类型或几何阈值。
- 与本项目关系：冻结 RGB→normal 前端，可作为 DA3 深度之外独立的表面方向观测；**需要下载官方权重，不是本地现成**。

## 局限与失效
- 反光/透明/暗光/细结构/强透视下法向噪声；室内墙面等无纹理区域可能平滑假法向；存在尺度/倾角系统偏差。
- 提供法向不是深度/位置；用其修正源深度需要法向积分+锚定，可能改变尺度和局部形状；不解决完全重复平面的全局歧义。
- 与本项目 DA3 深度法向共享光源/几何先验时非独立，独立增益未知。

## 对本项目
- 可作为“独立 RGB 法向修复源几何”候选的冻结前端（如 Codex 首轮建议）；pilot 必须设 DA3 自导法向、空间打乱法向与同积分器对照，检验是否改善最终 pose 而非只看法向残差。
