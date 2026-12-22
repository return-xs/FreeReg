---
type: paper
node_id: paper:hruby2026_one_affine_correspondence
title: "Relative Pose and Shift from a Single Affine Correspondence and Monodepth"
authors: ["Petr Hruby", "Daniel Barath"]
year: 2026
venue: "arXiv 2612.19920"
external_ids:
  arxiv: "2612.19920"
tags: ["minimal solver", "affine correspondence", "monodepth", "relative pose"]
added: 2026-12-18T00:00:00Z
---

# Relative Pose and Shift from a Single Affine Correspondence and Monodepth

## 核心贡献与模块
- 结合一个局部仿射对应（包含位置 + 局部 warp Jacobian）与单目深度（per-image scale/shift 未知），闭式求两视图相对位姿与深度 shift；415 ns 求解；减少 RANSAC 最小样本，适合极低重叠/少对应。
- 本机无公开代码（README 状态需核查）；跨模态版本需重新推导且目标侧为真实米制深度。

## 局限与失效
- 单仿射对应同时携带尺度/剪切/旋转/深度梯度，噪声/遮挡/插值误差会放大；模式切换、重复纹理、目标深度空洞破坏导数。
- 原文主要是 RGB-RGB + monodepth，不是 image↔无色点云；不能把公式直接照搬。

## 对本项目
- 可作为“局部仿射匹配驱动微分位姿求解”的远期候选；pilot 需自实现/数值校验并与点对应、打乱 Jacobian 对照。实现成本高、不确定性强，当前不作为 top3。
