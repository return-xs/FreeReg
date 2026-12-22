---
type: paper
node_id: paper:tirado2025_anycalib
title: "AnyCalib: On-Manifold Learning for Model-Agnostic Single-View Camera Calibration"
authors: ["Javier Tirado-Garín", "Javier Civera"]
year: 2025
venue: "ICCV 2025; arXiv 2503.12701"
external_ids:
  arxiv: "2503.12701"
tags: ["camera calibration", "single view", "foundation"]
added: 2026-12-18T00:00:00Z
---

# AnyCalib: On-Manifold Learning for Model-Agnostic Single-View Camera Calibration

## 核心贡献
- 从单张任意图像回归每像素射线（ray map），闭式恢复针孔/Brown-Conrady/Kannala-Brandt 等模型内参；不依赖消失点或重力等外参线索。
- 与本项目关系：若源内参不属于任务给定输入，可作为冻结源内参估计候选；不是配准方法。
## 局限
- 估计误差/模型假设影响几何；非任务专用但训练式；有广角畸变时需正确模型；本机权重未核实。
