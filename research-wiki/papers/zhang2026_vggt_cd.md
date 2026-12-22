---
type: paper
node_id: paper:zhang2026_vggt_cd
title: "VGGT-CD: Training-Free Robust Registration for 3D Change Detection"
authors: ["Wei Zhang", "Songhua Li", "Yihang Wu", "Qiang Li", "Qi Wang"]
year: 2026
venue: "arXiv 2605.16859"
external_ids:
  arxiv: "2605.16859"
tags: ["training-free", "VGGT", "multi-view", "registration"]
added: 2026-12-18T00:00:00Z
---

# VGGT-CD: Training-Free Robust Registration for 3D Change Detection

## 解决的问题与创新点
- 无训练 pipeline：用 VGGT 从多视角图像得到 dense point cloud，解决跨时间重建的尺度歧义、场景变化导致配准被动态物体破坏、边缘飞点噪声。
- 粗阶段：稀疏 keyframe joint inference 建立统一 metric space 与初始 Sim(3) 先验；细阶段：用静态背景对应纯化 dense reconstruction；闭式 centroid alignment + 锁 scale/rotation 精化 translation；residual self-check 保证 non-degradation。
- 模块分工：VGGT 基础重建；静态背景对应净化；闭式对齐；self-check。**training-free**（用现成 VGGT 权重，无任务训练）。

## 失效与未解决
- 输入需要多视角图像（有 RGB），不是单图→无 RGB 点云；跨时段动态场景仍需静态假设；未验证跨传感器/跨室内大视角或低重叠；VGGT 自身对相机位姿差异和深度尺度偏差敏感。
- 精度主要在轨迹/变化图，不是严格单对 pose RR；依赖特征对应质量与静态分割；重型 backbone 延迟未重点讨论。

## 对本项目
- 证明 VGGT 类 visual geometry foundation 的 training-free 多视图重建可做事先 Sim3/对应 pipeline；但我们的 target 只有单帧点云无 RGB，若想用 VGGT 必须解决 target 几何→可视图的桥（或改成直接几何配准）。
- 可借鉴粗阶段联合推理 + 细阶段 static correspondence purification + residual self-check 的防退化设计，不能把 VGGT 当已具备跨模态能力。
