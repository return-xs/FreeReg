---
type: paper
node_id: paper:planareloc2026_planar_relocalization
title: "PlanaReLoc: Camera Relocalization in 3D Planar Primitives via Region-Based Structure Matching"
authors: ["Hanqiao Ye", "Yuzhou Liu", "Yangdong Liu", "Shuhan Shen"]
year: 2026
venue: "CVPR 2026 (arXiv 2603.20818)"
external_ids:
  arxiv: "2603.20818"
  doi: null
tags: ["planar-primitives", "cross-modal", "relocalization", "learned-matcher", "closest-prior"]
added: 2026-12-14T00:00:00Z
---

# PlanaReLoc

## One-line thesis
平面基元跨模态 6-DoF 重定位：单目平面恢复（MoGe-2 + 顺序 RANSAC）→ 学习式平面匹配（允许一对多/过分割/不可匹配）→ **两平面对最小解 RANSAC** 求旋转 → **联合估计平移与尺度 `(t,s)`（Eq.7）** → 位姿精化；ScanNet/12Scenes，无需彩色地图或逐场景训练。

## Problem / Gap
- 结构重定位长期依赖点对应/回归；无纹理、无色地图、外观变化下点特征不可靠。
- 平面基元比点稳定、紧凑，但跨模态关联与平面位姿求解需要系统方案；过分割与重复结构是实际难点。

## Method（全文核对）
1. 单目平面恢复：MoGe-2 几何 + 顺序 RANSAC 平面拟合；纯几何模块（可区分共面但相邻的门/墙）。
2. 2D/3D 平面编码器（ViT/PointNet）+ 统一嵌入空间匹配；**允许一对多**（一个 map 平面对应多个 query 片段，处理过分割/遮挡），低 IoU 平面标为不可匹配。
3. **两对非平行法向平面对的最小解**确定 R；RANSAC 采样最小集，取最大内点集。
4. 由 Eq.6/7 **联合估 `t` 与尺度 `s`**：`min_{t,s} Σ ω(t^T n_j^m − d_j^m + s d_i^q)^2`；再精化位姿/平面 offset。
5. 退化（非平行法向对应 <3）用启发式回退；报告退化率 <2%。

## Assumptions
- 有预建 3D 平面地图（relocalization）；地图可无色/无纹理。
- 学习式跨模态匹配器可预训练（不逐场景训练）。
- 平面恢复的米制尺度可信（MoGe-2/metric）。

## Limitations / Failure Modes（论文自述 + 分析）
- **重复结构**：Fig.14 显示 6 个平面中 4 个正确匹配，仍无法拒绝错误匹配，生成错误位姿——正是“高置信、满秩但错误”的案例。
- 依赖学习式匹配器；跨传感器/训练分布外可能退化。
- 输出单一解；无多模态/可观测性证书；最大内点集选择在重复结构下会锁定错误模态。
- 大规模评测（ScanNet 7,735 测试对 + 12Scenes 1,023 对）说明 24 对 pilot 不足以支撑 CVPR 结论。

## Reusable Ingredients
- 两平面对最小解 + RANSAC 的假设生成；联合 `(t,s)` 线性最小二乘；一对多匹配/过分割处理；平面匹配 precision/recall 评测。
- 其 Fig.14 是我们“解集收缩/多模态”动机的直接证据。

## Relevance to This Project
**最接近的正式基线**，不是“学习式上限”。不能再称“它无尺度问题/Sim(3) 是新差异”。我们的可主张差异只有一个：
> 在相同平面提取与相同匹配分数下，把可观测性（Jacobian 秩/零空间/logdet）放进假设评分与选择，并保留相互分离的近最优位姿模态，以降低同覆盖率下的灾难错误率。
必做 2×2：learned/training-free score × vanilla/ours backend；主指标灾难率、top-K 模态召回，而非平均 RR。其代码本地没有，官方仓库当前仅 README/assets；M2 前需拉取真正源码或向作者索要。

## Source
- https://arxiv.org/abs/2603.20818
- https://arxiv.org/html/2603.20818v1（全文核对）
- https://github.com/3dv-casia/PlanaReLoc
