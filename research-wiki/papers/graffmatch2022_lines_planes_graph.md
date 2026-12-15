---
type: paper
node_id: paper:graffmatch2022_lines_planes_graph
title: "GraffMatch: Global Matching of 3D Lines and Planes for Wide Baseline LiDAR Registration"
authors: ["Parker C. Lusk", "Devarth Parikh", "Jonathan P. How"]
year: 2022
venue: "IEEE RA-L 2022"
external_ids:
  arxiv: "2212.12745"
  doi: null
  s2: null
tags: ["3D line/plane", "图匹配", "training-free", "宽基线配准"]
added: 2026-12-15T00:00:00Z
---

# GraffMatch: Global Matching of 3D Lines and Planes for Wide Baseline LiDAR Registration

## One-line thesis

把 3D 线、平面统一表示为 affine Grassmannian 元素，给出对 SE(3) 不变的“线/面距离”，据此建对应一致性图并用 CLIPPER 找最大团，再做带线面约束的最小二乘配准；无初值、无学习描述子。

## Problem / Gap

- 宽基线 LiDAR 配准/回环无初值；点云大、外观方法受光照/视角影响。
- 线/面基元比点更省存储、定位更准，但现有全局匹配用 centroid / closest-point 表示，对平移/视角不正交、不具变换不变性；LiPMatch 用解释树 + unary/binary 约束，受视角依赖表示影响。
- 难点：无限线/面没有良定义 centroid；跨视角同一物理线/面必须有不依赖视角的几何不变量。

## Method

输入两帧 LiDAR 提取的 3D 线集 `L1,L2`、平面集 `π1,π2`。每条线用 affine Grassmannian `Graff(1,3)`、每平面 `Graff(2,3)`；先按 Proposition 1 把两条基元的 affine 分量平移到同一起点，再算 principal-angle 距离 `d_Graff`（平移不变），并乘尺度参数 ρ 把 principal angle 拉回线性区。把“源基元↔目标基元”作为一致性图节点（同类型才建初始对应；跨类型线-面距离仍用于一致性边），若两对应内部基元距离差 `< ε` 则连边、权 `exp(-c²/2σ²)`。用 CLIPPER 找最密一致团作为对应集，最后用带线/面方向与位置约束的最小二乘估 SE(3)。无训练、无描述子、无初始位姿。

### 架构总览

| 模块 | 输入 | 输出 | 作用 |
|---|---|---|---|
| Affine Grassmannian 表示 | 3D 线 / 平面 | `Graff(1,3)` / `Graff(2,3)` 元素 | 给无限直线/平面一个对平移良定义的表示 |
| 不变距离 `d_Graff` | 两个基元 | 距离 | 平移/旋转不变的一致性度量（需先 shift + ρ 缩放） |
| 一致性图 | 两帧线/面 + 候选对应 | 加权一致图 | 一个节点=一个候选对应；边=两对应内部距离一致 |
| CLIPPER 最大团 | 一致图 | inlier 对应集 | 抗高外点率的全局数据关联 |
| 线/面最小二乘 | 对应集 | SE(3) | 同时用方向和位置约束 |

## Key Results

- LiDAR 室外数据集；相对 centroid 表示成功配准率 1.7×，相对 closest-point 表示 3.5×（论文摘要）；180°/14 m 无初值示例误差 0.8°、12 cm。未报告 I2P 或 ScanNet 结果。

## Assumptions

- 两侧均由同一类传感器（LiDAR）提取线/面；类型与内点率较高时图匹配可用。
- 没有给线/面做跨模态识别，线不能匹配平面（同维度约束）。
- 尺度 ρ 需要按环境平均基元间距选择。

## Limitations / Failure Modes

1. **论文没解决的问题**：没有处理重复/对称结构导致的多个同样一致的最大团（输出单解）；没有给出线/面过分割/欠分割或跨视角重复性的处理。
2. **论文回避/没讨论的问题**：依赖两端都能稳定提取同一组 3D 线/面；cross-modal（RGB 单目深度 vs 无色点云）没有验证；计算量/在线 FPS 未作为主指标。
3. **什么场景会失效**：稀疏无色点云、平面少、室内容易只求出少数面；线/面大量重复（墙/桌沿平行）时距离不变量无法分辨身份；遮挡导致同一物理线长度/端点不可比。
4. **什么条件下会失败**：一致性阈值 ε 对噪声/尺度敏感；候选对应数 O(L1L2)，图节点可能上千，CLIPPER 最大团在稠密一致图上退化；仅同类型初始匹配会漏掉跨模态提取类别不一致的线。

## Reusable Ingredients

- 用**基元间不变量建一致性图**、不做描述子最近邻的思路；但本项目是跨模态、两侧基元集合规模小（<50 角点/边）、存在缺失，不能照搬最大团：需要允许 partial matching、分类型软兼容，且部分观测下距离不变量有噪。
- 把“线/面”也纳入一致性边的做法：即使某类型没有对应，也可作为上下文约束；对应我们“结构边-角点图”的二阶兼容设计。
- 最小二乘线/面约束：线方向（无向 ±）+ 位置；对应我们的角点位置 + 入射边方向联合残差。

## Open Questions

- 跨模态（DA3 单目深度 vs 点云）下，线/面的位置不变量受相干偏差影响有多大？是否必须用相对长度/夹角而非绝对距离？
- 当一侧只有 5–15 个基元且 20–40% 缺失时，最大团 vs RANSAC/谱匹配谁更稳？
- 把“边交点”作为节点、相邻边作为边，是否会比 GraffMatch 的直接线面一致性图更抗重复结构？

## Claims

- Affine Grassmannian 不变距离 + 一致性图最大团在宽基线同模态 LiDAR 回环上成功配准率显著高于 centroid/closest-point 表示（证据强度：中；论文 Table/摘要，未在跨模态/I2P 验证）。
- 线/面联合约束可无初值解位姿（证据强度：中；LiDAR 数据集）。

## Connections

与 `linepose2019_line_based`、`tim2025_edges_normals`、`planareloc2026_planar_relocalization` 同属几何基元配准；GraffMatch 的核心是“不变距离 + 全局图一致”，但假设同模态、两帧都可提充分基元。

## Relevance to This Project

- 能直接借鉴：用几何不变量而非描述子做二阶一致性；线和面都可参与一致性上下文；线方向无向化。
- 不能直接用的原因：GraffMatch 是 3D LiDAR↔3D LiDAR（同模态），不处理 RGB 单目深度相干偏差、部分观测与跨模态类型差异；没有角点/边交点表示；最大团 FPS 对 I2P 前馈预算不友好。
- 最小改造：节点改为“结构边交点（角点）”，边改为“连接两角点的结构边”；兼容度用相对距离/夹角 + 类型软约束；用稀疏兼容图 + 定预算 RANSAC，而非全图最大团；按协方差归一化。
