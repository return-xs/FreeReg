---
type: paper
node_id: paper:cvxpnpl2019_point_line_pose
title: "CvxPnPL: A Unified Convex Solution to the Absolute Pose Estimation Problem from Point and Line Correspondences"
authors: ["Anonymous (arXiv)"]
year: 2019
venue: "arXiv 1907.10545"
external_ids:
  arxiv: "1907.10545"
  doi: null
  s2: null
tags: ["点线PnP", "凸松弛", "SDP", "位姿估计"]
added: 2026-12-12T00:00:00Z
---

# CvxPnPL: A Unified Convex Solution to the Absolute Pose Estimation Problem from Point and Line Correspondences

## One-line thesis

把"点 + 线"混合对应的绝对位姿估计统一成一个 QCQP，经 Shor 松弛成 SDP，**凸**地求解，并能处理歧义配置。

## Problem / Gap

- 点对应缺乏结构跨度（近共面点集退化），线对应提供空间延展，但两者的求解器通常分开做；
- 现有线-PnP 或者闭式（易受噪声影响）或者局部优化（依赖初值、会落入错解）；
- 歧义配置下（如近平面、对称）会给出多个位姿解，需要能**枚举并筛选**。

## Method

输入 2D-3D 点与线的混合对应 → 统一二次约束二次规划 → SDP 松弛 → 凸求解 → 若存在多个候选解，
再用几何约束筛选。无需初值，天然处理点的近共面退化。

### 架构总览（模块清单）

| 模块 | 输入 | 输出 | 一句话作用 |
|---|---|---|---|
| 统一残差 | 点/线对应 | QCQP | 把两种对应写进同一目标 |
| 凸松弛 | QCQP | SDP | 全局可解 |
| 歧义处理 | 多解 | 候选位姿 | 枚举 + 筛选 |

## 对我们的直接启发

1. 我们的"顶面 8 点"就是**近共面退化**的典型；CvxPnPL 说明加入**线对应**（竖侧棱、墙-地交线）可以在同一个凸问题里解决，
   而不是我们现在的"8 点 PnP 出候选→事后精化"。
2. 我们已有的可靠竖棱（右桶 0.87/2.88 px、左桶右棱 3.78 px）正好可作为线对应输入。
3. 需要注意：CvxPnPL 要求线对应是**正确的关联**；我们还需解决"哪条图像棱 ↔ 哪条 3D 棱"的关联（可用 Manhattan/重力方向约束）。

## Limitations

- 求解器是 SDP，规模受限于约束数量；我们只有 3-4 条线 + 8 点，完全够用。
- 论文未处理跨模态（云 vs 图）的尺度/外参未知情形。

## 对应我们的哪个实验

E58（line-PnP）。
