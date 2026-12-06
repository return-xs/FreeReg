---
type: paper
node_id: paper:goicp2016_global_registration
title: "Go-ICP: A Globally Optimal Solution to 3D ICP Point-Set Registration"
authors: ["Jiaolong Yang", "Hongdong Li", "Yunde Jia"]
year: 2016
venue: "IEEE TPAMI 2016 / arXiv 2016"
external_ids:
  arxiv: "1605.03344"
  doi: null
  s2: null
tags: ["global-optimization", "registration", "branch-and-bound"]
added: 2026-12-03T19:00:00Z
---

# Go-ICP: A Globally Optimal Solution to 3D ICP Point-Set Registration

## One-line thesis
在 SE(3) 上做分支定界，配合 ICP 的局部下界，给出两点集配准的全局最优解，不依赖初值。

## Problem / Gap
ICP 和它的变体都是局部方法，初值不好就落错盆地；随机重启也没有最优性保证。

## Method
把旋转空间分成球壳、平移空间分成立方体，用几何误差的下界剪枝；每个子域用 ICP 求局部解并更新上界。

## Key Results
在小规模点集上能稳定找到全局最优，代价是比局部 ICP 慢很多；大规模场景需要降采样。

## Assumptions
两点集有大体重叠；几何误差可定义；点数不能太大。

## Limitations / Failure Modes
计算量大；对部分重叠、外点、非刚性不鲁棒；单目深度噪声会让“全局最优”偏向错误的尺度/形状。

## Reusable Ingredients
“旋转分支定界 + 平移闭式/局部求解”的搜索框架；可以把几何误差换成我们的可见性渲染似然，得到“渲染一致性驱动的全局位姿搜索”。

## Open Questions
在 640×480 的源深度上，用低分辨率渲染做下界是否够紧？室内单帧的点云规模（约 1–3 万点）能否在 1 秒内完成粗搜索？

## Relevance to This Project
本项目的失败大量是“候选池里没有正确盆地”。Go-ICP 提供了免对应、免训练的全局搜索骨架；我们不需要它保证最优，只需要它补出 1–3 个新盆地。

## Source
- https://arxiv.org/abs/1605.03344
