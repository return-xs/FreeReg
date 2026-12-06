---
type: paper
node_id: paper:huang2026_depthi2p_generalized
title: "DepthI2P: Towards Generalized Image-to-Point Cloud Registration Leveraging Depth Estimation"
authors: ["Shujuan Huang", "Chunyu Lin", "Yao Zhao"]
year: 2026
venue: "IEEE Transactions on Multimedia"
external_ids:
  arxiv: null
  doi: "10.1109/TMM.2026.3733556"
  s2: null
tags: ["freereg", "training-free", "depth", "pose-retrieval"]
added: 2026-11-30T07:56:00Z
---

# DepthI2P: Towards Generalized Image-to-Point Cloud Registration Leveraging Depth Estimation

## One-line thesis
严格无训练：用深度估计模型构造显式几何代理，把配准变成深度分布对齐的位姿检索；可单独定位，也可作为已有方法的即插即用精修。

## Problem / Gap
学习式跨模态匹配的泛化受限；需要一种不依赖任务训练、还能处理尺度歧义与密度差异的配准方式。

## Method
复合深度一致性度量（尺度不变、抗密度与噪声）+ 粗到细位姿搜索；附带真值位姿附近局部凸性的理论分析。

## Key Results
摘要层面报告在 KITTI、nuScenes 上与学习式方法可竞争，并随深度估计质量提升而提升。全文未取得。

## Assumptions
深度估计质量足够；场景深度分布有判别性；搜索预算可控。

## Limitations / Failure Modes
整条检索管线，延迟需实测；作为 FreeReg 回退时可能超过三倍时延上限；对低纹理/重复结构的深度分布区分度未知。

## Reusable Ingredients
尺度不变的深度一致性度量、粗到细搜索、作为失败后回退的精修器。

## Open Questions
在本项目三库上的单对延迟与成功率；能否只取其精修阶段而不替换整条匹配。

## Links
- DOI: https://doi.org/10.1109/TMM.2026.3733556
