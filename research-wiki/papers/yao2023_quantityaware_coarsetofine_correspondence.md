---
type: paper
node_id: paper:yao2023_quantityaware_coarsetofine_correspondence
title: "Quantity-Aware Coarse-to-Fine Correspondence for Image-to-Point Cloud Registration"
authors: ["Gongxin Yao", "Yixin Xuan", "Yiwei Chen", "Yu Pan"]
year: 2023
venue: "arXiv"
external_ids:
  arxiv: "2307.07142"
  doi: null
  s2: null
tags: ["freereg", "image-point-cloud"]
added: 2026-11-30T03:34:58Z
---

# Quantity-Aware Coarse-to-Fine Correspondence for Image-to-Point Cloud Registration

## One-line thesis
学习式数量感知粗细对应后接 RANSAC-PnP，支持位姿后端对照但不是免训练融合方案。

## Problem / Gap
_TODO._

## Method
_TODO._

## Key Results
_TODO._

## Assumptions
_TODO._

## Limitations / Failure Modes
_TODO._

## Reusable Ingredients
_TODO._

## Open Questions
_TODO._

## Claims
_TODO._

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

## Relevance to This Project
_TODO._

## Abstract (original)

> Image-to-point cloud registration aims to determine the relative camera pose between an RGB image and a reference point cloud, serving as a general solution for locating 3D objects from 2D observations. Matching individual points with pixels can be inherently ambiguous due to modality gaps. To address this challenge, we propose a framework to capture quantity-aware correspondences between local point sets and pixel patches and refine the results at both the point and pixel levels. This framework aligns the high-level semantics of point sets and pixel patches to improve the matching accuracy. On a coarse scale, the set-to-patch correspondence is expected to be influenced by the quantity of 3D points. To achieve this, a novel supervision strategy is proposed to adaptively quantify the degrees of correlation as continuous values. On a finer scale, point-to-pixel correspondences are refined from a smaller search space through a well-designed scheme, which incorporates both resampling and quantity-aware priors. Particularly, a confidence sorting strategy is proposed to proportionally select better correspondences at the final stage. Leveraging the advantages of high-quality correspondences, the problem is successfully resolved using an efficient Perspective-n-Point solver within the framework of random sample consensus (RANSAC). Extensive experiments on the KITTI Odometry and NuScenes datasets demonstrate the superiority of our method over the state-of-the-art methods.

