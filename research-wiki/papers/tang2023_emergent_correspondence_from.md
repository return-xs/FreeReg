---
type: paper
node_id: paper:tang2023_emergent_correspondence_from
title: "Emergent Correspondence from Image Diffusion"
authors: ["Luming Tang", "Menglin Jia", "Qianqian Wang", "Cheng Perng Phoo", "Bharath Hariharan"]
year: 2023
venue: "arXiv"
external_ids:
  arxiv: "2306.03881"
  doi: null
  s2: null
tags: ["freereg", "training-free"]
added: 2026-11-29T14:29:37Z
---

# Emergent Correspondence from Image Diffusion

## One-line thesis
真实图像直接加噪后读取冻结扩散中间层，不需训练；不能代表深度隐变量性能。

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

> Finding correspondences between images is a fundamental problem in computer vision. In this paper, we show that correspondence emerges in image diffusion models without any explicit supervision. We propose a simple strategy to extract this implicit knowledge out of diffusion networks as image features, namely DIffusion FeaTures (DIFT), and use them to establish correspondences between real images. Without any additional fine-tuning or supervision on the task-specific data or annotations, DIFT is able to outperform both weakly-supervised methods and competitive off-the-shelf features in identifying semantic, geometric, and temporal correspondences. Particularly for semantic correspondence, DIFT from Stable Diffusion is able to outperform DINO and OpenCLIP by 19 and 14 accuracy points respectively on the challenging SPair-71k benchmark. It even outperforms the state-of-the-art supervised methods on 9 out of 18 categories while remaining on par for the overall performance. Project page: https://diffusionfeatures.github.io

