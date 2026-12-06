---
type: paper
node_id: paper:bhat2023_zoedepth_zeroshot_transfer
title: "ZoeDepth: Zero-shot Transfer by Combining Relative and Metric Depth"
authors: ["Shariq Farooq Bhat", "Reiner Birkl", "Diana Wofk", "Peter Wonka", "Matthias Müller"]
year: 2023
venue: "arXiv"
external_ids:
  arxiv: "2302.12288"
  doi: null
  s2: null
tags: ["freereg", "training-free", "geometry"]
added: 2026-11-30T03:24:47Z
---

# ZoeDepth: Zero-shot Transfer by Combining Relative and Metric Depth

## One-line thesis
冻结 ZoeDepth 已有分箱概率可作深度可靠性的线索，但不是校准后的位姿置信度。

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

> This paper tackles the problem of depth estimation from a single image. Existing work either focuses on generalization performance disregarding metric scale, i.e. relative depth estimation, or state-of-the-art results on specific datasets, i.e. metric depth estimation. We propose the first approach that combines both worlds, leading to a model with excellent generalization performance while maintaining metric scale. Our flagship model, ZoeD-M12-NK, is pre-trained on 12 datasets using relative depth and fine-tuned on two datasets using metric depth. We use a lightweight head with a novel bin adjustment design called metric bins module for each domain. During inference, each input image is automatically routed to the appropriate head using a latent classifier. Our framework admits multiple configurations depending on the datasets used for relative depth pre-training and metric fine-tuning. Without pre-training, we can already significantly improve the state of the art (SOTA) on the NYU Depth v2 indoor dataset. Pre-training on twelve datasets and fine-tuning on the NYU Depth v2 indoor dataset, we can further improve SOTA for a total of 21% in terms of relative absolute error (REL). Finally, ZoeD-M12-NK is the first model that can jointly train on multiple datasets (NYU Depth v2 and KITTI) without a significant drop in performance and achieve unprecedented zero-shot generalization performance to eight unseen datasets from both indoor and outdoor domains. The code and pre-trained models are publicly available at https://github.com/isl-org/ZoeDepth .

