---
type: paper
node_id: paper:cavalli2020_adalam_revisiting_handcrafted
title: "AdaLAM: Revisiting Handcrafted Outlier Detection"
authors: ["Luca Cavalli", "Viktor Larsson", "Martin Ralf Oswald", "Torsten Sattler", "Marc Pollefeys"]
year: 2020
venue: "arXiv"
external_ids:
  arxiv: "2006.04250"
  doi: null
  s2: null
tags: ["freereg", "training-free", "geometry"]
added: 2026-11-30T03:24:45Z
---

# AdaLAM: Revisiting Handcrafted Outlier Detection

## One-line thesis
手工局部图像对应过滤；跨图像到点云坐标需额外验证。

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

> Local feature matching is a critical component of many computer vision pipelines, including among others Structure-from-Motion, SLAM, and Visual Localization. However, due to limitations in the descriptors, raw matches are often contaminated by a majority of outliers. As a result, outlier detection is a fundamental problem in computer vision, and a wide range of approaches have been proposed over the last decades. In this paper we revisit handcrafted approaches to outlier filtering. Based on best practices, we propose a hierarchical pipeline for effective outlier detection as well as integrate novel ideas which in sum lead to AdaLAM, an efficient and competitive approach to outlier rejection. AdaLAM is designed to effectively exploit modern parallel hardware, resulting in a very fast, yet very accurate, outlier filter. We validate AdaLAM on multiple large and diverse datasets, and we submit to the Image Matching Challenge (CVPR2020), obtaining competitive results with simple baseline descriptors. We show that AdaLAM is more than competitive to current state of the art, both in terms of efficiency and effectiveness.

