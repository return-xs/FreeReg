---
type: paper
node_id: paper:shi2020_robin_graphtheoretic_approach
title: "ROBIN: a Graph-Theoretic Approach to Reject Outliers in Robust Estimation using Invariants"
authors: ["Jingnan Shi", "Heng Yang", "Luca Carlone"]
year: 2020
venue: "arXiv"
external_ids:
  arxiv: "2011.03659"
  doi: null
  s2: null
tags: ["freereg", "training-free", "geometry"]
added: 2026-11-30T03:24:43Z
---

# ROBIN: a Graph-Theoretic Approach to Reject Outliers in Robust Estimation using Invariants

## One-line thesis
用问题特定几何不变量建兼容图，最大团或 k-core 筛错配；不额外训练。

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

> Many estimation problems in robotics, computer vision, and learning require estimating unknown quantities in the face of outliers. Outliers are typically the result of incorrect data association or feature matching, and it is common to have problems where more than 90% of the measurements used for estimation are outliers. While current approaches for robust estimation are able to deal with moderate amounts of outliers, they fail to produce accurate estimates in the presence of many outliers. This paper develops an approach to prune outliers. First, we develop a theory of invariance that allows us to quickly check if a subset of measurements are mutually compatible without explicitly solving the estimation problem. Second, we develop a graph-theoretic framework, where measurements are modeled as vertices and mutual compatibility is captured by edges. We generalize existing results showing that the inliers form a clique in this graph and typically belong to the maximum clique. We also show that in practice the maximum k-core of the compatibility graph provides an approximation of the maximum clique, while being faster to compute in large problems. These two contributions leads to ROBIN, our approach to Reject Outliers Based on INvariants, which allows us to quickly prune outliers in generic estimation problems. We demonstrate ROBIN in four geometric perception problems and show it boosts robustness of existing solvers while running in milliseconds in large problems.

