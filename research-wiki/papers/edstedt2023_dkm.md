---
type: paper
node_id: paper:edstedt2023_dkm
title: "DKM: Dense Kernelized Feature Matching for Geometry Estimation"
authors: ["Johan Edstedt", "Ioannis Athanasiadis", "Mårten Wadenbäck", "Michael Felsberg"]
year: 2023
venue: "CVPR 2023"
external_ids:
  arxiv: "2302.12095"
  doi: null
  s2: null
tags: ["matching", "dense", "frozen-matcher"]
added: 2026-11-30T13:25:00Z
---

# DKM: Dense Kernelized Feature Matching for Geometry Estimation

## One-line thesis
用核化稠密匹配与变形卷积在粗到细特征上做几何估计，可冻结推理。

## Relevance to This Project
- 与 RoMa 同属“冻结稠密匹配器”候选，可提供第二匹配源或稠密置信度。
- 训练式权重、RGB-RGB 预训练；跨模态与延迟需验证。

## Limitations
- 不是免训练；显存/时延可能不满足三倍约束。

## Source
- https://arxiv.org/abs/2302.12095
