---
type: paper
node_id: paper:matchanything2026_crossmodal
title: "MatchAnything: Universal Cross-Modal Image Matching with Pre-Trained Geometry Foundation Models"
authors: ["待补"]
year: 2026
venue: "IEEE TPAMI 2026（预印本 2025）"
external_ids:
  arxiv: null
  doi: null
  s2: null
tags: ["matching", "cross-modal", "frozen-matcher", "rgb-depth"]
added: 2026-11-30T13:40:00Z
---

# MatchAnything: Universal Cross-Modal Image Matching with Pre-Trained Geometry Foundation Models

## One-line thesis
在 EfficientLoFTR/RoMa 等架构上做跨模态预训练，训练模态包含可见光—深度；提供推理代码与权重，可冻结当第二匹配源。

## Relevance to This Project
- 与本项目“RGB 图像—深度表示”的跨模态设定最接近；比普通彩色图像匹配器更值得先试。
- 首轮只执行双图匹配，验证第二来源单独产生的正确对应，再验证与 FreeReg 融合；必须处理重复端点、深度空洞和空间覆盖。
- 成本要与 FreeReg 在同一设备/分辨率/缓存口径下比较，不能拿完整前向与缓存匹配时间比。

## Limitations
- 训练式权重；未在本项目三库验证，跨模态收益和延迟待实测。
- 权重入口在官方仓库指向的 Hugging Face 页面，需要下载。

## Source
- https://zju3dv.github.io/MatchAnything/
- https://github.com/zju3dv/MatchAnything
