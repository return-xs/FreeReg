---
type: paper
node_id: paper:parte2026_plane_assisted
title: "PARTE: Plane-Assisted Robust Transformation Estimation for Point Cloud Registration"
authors: []
year: 2026
venue: "arXiv 2609.25375"
external_ids:
  arxiv: "2609.25375"
  doi: null
  s2: null
tags: ["point-cloud-registration", "robust-estimation", "paper-review"]
added: 2026-12-18T00:00:00Z
---

# PARTE: Plane-Assisted Robust Transformation Estimation for Point Cloud Registration

> 仅摘要级笔记（2026-12-18 arXiv 检索，未读全文）；数值/方法细节以原文为准。

## 解决的问题与核心思路

全局配准在低重叠、重复几何、噪声下困难；平面区域常被描述子方法抑制，PARTE 把平面作为补充证据：提取 planar patches + Plane Context Histogram (PCH) 描述周围几何，两阶段匹配找可靠平面对应；将点对/平面对应放入 confidence-weighted compatibility graph 联合剔除离群，全局变换估计；无可用平面时退化为点注册。跨 8097 对六基准。
- 对本项目：重复平面不能被简单当作干扰，应显式把平面上下文/平面一致性作为补充证据；但 PARTE 是学习式/描述子 + 兼容图，仍依赖可靠平面对应和平面提取阈值；跨模态训练无关场景中可用连续平面混合/上下文权重，而不是硬平面分类；提示 D1-D3 的平面混合证据可在 D4/D5 以“平面上下文一致性”形式参与，而非只做点边缘权重。

## 对本项目 D1–D5 改动的启示

- 总结见正文；不把单篇论文的阈值/训练式模块直接搬入 training-free 流程，需做无阈值、无 GT、跨数据集验证。
