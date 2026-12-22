---
type: paper
node_id: paper:ke2023_marigold
title: "Repurposing Diffusion-Based Image Generators for Monocular Depth Estimation (Marigold)"
authors: ["Bingxin Ke", "Anton Obukhov", "Shengyu Huang", "Nando Metzger"]
year: 2023
venue: "CVPR 2024; arXiv 2312.02145"
external_ids:
  arxiv: "2312.02145"
tags: ["monocular depth", "diffusion prior"]
added: 2026-12-18T00:00:00Z
---

# Marigold: Repurposing Diffusion-Based Image Generators for Monocular Depth Estimation

## 核心贡献
- 冻结/利用生成式扩散模型的视觉先验做单目深度估计；通过合成数据与微调/适配获得强零样本几何泛化；后续有多个变体。
- 与本项目关系：可作为源深度生成式先验，但 Diff^2I2P 已研究扩散先验直接优化位姿；本机无权重，且高计算量。
## 局限
- 生成式深度/去噪多步很慢；仍可能产生与真实目标不一致的几何解释；不解决无目标 RGB 的语义身份；训练来源污染需审计。
