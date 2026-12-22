---
type: paper
node_id: paper:edstedt2025_roma_v2
title: "RoMa v2: Harder Better Faster Denser Feature Matching"
authors: ["Johan Edstedt", "David Nordström", "Yushan Zhang", "Georg Bökman"]
year: 2025
venue: "arXiv 2511.15706"
external_ids:
  arxiv: "2511.15706"
tags: ["dense matching", "feature matching", "probability"]
added: 2026-12-18T00:00:00Z
---

# RoMa v2: Harder Better Faster Denser Feature Matching

## 核心贡献
- 改进 dense feature matching 架构/损失/训练分布、匹配-精修两阶段和速度；强调 hard real-world、方向性预测协方差/概率输出，提升密集匹配精度与鲁棒性。
- 与本项目关系：与 RoMa/MatchAnything 同族；不能把“换成 RoMa v2”当新算法；本项目旧 MatchAnything-RoMa 代码内部含 gm_cls 多峰分布与主峰压缩，值得做保留分布的机制检验；若 RoMa v2 权重可得可作更强前端对照，但需另作兼容性验证。
## 局限
- 训练式基础匹配模型，跨模态/污染/计算需审计；概率协方差不等于多峰空间关联的显式全局位姿推理。
