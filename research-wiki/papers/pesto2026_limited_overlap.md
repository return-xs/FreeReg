---
type: paper
node_id: paper:pesto2026_limited_overlap
title: "PESTO: Formally Correct Registration of LiDAR Point Clouds with Limited Overlap"
authors: []
year: 2026
venue: "arXiv 2609.18082"
external_ids:
  arxiv: "2609.18082"
  doi: null
  s2: null
tags: ["point-cloud-registration", "robust-estimation", "paper-review"]
added: 2026-12-18T00:00:00Z
---

# PESTO: Formally Correct Registration of LiDAR Point Clouds with Limited Overlap

> 仅摘要级笔记（2026-12-18 arXiv 检索，未读全文）；数值/方法细节以原文为准。

## 解决的问题与核心思路

用 tetrahedra 作为环境无关“universal features”做 LiDAR 配准，在遮挡环境有竞争力，并给出 alignment error 最坏界的形式化正确性证明；强调有限重叠/遮挡下需要结构化几何基元与可证明性。
- 对本项目：支持“可辨识性/形式化条件”与结构元（几何基元）对有限重叠的重要性；但其 universal features 依赖 LiDAR 稠密几何和四面体采样，需要训练-free跨模态时需验证结构元在图像/点云两侧都稳定；最坏界对非凸联合搜索难直接套用；可作为论证结构场可辨识性与评测有限重叠的文献背景。

## 对本项目 D1–D5 改动的启示

- 总结见正文；不把单篇论文的阈值/训练式模块直接搬入 training-free 流程，需做无阈值、无 GT、跨数据集验证。
