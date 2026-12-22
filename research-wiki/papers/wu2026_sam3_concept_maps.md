---
type: paper
node_id: paper:wu2026_sam3_concept_maps
title: "SAM 3 Sees More Than It Detects: Promptable Concept Maps Beyond Categories"
authors: Yu-Huan Wu et al.
year: 2026
venue: "arXiv 2026"
external_ids:
  arxiv: "2611.25747"
  doi: null
  s2: null
tags: ['SAM3', 'promptable concept maps', 'dense prediction']
added: 2026-12-20T00:00:00Z
evidence_level: abstract+metadata (arXiv API, 2026-12-20)
---

# SAM 3 Sees More Than It Detects: Promptable Concept Maps Beyond Categories

## One-line thesis
研究 promptable concept maps（PCM）：用短名词短语问 SAM3 连续概念图（如“transparent object”可为 none）；发现 SAM3 semantic path 响应多概念但低 image-level presence score 会阻断 instance path；提出 UNVEIL 对 SAM3 semantic path 做 LoRA 训练 + presence decoder。

## Problem / Gap
SAM3 面向实例检测，不擅长输出连续概念图；presence 分数低时实例路径全被阻断。

## Method
PCM-Bench（7 任务）；分析 SAM3 semantic path；UNVEIL 训练 copy 的 semantic path 与 presence decoder。

## Modules / Interface
| 模块 | 输入 | 输出 | 解决的问题 |
|---|---|---|---|
| promptable concept map 评测 | 短名词短语+图像 | 连续 concept map | 把实例分割拓展到 dense concept 预测 |
| UNVEIL semantic path LoRA + presence decoder | SAM3 semantic path | 概念图 | 补足连续地图输出 |

## Key Results
论文报告在 7 个任务上超过对比 promptable 模型（摘要级）；UNVEIL 需要训练。

## Assumptions
使用 SAM3 内部 semantic path；UNVEIL 训练权重与概念词表；任务为图像 dense prediction，不是跨模态配准。

## Limitations / Failure Modes (未解决/回避/失效条件)
- UNVEIL 是训练式适配，非 training-free；在图像内，不涉及点云/几何场/姿态。
- 但论文揭示 SAM3 有 dense semantic path 可被提示出连续图——与“实例场连续化”思想相关但需要独立验证可否零样本使用。

## Reusable Ingredients
提示 SAM3 不只有 binary instance masks，还可返回 continuous concept map（需核验本地 SAM3 接口是否暴露 semantic path）；可作为实例场连续权重的候选来源，但需避免把训练式 UNVEIL 当零样本。

## Open Questions
- 如何将该论文的实例/对象级机制与当前 training-free 2D-3D 单帧粗配准及无色 target 约束结合？需用最小可证伪实验验证。

## Relevance to This Project
为“instance field = 连续场而非离散 mask”提供最近邻概念/技术线索，同时明确本地 SAM3 当前输出仅 mask/box/score，若要 PCM 需额外适配或核验未训练 semantic path。


## Update 2026-12-20 (local SAM3 interface check)
- Local `research/sam3/sam3-main/sam3/model/maskformer_segmentation.py` segmentation head returns `{"pred_masks", "semantic_seg", "presence_logit"}` (semantic_seg_head output exists). Thus a native frozen semantic/concept-map path may be verifiable without UNVEIL training; distinguish "native semantic_seg interface can be tested" from "UNVEIL requires LoRA training". Do not exclude PCM on the sole ground that UNVEIL is trained; first verify what `semantic_seg` provides and its resolution/semantics in a future interface probe.
