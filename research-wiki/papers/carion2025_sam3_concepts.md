---
type: paper
node_id: paper:carion2025_sam3_concepts
title: "SAM 3: Segment Anything with Concepts"
authors: Nicolas Carion et al.
year: 2025
venue: "arXiv 2025"
external_ids:
  arxiv: "2511.16719"
  doi: null
  s2: null
tags: ['SAM3', 'promptable concept segmentation', 'instance field']
added: 2026-12-20T00:00:00Z
evidence_level: abstract+metadata (arXiv API, 2026-12-20)
---

# SAM 3: Segment Anything with Concepts

## One-line thesis
统一 promptable concept segmentation（短名词短语/图像 exemplar），输出匹配概念的所有实例 mask 和唯一身份；由图像级检测器 + 记忆视频跟踪器共享 backbone，并用 presence head 解耦识别与定位。

## Problem / Gap
已有 SAM 类模型需要逐点/框 prompt，不能给定概念一次返回所有同类实例；视频/图像实例分割缺少统一概念提示与身份。

## Method
Scalable data engine 构建 4M 概念标签（含 hard negatives）；图像检测器 + 视频 tracker + presence head；概念提示返回 masks + unique identities；SA-Co benchmark。

## Modules / Interface
| 模块 | 输入 | 输出 | 解决的问题 |
|---|---|---|---|
| 概念提示 PCS | 短名词短语/exemplar + 图像/视频 | 所有匹配实例 mask + identity | 把实例发现从封闭类别扩展到开放概念 |
| 图像检测器 + 视频跟踪器 | 概念提示 | 检测/跟踪实例 | 共享 backbone 统一图像与视频 |
| presence head | 图像与概念 | 概念是否存在/定位 | 解耦识别与定位 |
| 数据引擎 | 图像/视频与概念标注 | 4M 概念标签含 hard negatives | 提供大规模概念监督 |

## Key Results
论文声称图像与视频 PCS 准确率翻倍，并提升既有 SAM 分割能力；开放 SAM 3 与 SA-Co benchmark（未逐表抄数字）。

## Assumptions
需要预训练模型与概念提示；概念名词或 exemplar 能覆盖目标对象；图像/视频中有颜色外观。

## Limitations / Failure Modes (未解决/回避/失效条件)
- 论文未解决无色 3D 点云的实例发现（仅图像/视频）。
- 概念提示依赖开放词表质量，细粒度/同义/遮挡可能漏检或重复。
- 未给出与几何结构场互补的连续场表示或跨模态匹配机制。
- presence head 可能用低图像级存在分数阻断实例路径（见 wu2026_sam3_concept_maps）。

## Reusable Ingredients
本地 research/sam3 已提供 SAM3 图像/文本推理接口，可作 source 侧实例提示/掩码来源；只作已训练模型推理，不训练。

## Open Questions
- 如何将该论文的实例/对象级机制与当前 training-free 2D-3D 单帧粗配准及无色 target 约束结合？需用最小可证伪实验验证。

## Relevance to This Project
可直接作为“实例场”源侧实例来源；但必须解决 target 无色点云没有同模态实例身份的问题，不能把源 SAM3 mask 直接当跨模态对应。
