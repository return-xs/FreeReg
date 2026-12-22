---
type: paper
node_id: paper:wang2024_zeroreg
title: "ZeroReg: Zero-Shot Point Cloud Registration with Foundation Models"
authors: Weijie Wang et al.
year: 2024
venue: "arXiv 2024"
external_ids:
  arxiv: "2312.03032"
  doi: null
  s2: null
tags: ['training-free', 'foundation models', 'object-to-point matching', 'scene graph']
added: 2026-12-20T00:00:00Z
evidence_level: abstract+metadata (arXiv API, 2026-12-20)
---

# ZeroReg: Zero-Shot Point Cloud Registration with Foundation Models

## One-line thesis
零样本点云配准：多视图图像基础模型定位对象并提语义特征，用对象语义匹配；为消解同类多实例歧义构建对象 scene graph 做图匹配，再在匹配对象区域用 SuperGlue/LoFTR 细点对应求位姿。

## Problem / Gap
3D 配准依赖标注训练数据、泛化差；仅语义特征在同类多实例场景有歧义。

## Method
多视图图像 foundation models 定位/提对象语义；对象匹配 + scene graph 关系图匹配；匹配对象内点级对应求解位姿。

## Modules / Interface
| 模块 | 输入 | 输出 | 解决的问题 |
|---|---|---|---|
| object localization + semantic feature | 多视图图像 | 对象框/语义嵌入 | 以 2D 基础模型为 3D 点云提供零样本对象线索 |
| object scene graph + graph matching | 对象及空间关系 | 对象对应 | 消解同类实例歧义 |
| matched-region fine matching | 对象对应区域 | 细点对应/PnP | 将对象匹配转成位姿 |

## Key Results
论文声称在 3DMatch/3DLoMatch/ScanNet 有竞争力（摘要级，未抄数字）。

## Assumptions
同一物理点云可从多视图渲染/彩色图像获得；对象检测/语义可靠；物体有可辨语义且场景图相对布局可匹配。

## Limitations / Failure Modes (未解决/回避/失效条件)
- 依赖多视图彩色图像和对象语义；无色单帧点云/跨模态图像-点云设定不同。
- 同类重复实例、对象检测漏检/粒度不一致可能使对象图错误；仍有经典 LoFTR 对应与 PnP 环节。
- 未解决目标点云无 RGB 时实例场如何构造。

## Reusable Ingredients
scene graph spatial consistency 对重复实例消歧有用；可作“实例对象+关系”验证的参照，但不可作为 training-free 无色 target 的直接解法。

## Open Questions
- 如何将该论文的实例/对象级机制与当前 training-free 2D-3D 单帧粗配准及无色 target 约束结合？需用最小可证伪实验验证。

## Relevance to This Project
IVR 背景：对象级+scene graph 已有先例；新意必须放在连续实例场/跨模态几何验证，而不是再做一个检测+图匹配。
