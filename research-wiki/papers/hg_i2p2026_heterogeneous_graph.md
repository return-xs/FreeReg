---
type: paper
node_id: paper:hg_i2p2026_heterogeneous_graph
title: "Hg-I2P: Bridging Modalities for Generalizable Image-to-Point-Cloud Registration via Heterogeneous Graphs"
authors: ["Pei An", "Junfeng Ding", "Jiaqi Yang", "Yulong Wang", "Jie Ma", "Liangliang Nan"]
year: 2026
venue: "arXiv 2026"
external_ids:
  arxiv: "2603.27969"
  doi: null
  s2: null
tags: ["image-to-point-cloud", "异构图", "对应剪枝", "学习式"]
added: 2026-12-15T00:00:00Z
---

# Hg-I2P: Bridging Modalities for Generalizable Image-to-Point-Cloud Registration via Heterogeneous Graphs

## One-line thesis

用 2D/3D 分割区域构成异构图（同模态边 + 2D-3D 投影 IoU 跨模态边），在同一架构里做跨模态特征交互与对应剪枝；是学习式 I2P，不涉及结构边交点。

## Problem / Gap

- I2P 模态鸿沟大，2D 外观特征与 3D 几何特征分布不同，正确对应也可能相似度低；现有方法要么只改特征、要么只用深度/手工启发式剪对应，泛化差。
- 学习式 I2P 在未见场景掉点严重；需要统一的 2D-3D 关系建模。

## Method

2D/3D SAM 分割得到区域节点，构建异构图 `G_H`：`E_I2I`、`E_P2P` 由特征距离，`E_I2P` 由 2D 区域与投影 3D 区域的 IoU。三个模块：MP-mining 学习多路径邻接；HG-adapting 沿异构边做粗到细消息传递细化特征；HC-pruning 用图感知投影一致性过滤错误对应。最后位姿由对应 PnP/求解，端到端训练。

### 架构总览

| 模块 | 输入 | 输出 | 作用 |
|---|---|---|---|
| 2D/3D 分割 + 异构图 | 图、点云 | 区域节点图 | 统一 2D/3D 关系 |
| MP-mining | 图结构 | 异构边权重 | 学习跨模态/同模态关联 |
| HG-adapting | 区域特征图 | 细化特征 | 跨模态消息传递 |
| HC-pruning | 对应 + 图投影一致性 | 剪枝对应 | 过滤错配 |

## Key Results

- 六个室内外 benchmark 跨域设置；论文声称显著优于现有方法。具体数字未在此笔记抄录（需读实验表；本次只作方法对照，不引用数字）。

## Assumptions

- 需要训练（SAM + 图网络）；区域分割在两侧可用；有跨域训练数据；投影关系用于构图/剪枝。

## Limitations / Failure Modes

1. **论文没解决的问题**：仍依赖学习特征与区域分割；工作时没有给出显式几何可辨识性/退化分析。
2. **论文回避/没讨论的问题**：无纹理大平面/重复结构下区域分割和特征是否仍可区分；计算量（SAM + 图网络）未作为前馈 FPS 卖点。
3. **什么场景失效**：无纹理墙、分割不稳定、遮挡/低重叠、未见传感器；区域对不齐时异构边失效。
4. **什么条件失败**：依赖训练分布与分割质量，零样本几何基元缺失时退化。

## Reusable Ingredients

- “图一致性可剪对应”的思路可借，但其图是学习区域图，不是结构边-角点图；我们只把二阶一致性作为 training-free 几何约束，不引入训练。
- 提醒：表格式“异构图里有边=创新”不够，必须证明物理交点图在部分观测/相干偏差下的具体几何作用。

## Open Questions

- Training-free 的几何结构边-交点图与学习式异构图在无纹理/重复场景的互补性如何？
- 若两侧结构基元稀缺，图匹配是否比特征匹配更稳？

## Claims

- 异构图联合特征细化与对应剪枝能提升跨域 I2P 泛化（证据强度：中；论文多 benchmark，但需独立复现，本笔记未抄数字）。

## Connections

与 `graffmatch2022_lines_planes_graph`（几何线面图匹配）、`planareloc2026_planar_relocalization`（学习式平面匹配）相关；属于学习式 I2P 路线，与本项目 training-free 约束不同。

## Relevance to This Project

- 能借鉴：对应剪枝必须有“一致性关系”，不能只靠 unary 描述子；图边可由几何不变量定义。
- 不能直接用：需要训练、SAM、分割区域；目标侧具体几何区域未必稳定。
- 最小改造：只在 training-free 结构边/交点图上用二阶兼容，不训练、不用 SAM。
