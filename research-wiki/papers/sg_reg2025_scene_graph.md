---
type: paper
node_id: paper:sg_reg2025_scene_graph
title: "SG-Reg: Generalizable and Efficient Scene Graph Registration"
authors: ["待补"]
year: 2025
venue: "IEEE Transactions on Robotics (T-RO)"
external_ids:
  doi: "10.1109/TRO.2025.3577020"
tags: ["scene-graph", "registration", "learned", "semantic", "multi-agent"]
added: 2026-12-14T00:00:00Z
---

# SG-Reg

## One-line thesis
把两个刚性**语义场景图**配准：用场景图网络编码节点的开放词义特征、空间拓扑与形状特征，粗到细匹配，后端鲁棒位姿估计；面向多智能体 SLAM，减少带宽/GPU。

## Problem / Gap
- 经典语义辅助配准依赖手工描述子；学习式场景图配准依赖 GT 语义标注。
- 需要可泛化、低资源、无需 GT 标注数据生成的场景图配准。

## Method
1. 场景图节点多模态编码：open-set semantic feature、local topology (spatial-aware)、shape feature。
2. 融合成紧凑节点特征；coarse-to-fine 匹配层找对应。
3. 鲁棒位姿估计器由对应解变换。
4. 稀疏层级场景表示；用视觉基础模型 + 语义建图生成训练数据。

## Assumptions
- 节点是**语义物体/实例**，需语义特征（开放词表模型）。
- 场景图节点可由语义建图获得；训练式网络（非 training-free）。
- 两图节点集合有足够语义重叠。

## Limitations / Failure Modes
- **训练式**：需要场景图网络与数据生成；跨传感器/无语义点云退化。
- 节点是语义实例，不是纯几何结构（平面/折棱/交点）；对无色、无语义点云不适用。
- 语义错误/开放词表漂移会传播到匹配。

## Reusable Ingredients
- 图节点多模态特征 + 粗到细图匹配的架构，可作为“结构图匹配”的对照。
- 后端鲁棒位姿估计与图对应的解耦。
- 多智能体场景图数据生成思路（不用于我们，但可借鉴评测）。

## Relevance to This Project
证明“场景图配准”已有强学习式方案，但依赖语义与训练。我们的差异：**纯几何结构元素、无语义、无训练**；且我们关注可辨识性/歧义，不是语义节点匹配。论文中应把 SG-Reg 作为 learned graph matching 的上界/对照，而非近邻创新。

## Source
- DOI: 10.1109/TRO.2025.3577020
