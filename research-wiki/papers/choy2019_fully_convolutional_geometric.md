---
type: paper
node_id: paper:choy2019_fully_convolutional_geometric
title: "Fully Convolutional Geometric Features"
authors: ["Christopher Choy", "Jaesik Park", "Vladlen Koltun"]
year: 2019
venue: "ICCV 2019"
external_ids:
  arxiv: null
  doi: "10.1109/ICCV.2019.00905"
  s2: null
tags: ["点云配准", "几何描述子", "稀疏卷积"]
added: 2026-12-06T13:30:00Z
---

# Fully Convolutional Geometric Features

> 证据级别：已读全文（9 页，PDF `research-wiki/pdf-library/new-20261206/fcgf.pdf`）。数字来自 Table 1/2/6；“推断”是本文分析。

## One-line thesis

用稀疏卷积的全卷积 U 形网络对整片点云一次前向输出 32 维几何描述子，靠「hardest-contrastive」度量学习把精度和速度同时拉起来：不需要 patch 预处理，感受野覆盖整片场景。

## Problem / Gap

- 任务：从 3D 扫描/点云提取几何特征，用于配准、重建、跟踪。
- 已有做法的问题：当时方法要么需要低层特征输入，要么用 patch 提特征、感受野受限；patch 裁剪还带来预处理开销，且相邻 patch 的特征不连续。
- 为什么难：点云稀疏无序，要在稀疏结构上高效实现全卷积；度量学习的难负样本在全卷积下会采到空间相邻的“假负样本”。

## Method

输入整片点云。先体素下采样（默认 5 cm，KITTI 可到 20–40 cm），用 MinkowskiEngine 的广义稀疏卷积搭一个 U 形编码—解码网络；输出逐点 32 维描述子。训练用 hardest-contrastive 损失（论文也试了 hardest-triplet）：在每个 batch 内为每个 anchor 找最难正/负样本，正/负 margin 默认 0.1；L2 归一化把特征投到超球面。推理时描述子最近邻 + RANSAC 估变换。

### 架构总览（模块清单）

| 模块 | 输入 | 输出 | 一句话作用 |
|---|---|---|---|
| 稀疏体素化 | 点云 `N×3` | 稀疏张量 | 高效表示，跳过空体素 |
| 稀疏卷积 U-Net | 稀疏张量 | 逐点特征 | 一次前向提大范围上下文 |
| 32 维描述子头 | 逐点特征 | `N×32` | 紧凑描述 |
| hardest-contrastive 损失 | 正/负对 | 标量损失 | 提升判别力 |
| RANSAC | 对应、坐标 | `(R,t)` | 稳健求解 |

### 模块 1：稀疏全卷积

- **解决什么问题**：patch 方法感受野小、预处理贵；稠密体素在室外大场景内存爆炸。
- **输入 / 输出**：点云坐标 → 稀疏体素张量 → 逐点 32 维特征。
- **关键运算**：广义稀疏卷积（只在非空体素上算），编码器逐级下采样扩大感受野，解码器上采样并与 skip 特征拼接；残差块（ResBlock）做基本单元。
- **设计动机**：一次前向覆盖整片场景，特征在空间上连续；稀疏表示让大场景可行。

### 模块 2：度量学习（hardest-contrastive / hardest-triplet）

- **解决什么问题**：随机采负样本太简单，学不到判别边界；全卷积下相邻点的特征相关，随机负样本可能是“假负”。
- **关键运算**：对每个 anchor 在 batch 内选最难正样本与最难负样本；对比损失用正/负 margin（默认 `m_p=m_n=0.1`）；特征 L2 归一化。论文比较了 contrastive、triplet、hardest-triplet、hardest-contrastive，结论是 hardest-contrastive 最好。
- **设计动机**：难负样本提供更大梯度；L2 归一化让距离有界，便于设 margin。
- **消融证据**：Table 2 中 32 维、5 cm 体素的 FMR 0.9242，64 维 0.9343；2.5 cm 体素 32 维 0.9535；Table 4 显示 margin 组合对 FMR 有影响（如 1.4/0.1 为 0.9242，2/0.1 为 0.9344）。

### 模块 3：描述子维度与体素尺度

- **解决什么问题**：存储/速度与精度的权衡。
- **关键运算**：32 维是默认；体素下采样 5 cm（3DMatch）、20–40 cm（KITTI）。
- **消融证据**：Table 2 的维度消融（16/32/48/64 维，5 cm 与 2.5 cm）；Table 6 的 KITTI 体素消融：
  - 20 cm：RTE 4.881 cm、RRE 0.170°、成功率 97.83%
  - 25 cm：6.066 cm、0.213°、98.56%
  - 30 cm：6.466 cm、0.228°、98.92%
  - 40 cm：8.025 cm、0.273°、98.92%
  - 对照 3DFeat：25.9 cm、0.57°、95.97%
  体素越大，RTE/RRE 变差，但成功率略升——作者解释为高分辨率提高特异性、低分辨率提高召回。

## Key Results

- 3DMatch（Table 1，`τ1=0.1, τ2=0.05`）：32 维、5 cm 体素 FMR **0.9242**（STD 0.0439）；2.5 cm 体素 **0.9535**（STD 0.0334）；16/48/64 维分别为 0.9011/0.9235/0.9343（5 cm）。
- 速度：论文称比最准的先前方法快 **290 倍**，比最快的学习型方法快 **9 倍**（Fig. 1）；32 维、无需预处理。
- KITTI（Table 6）：默认 25 cm 体素 RTE 6.066 cm、RRE 0.213°、成功率 98.56%；成功判定 RTE < 2 m、RRE < 5°。
- 3DMatch 配准召回（registration recall）：论文报告在 fragment 匹配上优于对比方法（具体表见原文）。
- 代码/模型公开（MinkowskiEngine）。

## Assumptions

- 需要训练；室内（3DMatch）与室外（KITTI）**分别训练**，没有跨域模型。
- 体素尺寸与点密度匹配；场景静态；点云有几何结构。
- 描述子最近邻 + RANSAC 足以处理外点；没有学习型 outlier filter。

## Limitations / Failure Modes

1. **论文没解决**：跨传感器/跨尺度泛化（后续 Buffer-X 专门处理）；旋转不变性没有作为训练目标；没有开放域实验。
2. **论文回避**：体素尺寸是手工选的，Table 6 显示它对 RTE 影响明显（20→40 cm，RTE 4.881→8.025 cm），但论文没有给自适应方案；难负样本在全卷积下可能采到空间相邻点（论文讨论了这一点，但没有量化影响）；训练域与测试域不同时的退化没有系统报告。
3. **什么场景失效**：极稀疏 LiDAR、大尺度室外、重复结构、体素与密度不匹配、跨传感器（推断）。
4. **什么条件下失败**：体素过大丢结构（RTE 上升）、过小则稀疏卷积空转；可检验条件是“固定场景，把体素从 5 cm 扫到 40 cm，看 FMR/RTE 曲线”。

## Reusable Ingredients

- **可迁移的思想**：稀疏全卷积 + 32 维描述子 + hardest-contrastive，是大场景几何特征的标准配方。
- **接口条件**：需要训练；输入点云坐标；输出逐点描述子；推理可冻结。
- **不能直接搬**：训练域限制；体素尺度需按场景调；没有跨模态对齐。
- **项目中的角色**：FreeReg 的几何分支就是冻结 FCGF；理解它的训练域（3DMatch/KITTI）对解释域内/域外差异关键。

## Open Questions

- FCGF 在 3DMatch/ScanNet 的域内优势换到 KITTI 还剩多少？
- 冻结 FCGF 的真/假边可分性（项目 AUC 0.55/0.66）是描述子本身还是匹配方式造成？
- 体素尺寸自适应能否改善跨库？
- hardest-contrastive 在跨模态（伪点云 vs 真实点云）下是否仍最优？

## Claims

- 主张 1（证据强度：强；依据：Table 1/2/6 与速度对比）：稀疏全卷积几何描述子又快又准。
- 主张 2（证据强度：中；依据：维度/体素消融）：32 维与 5 cm 是合理默认，但不是所有场景最优。
- 主张 3（证据强度：弱）：可跨域使用（论文没有跨域实验）。

## Connections

领域地图：`research-wiki/lit/feedforward-i2p/README.md`；跨文献比较：`research-wiki/lit/cross-paper-critique/README.md`。后续 BUFFER-X、ZeroReg 等零样本点云配准把它作为对照/起点。

## Relevance to This Project

- 项目 baseline 核心组件；其域局限是“候选池缺失”的上游原因之一。
- 不建议直接替换为通用 3D 编码器（项目 Utonia 替换已阴性）。
- 可借鉴：把体素尺寸、训练域、是否跨域作为显式变量记录；项目现有诊断里的 AUC 0.55/0.66 应区分“描述子问题”与“匹配/剪枝问题”。
