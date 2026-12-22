---
type: paper
node_id: paper:spectral_gw_memoli
title: "Spectral Gromov-Wasserstein distances / GW spectral clustering"
authors: Mémoli / Chowdhury-Needham et al.
year: 2016-2021
venue: "Foundations / AISTATS 2021 (secondary citations)"
evidence_level: secondary citation from novelty reviewer
added: 2026-12-20T00:00:00Z
---

# Spectral Gromov-Wasserstein distances / GW spectral clustering

## One-line thesis
Gromov-Wasserstein / spectral GW 比较图/关系核（包括热核关系）；GW 与聚类/分区联系；关系匹配/functional maps 谱方法族。

## Problem / Gap
无对应节点的关系结构匹配/图对齐。

## Method / Modules
关系核/热核比较 + 谱GW/图匹配/最优输运。

## Key Results
本笔记为 novelty-check 对标记录；具体数字未在本轮独立核对（证据级别见 frontmatter）。

## Limitations / Failure Modes / 与本任务区别
①源共归属核 `K_s=MM^T` 与目标几何扩散核比较属于关系匹配/谱GW谱系；必须解释同实例与几何扩散可达的物理对应（接触/遮挡断裂），否则只是换核。

## Reusable Ingredients / 强制区分
- 本任务为 training-free、单帧 RGB+DA3 预测深度 → 无色 target 点云的全局 SE(3) 粗配准；不训练、无 GT/标签/ROI、无硬阈值分类、无 RoMa/FreeReg 分支。
- 不能仅凭“使用了 instance mask/投影几何/有向深度”主张首创；必须用同支持/同预算对照（无方向、方向打乱、单侧符号翻转、DA3-only、伪分组、现有结构通道）证明新增信息。
