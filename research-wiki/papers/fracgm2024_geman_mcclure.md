---
type: paper
node_id: paper:fracgm2024_geman_mcclure
title: "FracGM: A Fast Fractional Programming Technique for Geman-McClure Robust Estimator"
authors: []
year: 2024
venue: "arXiv 2409.13978"
external_ids:
  arxiv: "2409.13978"
  doi: null
  s2: null
tags: ["point-cloud-registration", "robust-estimation", "paper-review"]
added: 2026-12-18T00:00:00Z
---

# FracGM: A Fast Fractional Programming Technique for Geman-McClure Robust Estimator

> 仅摘要级笔记（2026-12-18 arXiv 检索，未读全文）；数值/方法细节以原文为准。

## 解决的问题与核心思路

针对 outlier 鲁棒估计，提出 fractional programming 求解 Geman-McClure 非凸鲁棒目标：交替求解凸对偶与线性系统，比 GNC 收敛更快、外点率 20%-80% 时旋转/平移误差增量更低，并给出条件保证；用于 Wahba 旋转和 3D 点云配准。
- 对本项目：D4 的 GNC/Welsch/IRLS 连续精化可借鉴其有理论保证的鲁棒核/交替优化，修掉当前启发式 Umeyama 更新非目标单调的问题；但 FracGM 针对对应集固定/已知的鲁棒估计，不解决跨模态全局多平面歧义与候选选择；需要保持无阈值连续核与尺度自适应。

## 对本项目 D1–D5 改动的启示

- 总结见正文；不把单篇论文的阈值/训练式模块直接搬入 training-free 流程，需做无阈值、无 GT、跨数据集验证。
