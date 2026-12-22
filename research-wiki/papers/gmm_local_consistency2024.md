---
type: paper
node_id: paper:gmm_local_consistency2024
title: "Robust Point Cloud Registration in Robotic Inspection with Locally Consistent Gaussian Mixture Model"
authors: []
year: 2024
venue: "arXiv 2407.17183"
external_ids:
  arxiv: "2407.17183"
  doi: null
  s2: null
tags: ["point-cloud-registration", "robust-estimation", "paper-review"]
added: 2026-12-18T00:00:00Z
---

# Robust Point Cloud Registration in Robotic Inspection with Locally Consistent Gaussian Mixture Model

> 仅摘要级笔记（2026-12-18 arXiv 检索，未读全文）；数值/方法细节以原文为准。

## 解决的问题与核心思路

将配准转为 Gaussian Mixture Model 模型拟合，增加相邻点后验分布局部一致性约束，EM 迭代闭式求 R,t 与 GMM 参数；噪声/外点下降低 RMSE。核心：GMM 的混合权重/后验约束而非单峰最近邻；局部一致性抑制孤立伪匹配。
- 对本项目：与 TF_MIX 的固定模板 GMM 直接相关，但 TF_MIX 首版失败说明“全局稠密 GMM 对数似然”容易被大面积稠密表面覆盖主导；GMM local consistency 提示应加入邻域后验一致性/局部结构支持，而不是只对每个查询点做独立 log-mixture；仍依赖同模态点云与 EM 初值，跨模态/彩色分割结构无覆盖。

## 对本项目 D1–D5 改动的启示

- 总结见正文；不把单篇论文的阈值/训练式模块直接搬入 training-free 流程，需做无阈值、无 GT、跨数据集验证。
