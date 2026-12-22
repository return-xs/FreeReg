---
type: paper
node_id: paper:dillen2026_deco_depth_basis
title: "DeCo: Training-Free Basis Maps for Depth Correction"
authors: ["Ludvig Dillén", "Sebastian Cavada", "Mårten Wadenbäck", "Anders Heyden"]
year: 2026
venue: "arXiv 2612.24222"
external_ids:
  arxiv: "2612.24222"
tags: ["depth correction", "training-free", "basis maps", "multi-view consistency"]
added: 2026-12-18T00:00:00Z
---

# DeCo: Training-Free Basis Maps for Depth Correction

## 核心贡献与模块
- 指出前馈深度/重建模型的误差随深度非线性、分区域变化，单图 affine 修正不够；从冻结深度网络最后线性层特征提取低维**基图**，无需任何训练即可构造每图低维修正场。
- 应用：多视角一致性 depth correction，用少量每图系数修正特征图线性组合；不是配准任务本身。
- **潜在相关**：可作为严格非对称 I2P 中源 DA3 深度误差的低自由度建模基底；但该方法本身已公开，不能声称发明 basis maps。

## 局限与失效
- 依赖深度网络最后一层特征是 log-depth 线性组合；不同 head 需适配。
- 低维基底无法修复被错误位姿吸收的系统平移或错误关联；需保留 bearing/几何约束。
- 本机无代码/权重（需要下载/验证 DA3 接口）。

## 对本项目
- 若选“pose + source depth field 联合估计”分支，必须保留独立 RGB—目标投影 bearing 残差，并设随机平滑等维基底对照；否则深度自由度会吸收位姿误差。当前不作为首选。
