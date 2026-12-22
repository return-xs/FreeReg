---
type: paper
node_id: paper:tarimofu2026_drs_vpt
title: "DRS-VPT: Directly Relocalizing in a Scan with Vision Point Transformers"
authors: ["Lanke Frank Tarimo Fu", "Maurice Fallon"]
year: 2026
venue: "arXiv 2609.12557v2"
external_ids:
  arxiv: "2609.12557"
tags: ["image-to-scan", "前馈配准", "vision point transformer", "foundation"]
added: 2026-12-18T00:00:00Z
---

# DRS-VPT: Directly Relocalizing in a Scan with Vision Point Transformers

## 解决的问题与创新点
- 统一 image-to-scan / camera-LiDAR calibration：输入 query RGB 图像与参考 3D 点云，模型前馈直接输出 scan pose、点图、各相机位姿与点图（均在首相机系），并预测 coarse-to-fine 的 per-point/per-pixel 特征用于直接 reprojective alignment。
- 模块：vision point transformer 端到端融合图像/点云 token；pose/point-map/dense feature 多头；粗到细投影对齐头；单模型兼任自动驾驶 camera-LiDAR 与室内 camera-to-map relocalization；声称零样本迁移未见环境。
- **是训练式模型**（不是 training-free），需要训练数据与权重；代码与模型据称公开（github ori-drs/drs-vpt）。

## 失效与未解决
- 训练数据覆盖的传感器/相机内参/场景类型决定零样本上限；室内泛化只是“competitive”，没有完全跨传感器保证。
- 需训练与巨大 backbone；推理成本/显存未详；对无 RGB 目标点云仍以 RGB 图像和点云双侧特征对齐为主，硬遮挡/背面点只做定性分析。
- 不提供“无训练方法”的机制；发布权重和训练数据与 7Scenes/ScanNet 的重叠需污染审计。

## 对本项目
- 作为 strong external baseline / 可拆用的 pretrained geometry prior 值得关注，但直接用已训练任务模型不等于本项目要求的 training-free 机制创新；也不能用它在目标数据集上的训练污染背书。
- 可借鉴其“pose + point map + reprojective alignment”多头思想与 occlusion/背面点测试，但不能训练。
