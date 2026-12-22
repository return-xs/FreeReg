---
type: paper
node_id: paper:breiner2026_camtrace
title: "CamTrace: Emergent Correspondence in Image-to-3D Generators Reveals the Camera Pose"
authors: ["Oscar Breiner", "Angela Dai", "Ronald Clark"]
year: 2026
venue: "arXiv 2612.22282"
external_ids:
  arxiv: "2612.22282"
tags: ["training-free", "image-to-3D", "cross-attention", "camera pose"]
added: 2026-12-18T00:00:00Z
---

# CamTrace: Emergent Correspondence in Image-to-3D Generators Reveals the Camera Pose

## 解决的问题与创新点
- 发现 voxel-based image-to-3D 生成器（TRELLIS 等）的 cross-attention 已隐式编码生成 3D voxel 与输入图像像素的对应，可用于恢复相机位姿（物体级 3D 生成器自身坐标系到输入图的相机）。
- Training-free readout：一次性在约 20 张图上按“对应是否与单一相机投影一致”排序选择 attention heads（无 pose labels）；生成时跨 flow steps 聚合对应，PnP-RANSAC 解相机；跨五种生成器有效，CPU 0.5–0.6s/对象；胜过外部 pose estimators 和 SAM3D pose 输出。
- 模块：emergent 2D-3D correspondence readout；head ranking；跨步对应池化；PnP 求解。**无需渲染、无需训练。**

## 失效与未解决
- 只恢复“物体生成器内部系→输入图像”的相机，即给定单物体 RGB 的 canonical object pose；不解决任意场景单图↔外部点云的相对位姿，也不处理无 RGB 目标点云。
- 依赖 voxel image-to-3D generator 的对应质量；多物体/场景级生成未见验证；生成器训练数据偏差、分割/背景影响未解决；PNP 依赖 RANSAC 阈值与 attention head 选择预扫描。

## 对本项目
- 启示：训练无关的“冻结生成器内部 latent/attention 可读出跨模态对应”是 2026 新机制，值得在跨模态桥接 idea 中作为候选（用生成器/扩散模型的内部对应而非显式渲染匹配）；但场景级 image↔pointcloud 仍需重新设计，不能直接套用物体级 CamTrace。
