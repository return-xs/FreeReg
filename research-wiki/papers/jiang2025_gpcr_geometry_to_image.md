---
type: paper
node_id: paper:jiang2025_gpcr_geometry_to_image
title: "Geometry-to-Image Synthesis-Driven Generative Point Cloud Registration (GPCR)"
authors: ["Haobo Jiang", "Jin Xie", "Jian Yang", "Liang Yu", "Jianmin Zheng"]
year: 2025
venue: "arXiv 2512.09407v2 (2026-02)"
external_ids:
  arxiv: "2512.09407"
tags: ["点云配准", "生成式", "几何到图像", "ControlNet"]
added: 2026-12-18T00:00:00Z
---

# GPCR: Geometry-to-Image Synthesis-Driven Generative Point Cloud Registration

## 解决的问题与创新点
- 任务：3D 点云配准（3DMatch/ScanNet 的 depth-camera 点云与 Dur360BEV 的 LiDAR 点云），不是 image-to-point-cloud。
- 核心思路：把源/目标深度图分别条件化生成跨视角一致、且与各自几何像素对齐的 RGB 图像，再用几何-颜色特征融合做匹配/位姿。
- 两个匹配专用生成模型：DepthMatch-ControlNet（深度相机）与 LiDARMatch-ControlNet（2D 全景 range map）；用耦合条件去噪 + 耦合 prompt guidance 促进跨视角纹理一致；生成 RGB 与输入深度结构对齐。
- 模块职责：深度/range 渲染提供几何条件；匹配专用 ControlNet 合成对齐 RGB；耦合去噪/prompt 保证跨视角 Object 纹理一致；几何+颜色融合增强现有配准器。**需要训练（微调）ControlNet，不是 training-free。**

## 失效与未解决
- 依赖任务/数据分布上的生成模型微调；跨传感器/跨数据集迁移与训练成本未解决。
- 生成伪影会直接污染匹配；低重叠/视角变化大时跨视角一致性条件失效；未解决源/目标只给单帧点云（无原始时序 RGB-D）时的条件构造。
- 对无纹理/光照/材质差异大的场景，生成颜色可能不可信；训练需要配对数据或强几何渲染。

## 对本项目
- 证据：几何→图像生成 + 对齐 RGB 匹配是 2025-2026 持续升温的路线；但已有工作依赖任务专用训练（GPCR）或重视频生成（C-GenReg）。
- 本项目必须 training-free 且不用 FreeReg 分支；可借鉴“几何条件生成必须与 target 深度像素对齐 + 跨视角外观一致”的诊断；不能把 GPCR 已训练模块当零样本。
