---
type: paper
node_id: paper:rafiaei2026_b2tfpose
title: "Back to the Feature: Zero-Shot 6DoF Pose Estimation via Dense Local Features (B2TFPose)"
authors: ["Ali Rafiaei", "Michael Greenspan"]
year: 2026
venue: "arXiv 2609.06726"
external_ids:
  arxiv: "2609.06726"
tags: ["training-free", "zero-shot", "6DoF pose", "DINOv3", "template matching"]
added: 2026-12-18T00:00:00Z
---

# B2TFPose: Zero-Shot 6DoF Pose Estimation via Dense Local Features

## 解决的问题与创新点
- 任务：未知物体的 RGB 2D 图像 6DoF 位姿估计（BOP benchmark），不是 image-to-point-cloud；但完全 training-free、只用一个冻结 DINOv3。
- 模块：(1) 冻结 DINOv3 dense patch features 做跨域特征；(2) geodesic NMS 选视角多样模板集，粗到细对应；(3) Render-guided Re-Correspondence（RRC）：在估计位姿处合成物体视角并重建 dense 2D-3D 对应，无需新参数； (4) multi-mask hypothesis selection 联合评分竞争分割候选以消歧。
- 关键点：训练无关方法靠冻结 self-supervised foundation features + 渲染模板检索/重对应，接近传统特征匹配但用强 foundation 特征；对未知物体/合成到真实 gap 有泛化。

## 失效与未解决
- 只处理单独物体的已分割 RGB 图像，需要物体模板/多视角渲染；不适用于无物体 CAD 的室内场景点云配准，也不能处理无 RGB 的目标点云。
- 依赖 DINOv3 特征与渲染模板的 domain gap；难物体/遮挡/纹理弱时统计下降；速度/显存与无模板扩展未解决。

## 对本项目
- 启示：training-free 的 dense local features + render-guided re-correspondence 可以借鉴，但目标无 RGB/无物体模板，必须解决“target 几何→可匹配视觉特征”的桥；也说明冻结 foundation features 的模板/渲染思路在某些设定可行，但漂移到开放场景点云仍未知。
