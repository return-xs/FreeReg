# GLASS: Geometry-aware Local Alignment and Structure Synchronization Network for 2D-3D Registration

- arXiv: 2603.26262 (arXiv 2603.26262)
- 摘要: Image-to-point cloud registration methods typically follow a coarse-to-fine pipeline, extracting patch-level correspondences and refining them into dense pixel-to-point matches. However, in scenes with repetitive patterns, images often lack sufficient 3D structural cues and alignment with point clouds, leading to incorrect matches. Moreover, prior methods usually overlook structural consistency, limiting the full exploitation of correspondences. To address these issues, we propose two novel modules: the Local Geometry Enhancement (LGE) module and the Graph Distribution Consistency (GDC) module. LGE enhances both image and point cloud features with normal vectors, injecting geometric structure into image features to reduce mismatches. GDC constructs a graph from matched points to update features and explicitly constrain similarity distributions. Extensive experiments and ablations on two benchmarks, RGB-D Scenes v2 and 7-Scenes, demonstrate that our approach achieves state-of-the-art performance in image-to-point cloud registration.

## 创新点
面向 image-to-point-cloud 的几何一致性配准：把法向注入两侧特征（LGE），并用匹配图上的分布一致性（GDC）显式约束相似度分布，针对重复纹理与图像缺少 3D 结构线索的场景。

## 模块拆解
LGE：图像/点云特征各加 normal 分支，提升跨模态结构对齐；GDC：由匹配点构图，更新特征并约束相似度分布；整体 coarse-to-fine（patch 对应→稠密像素-点匹配）。

## 解决了什么
7Scenes/RGB-D Scenes v2 上 SOTA；重复纹理下减少错误匹配。

## 未解决/回避的问题
训练式融合，需要任务数据；法向来自网络预测，误差异质；仍以稠密对应为前提，没有处理"目标锚点极稀疏"时的退化。

## 失效场景
重复结构/大平面、法向噪声大、跨帧外观变化；对目标点云很稀疏（我们 p5 的 378 个可见边点）不保证。

## 对本项目的可迁移点
支持"法向是跨模态结构线索"这一判断；但我们的设定不能训练，应把法向做成冻结/几何模块，并把它用于验证而非仅特征增强。
