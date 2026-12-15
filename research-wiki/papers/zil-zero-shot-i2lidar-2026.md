# ZIL: Zero-shot Image-to-LiDAR Registration

- arXiv: 2609.22716 (arXiv 2609.22716)
- 摘要: Image-to-LiDAR registration estimates the camera pose of an image with respect to a LiDAR point cloud. It has diverse applications in autonomous driving, robot navigation etc. However, state-of-the-art (SOTA) methods still 1) mostly assume same-frame inputs, struggling with the image and point cloud from distant frames; 2) rely on domain-specific training, failing to generalize to unseen scenarios. We propose ZIL, the first foundation model for zero-shot non-synchronized image-to-LiDAR registration. ZIL encodes the input image and point cloud with the Vision and Point Transformers. In addition to regressing the relative pose, ZIL also learns to predict 3D coordinates, which substantially improves the pose accuracy without additional annotations. Interestingly, naive mix-data training cannot enable zero-shot generalization, which requires normalization on both camera intrinsics and the LiDAR vertical-axis origin. Trained on 7 public datasets with 1.4M LiDAR frames, ZIL consistently and significantly outperforms previous SOTA with a single model across 5 in-domain and zero-shot benchmarks, reducing the translation and rotation errors by up to 87% and 76% (shown in Fig. 1). Code and models are available at this https URL.

## 创新点
首个零样本、非同步 image-to-LiDAR 配准基础模型：ViT+Point Transformer，回归相对位姿并预测 3D 坐标；强调对相机内参与 LiDAR 垂直轴原点做归一化才能零样本泛化。

## 模块拆解
图像/点云编码器；位姿回归 + 3D 坐标预测辅助；内参与垂直轴归一化；7 数据集 1.4M 帧训练。

## 解决了什么
5 个域内与零样本基准大幅降误差（平移 87%、旋转 76%）。

## 未解决/回避的问题
仍是训练模型（非 training-free）；依赖大规模数据；室外 LiDAR 为主。

## 失效场景
室内稀疏点云、极端外观变化、无 LiDAR 垂直轴先验。

## 对本项目的可迁移点
两条可直接借用的工程约束：(1) 内参归一化；(2) 重力/垂直轴归一化。我们的平面法向方案必须先做这两步，否则"法向对齐"会被坐标系约定污染。
