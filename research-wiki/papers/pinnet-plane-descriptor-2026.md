# PinNet: Keypoint-Aware Plane-Based Geometric Descriptors for Loop Closure in LiDAR SLAM

- arXiv: 2606.28637 (arXiv 2606.28637)
- 摘要: Loop closure is essential to reduce drift and build globally-consistent maps in large-scale environments. However, reliable loop closure with only geometric information from, e.g., a LiDAR sensor, remains challenging due to the difficulty of constructing discriminative geometric features. We present PinNet, a neural network that generates geometry-dependent keypoints and accurate local descriptors for loop closure, including place recognition and point-cloud registration. PinNet improves descriptor consistency through a keypoint-aware downsampling module that estimates keypoints from high-resolution dense neighborhoods, producing view-consistent local descriptors under different viewpoints. It further enhances descriptor discriminability with a plane-based geometric self-attention module that models inter-keypoint spatial relationships using local surface statistics, including Mahalanobis distances and surface-normal angles. The approach is comprehensively evaluated on multiple datasets collected with different LiDAR sensors. Experimental results demonstrate strong place-recognition performance, precise relative pose estimation, and successful single-shot localization in different environments.

## 创新点
纯几何 LiDAR 回环：keypoint-aware 下采样产生视角一致的局部描述子，并用 plane-based geometric self-attention 以 Mahalanobis 距离与法向夹角建模关键点间空间关系。

## 模块拆解
关键点感知下采样；平面几何自注意力（局部表面统计：Mahalanobis 距离、法向角）；描述子用于 place recognition + 配准。

## 解决了什么
多传感器数据集上强 place-recognition 与相对位姿；证明几何/平面统计可做判别性描述子。

## 未解决/回避的问题
需要训练；假设场景有丰富平面；对单帧稀疏观测与跨模态（RGB↔点云）未验证。

## 失效场景
平面少或单平面、动态物体、法向估计差。

## 对本项目的可迁移点
给"平面/法向描述子"提供了可行性证据；我们的方向 A 可视为其训练无关的几何版本，但必须自己解决关联歧义与尺度。
