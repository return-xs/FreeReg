# Floorplan-SLAM: A Real-Time, High-Accuracy, and Long-Term Multi-Session Point-Plane SLAM for Efficient Floorplan Reconstruction

- arXiv: 2503.00397 (arXiv 2503.00397)
- 摘要: Floorplan reconstruction provides structural priors essential for reliable indoor robot navigation and high-level scene understanding. However, existing approaches either require time-consuming offline processing with a complete map, or rely on expensive sensors and substantial computational resources. To address the problems, we propose Floorplan-SLAM, which incorporates floorplan reconstruction tightly into a multi-session SLAM system by seamlessly interacting with plane extraction, pose estimation, and back-end optimization, achieving real-time, high-accuracy, and long-term floorplan reconstruction using only a stereo camera. Specifically, we present a robust plane extraction algorithm that operates in a compact plane parameter space and leverages spatially complementary features to accurately detect planar structures, even in weakly textured scenes. Furthermore, we propose a floorplan reconstruction module tightly coupled with the SLAM system, which uses continuously optimized plane landmarks and poses to formulate and solve a novel optimization problem, thereby enabling real-time incremental floorplan reconstruction. Note that by leveraging the map merging capability of multi-session SLAM, our method supports long-term floorplan reconstruction across multiple sessions without redundant data collection. Experiments on the VECtor and the self-collected datasets indicate that Floorplan-SLAM significantly outperforms state-of-the-art methods in terms of plane extraction robustness, pose estimation accuracy, and floorplan reconstruction fidelity and speed, achieving real-time performance at 25-45 FPS without GPU acceleration, which reduces the floorplan reconstruction time for a 1000 square meters scene from over 10 hours to just 9.44 minutes.

## 创新点
把平面提取、位姿估计、后端优化与户型重建紧耦合的多会话点-面 SLAM；在紧凑平面参数空间做鲁棒平面提取，平面 landmark 参与优化。

## 模块拆解
平面参数空间提取（弱纹理可用）；平面 landmark + 位姿联合优化；多会话地图合并；户型重建。

## 解决了什么
VECtor 与自采数据上平面提取鲁棒、位姿更准；25–45 FPS 无 GPU。

## 未解决/回避的问题
双目/时序输入；依赖连续帧与平面持续观测；单帧图像+独立点云的跨模态平面关联未涉及。

## 失效场景
单帧、平面关联错误、尺度未知（双目可解，单目不可）。

## 对本项目的可迁移点
平面约束可实时且提升位姿；但"平面关联"才是难点，必须显式处理（我们的 H 秩条件与符号一致性）。
