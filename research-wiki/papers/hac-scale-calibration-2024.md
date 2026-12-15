# Humans as Checkerboards: Calibrating Camera Motion Scale for World-Coordinate Human Mesh Recovery

- arXiv: 2407.00574 (arXiv 2407.00574)
- 摘要: Accurate camera motion estimation is essential for recovering global human motion in world coordinates from RGB video inputs. SLAM is widely used for estimating camera trajectory and point cloud, but monocular SLAM does so only up to an unknown scale factor. Previous works estimate the scale factor through optimization, but this is unreliable and time-consuming. This paper presents an optimization-free scale calibration framework, Human as Checkerboard (HAC). HAC innovatively leverages the human body predicted by human mesh recovery model as a calibration reference. Specifically, it uses the absolute depth of human-scene contact joints as references to calibrate the corresponding relative scene depth from SLAM. HAC benefits from geometric priors encoded in human mesh recovery models to estimate the SLAM scale and achieves precise global human motion estimation. Simple yet powerful, our method sets a new state-of-the-art performance for global human mesh estimation tasks, reducing motion errors by 50% over prior local-to-global methods while using 100$\times$ less inference time than optimization-based methods. Project page: this https URL.

## 创新点
无优化的单目 SLAM 尺度校准：用人体 mesh 的绝对深度（人体-场景接触关节）作为参考，标定 SLAM 的相对深度尺度。

## 模块拆解
人体 mesh 恢复提供绝对深度参考；接触关节选取；尺度标定；全局人体运动恢复。

## 解决了什么
全局人体 mesh 误差降 50%，推理快 100×（对比优化式）。

## 未解决/回避的问题
依赖人体这一特定绝对参考；通用场景没有等价参考。

## 失效场景
无人体、接触检测错误、深度参考偏差。

## 对本项目的可迁移点
"用场景里的绝对参考标定相对深度尺度"是可用的范式；对我们的启示是：点云平面间距/已知结构可作为绝对参考，但必须选可靠、可重复的参考（类似我们之前"可重复物理锚点"的结论）。
