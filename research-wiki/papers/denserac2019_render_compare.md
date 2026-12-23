# DenseRaC: Joint 3D Pose and Shape Estimation by Dense Render-and-Compare

- arXiv: 1910.00116v2（2026-12-23 检索；仅摘要/元数据级）
- 类型：单 RGB 人体姿态/形状；render-and-compare 比较输入图像与按位姿渲染的稠密 body landmarks/part masks/adversarial priors。
- 与本项目关系：早期 dense render-and-compare 先例；其损失是渲染候选与输入观测比较。仅说明需明确观测参考域与证据分母，不能据此规定本设定似然数量。
- 启发：render-and-compare 需固定观测参考域并显式处理缺测/可见性；文献本身只提供学习式先例，不证明单/双向选择。
- 局限：训练式、人体参数化模型、单模态 RGB；非 training-free 场景级配准。
