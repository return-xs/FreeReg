# FocalPose++: Focal Length and Object Pose Estimation via Render and Compare

- arXiv: 2312.02985v2（2026-12-23 检索；仅摘要/元数据级）
- 类型：神经 render-and-compare；联合相机-物体 6D pose 与焦距估计（单 RGB、已知物体模型）
- 与本项目关系：该文采用“把物体模型按候选位姿渲染到观测相机，与观测图像比较”的观测方向目标；这是该方法自身实现事实，不能外推为本设定只能单向或称双向一定重复计数。
- 启发：仅说明单向 render-and-compare 是成熟先例；不能据此证明本设定应单向，也不能否定双向/交换场互一致；具体 2L 定义需由本任务实验决定。
- 局限：有训练、需物体模型和已知物体类别，不能直接搬入 training-free 场景级 image-to-point-cloud；但其损失方向和单观测参考原则可参考。
