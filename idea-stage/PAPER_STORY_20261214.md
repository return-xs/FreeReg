# 论文故事 v2.2（2026-12-14）：Training-Free Structural Image-to-Point-Cloud Registration

> v2 依据 Codex 全文评审：删除 matroid/circuit 叙事与“未知尺度”卖点；PlanaReLoc 已做单目平面+跨模态匹配+两平面对 RANSAC+联合 t,s。核心叙事改为**解集收缩**。

## Abstract (draft, EN)

We study **training-free, feed-forward image-to-point-cloud registration**: a single RGB image with metric monocular depth is registered to an uncolored point cloud, without task-specific matching training, a prebuilt map, CAD, or semantics. Existing structural pipelines either learn a cross-modal matcher (PlanaReLoc) or localize against a 2D floor plan (Z-FLoc, PadLoc). We ask whether structural elements alone can produce the correspondences and the pose. In structured indoor scenes this objective is incomplete: repeated walls and over-segmented planes can yield a confident, full-rank, but wrong unique pose, while the observations actually admit several equally valid poses. We argue that a better objective is to find structural correspondences that **maximize local pose information and preserve multiple modes when the observations do not determine a unique pose**. We formalize this as observability-conditioned structural correspondence: plane correspondences define a pose Jacobian whose rank, nullspace, and conditional information (log-determinant under a fixed correspondence and mode) diagnose how well a correspondence set constrains the pose; repeated structure creates separated modes. A training-free search alternates correspondence assignment and pose, keeps near-optimal hypotheses, ranks them by robust support and conditional information, and returns a pose together with an observability diagnostic or an ambiguity set. Holding plane extraction and matching scores fixed, we design a factorial study to isolate the backend from the association: with task-trained cross-modal scores (when public weights are available) and with multiple training-free geometric scores, we test whether the observability-conditioned backend reduces catastrophic errors at matched coverage and recalls the true pose among its top modes on repeated structures. Evaluation targets ScanNet, 3DMatch, and KITTI-DC; the method is intended to complement appearance-based registration where texture is absent.

## 1. Intro（五段式 v2）

**P1 任务与约束**
单张 RGB + DA3 米制深度 → 无色点云；无任务专用匹配训练；无 CAD/地图/语义；ScanNet/3DMatch/KITTI；要位姿、速度，还要知道是否可信。

**P2 现有范式的盲点**
特征/平面匹配问“哪些对应最相似”，然后 RANSAC 取最大一致集。重复结构/过分割下，这会给出**高置信、满秩但错误**的唯一解；而观测实际支持多个位姿。PlanaReLoc 已证明平面基元跨模态可行（单目平面恢复、两平面对最小解、联合 t,s、一对多），但它需要**学习式匹配器 + 预建平面地图**；Z-FLoc/PadLoc 是 2D 楼层平面。**training-free、前馈、单图↔点云、无地图的结构对应**仍未被覆盖（需正式查新确认）。

**P3 关键问题：不是匹配，而是解集收缩**
三个平面为什么能定刚体？两条平行墙为什么留下平移自由？重复墙为什么给出 180° 第二解？这些是约束 Jacobian 的**秩/零空间**与**多模态**，不是调参。配准的输出应是一个位姿 + **可观测性诊断**；收缩不完整时输出多解或弃配。

**P4 方法一句话**
侧内兼容图 → 两平面对只求 R（法向符号枚举）→ 法向一致性扩展 → SE(3) 等三法向张成 R³ 求 t / Sim(3) 等 `rank[M d~]=4` 求 `(t,s)` → 联合重关联/精化 → 两级评分（`L_h` 鲁棒负能量保留近最优；`U_h` 在固定对应/模态下做条件信息排序）→ 模态聚类 → 位姿/歧义集。**“我们找的不是最像的结构对，而是在固定对应/模态下最有信息、且两侧可重复的结构对。”**

**P5 贡献与结果预览**
- 系统（主 claim）：training-free、前馈、结构对应的 I2P；单图 + 米制单目深度 ↔ 无色点云，无匹配训练/地图/CAD/语义（范围写死，查新后用“first”）；
- 目标：把局部可观测性与全局多模态显式放进结构对应搜索；
- 算法：training-free 结构假设搜索 + 两级评分（L_h/U_h）+ 多模态保留/弃配（v0 平面，折棱/交点增量）；
- 分析：约束秩/零空间；DA3 米制主分支 SE(3)；相对深度条件 Sim(3)；满秩≠可信；
- 实验：固定 score 的后端对照（有 task-trained 权重时做因子实验）；同覆盖率灾难率、top-K 模态召回、覆盖率/FPS；24 对开发后扩独立全量。

## 2. 一句话机制（电梯稿）

> 结构对应不是分数，是约束；好的对应在固定对应/模态下最大化局部位姿信息，并让分离的模态显现；坏的对应留下连续零空间或未被分离的多解。配准就是选这样的对应，并如实报告还剩多少不确定（不是“证明正确”）。

## 3. 三个图（论文图规划）

1. **Fig.1 概念图**：best-match + RANSAC（重复结构下高置信错解）vs 解集收缩（保留两个模态/弃配）。
2. **Fig.2 方法图**：侧内兼容图 → 两平面对 R 假设（符号枚举）→ 门控 → 重关联/精化 → 两级 L_h/U_h 评分 → 模态聚类。
3. **Fig.3 理论图**：1/2/3 平面、平行/共面、3 平面 vs 4 平面/折棱端点的秩与零空间；重复墙的两模态。

## 4. 审稿人最可能记住的一句话

**“They don't just register; they contract the pose set and keep the modes.”**

## 5. 与用户意图的对应

- “先把两侧结构表示提取出来”：§3 平面 + 平面安排（交线/交点）；v0 平面，折棱/交点由安排导出。
- “结构元素之间的跨模态对应”：侧内不变量 → 两平面对假设 → 跨侧门控 → 重关联。
- “由对应整体、联合地解位姿”：联合 assignment + SE(3) 精化 + 信息增益评分。
- “交叉学科”：3-2-1/旋量（约束张成）、药效团 clique（关联图）、蛋白对齐（部分对应/交替拟合）、D-opt-inspired 条件信息（U_h）；Laman/sheaf 不作机制主张。
- “自然的故事”：不是“在 FreeReg 上改模块”，而是“配准的目标函数错了：应最大化解集收缩，而不是最大一致集”。
