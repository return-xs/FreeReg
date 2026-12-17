# 粗位姿来源澄清（用于 SNAP 投影提示，2026-12-15）

## 结论
- 当前这轮 SNAP/SAM3 目标图/结果图**没有产生也没有使用粗位姿**；只是 source/target 各自结构边提取诊断。
- 若下一步用“source SAM3 词表/轮廓经粗位姿投影提示 SNAP”，粗位姿必须由**无 GT、无已知初值的全局结构配准**产生候选集，不得来自 GT、人工标注、oracle 或历史被污染缓存。

## 计划中的粗位姿来源（按优先级）
1. **无初值全局结构假设（主路，遵循 final proposal v2）**：
   - 输入：source SAM3 关键结构边缘（B 轮廓、wall/floor 区域边界 C 候选、polygon 主顶点 J）+ target 稳定 SNAP masks / depth plane-label dihedral C 有限段 / 深度平面法向。
   - 不变量：成对 3D 距离比尺度分布（多峰估计）、边方向角、平面二面角/法向、区域邻接/拓扑关系；尺度/旋转不变兼容图。
   - 求解：稀疏兼容图定预算 RANSAC + Umeyama Sim(3) 估计 (R,t,s)，尺度约束到峰区间，保留 top-K 假设 → **粗位姿候选集 H_0**（不是单一 pose）。
   - 这条路径目前**尚未实现**，是下一实验（Stage 0 bootstrap）的内容。
2. **FreeReg 原 A 臂作为并行 proposer（可选）**：冻结图像-点云特征匹配 + 3D-3D RANSAC/精修产生的 GT-free 粗位姿。只允许使用完全无 GT 的推理产物；历史 E10–E14/E21/E32/E65 粗位姿曾用真值/标注，禁止复用。
3. **不得使用**：缓存中的 GT pose、best-of-pool、人工画的边/角点当位姿初值。

## 用粗位姿投影提示 SNAP 的正确闭环（防自证）
- 对每个粗位姿假设 H_k，把 source SAM3 mask 中心/轮廓/顶点投影到 target 深度相机坐标；
- 只保留投影落在有效深度/raw 邻域且平面/法向一致的 prompt 点，送入 SNAP 分割 target masks；
- 用 raw target sparse 点边界支持、depth jump/平面一致性、SNAP prompt 共识稳定性验证目标 mask；
- **自证禁令**：用 H_k 生成的目标 mask 不能作为证明 H_k 正确的独立证据；H_k 必须由独立的 raw target 观测/空间块留出验证，且保留无初值全局路径并列提议；冲突或不确定时弃配。
