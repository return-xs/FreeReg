# 最终提案（2026-12-14）：Training-Free 结构对应 I2P

## Problem anchor

单张 RGB + DA3 米制单目深度 → 无色 3D 点云；**training-free、前馈**；无地图/CAD/语义；输出位姿，并在结构不足时弃配/部分位姿。

## Thesis

结构对应不是“给候选打分”，而是**由结构元素产生对应并联合解位姿**：两侧平面 → 平面安排（交线/交点）→ 侧内兼容 → 两平面对只求 R → 三法向定 t / rank 4 定 (t,s) → 容量重关联/精化。只有最终位姿是目标。

## Contributions

1. **系统（主 claim）**：training-free、前馈、单图↔无色点云、无地图/CAD/语义的结构对应 I2P；范围写死，正式查新后用 “to our knowledge, first”。
2. **机制**：平面安排 + 带容量关系 + 服从秩理论的求解链（两平面对只定 R；三法向定 t；Sim(3) 用 `q=q0+ker A`）。
3. **诊断**：`L_h` 保留近最优、`U_h` 在固定对应/模态下排序、秩/`λ_min` 硬门、多模态/弃配；`U_h` 不是证书。
4. **实证**：E0 端到端 pose；E2 固定 score 隔离后端；最终 disjoint full benchmarks。

## Closest work and difference

- **PlanaReLoc (CVPR 2026)**: 单目平面 + 学习式跨模态匹配 + 两平面对最小解 + 联合 t,s + 一对多；需学习匹配器 + 预建 3D 平面地图。**我们 training-free、单图↔点云、无地图**；后端保留多模态/条件信息。
- **Z-FLoc/PadLoc**: training-free，但 2D 楼层平面 + 重力/尺度，不是 3D 点云 6-DoF。
- **ZIL/PinNet/SG-Reg**: 训练式/语义建图。
- 可主张的系统空白：training-free 前馈单图↔无色点云的结构对应 I2P；需正式查新确认（含非 arXiv/专利）。

## Method (v0)

- 元素：平面（法向、偏移、支撑、协方差）；折棱/交点由平面安排导出（E0 后增量）。
- 对应：侧内不变量兼容图；跨侧初始候选不做位姿相关门控；两平面对 → R；法向扩展；三法向 → t；容量关系。
- 评分：`L_h=Σw~−ρ_h(Σ_eff,h^{-1/2} r_h)`，保留近最优；`U_h` 固定对应/模态下局部信息；秩/`λ_min` 硬门；多模态聚类。
- 输出：位姿/部分位姿/歧义集/弃配。

## Evidence already available

- 48 个平面标签缓存（24 对×两侧）：每图 7–12 平面、非平行对中位 72.7%（**背景统计，不是实验指标**）。
- E 系列可复用代码：E13 线图/交点、E14 关系矩阵、E32 循环序、`cloudstruct` 平面/边界、`proto_planes`、`perspective_normals`。
- 旧数字多含 GT 渲染/人工节点，**不复用**。

## Primary endpoint（2026-12-15 同步修正）

**最终位姿**：RR 官方阈值（ScanNet/3DMatch RRE<20° 且 RTE<0.5 m；KITTI 10°/4 m；弃配计失败）、中位/均值 RRE/RTE、FPS（≥FPS_A/3）。旧写的 5°/0.2m 仅历史严格口径，不作主判据。覆盖率/平面数/候选 F1 不单独成指标；只作 pose 失败诊断。

> 2026-12-15 用户意见：基元改为“关键结构边缘之间的交点（角点）”，不是关键点/折棱端点。详见 `idea-stage/IDEA_REPORT_20261215_edge_intersection.md` 与 `PREREG_EDGECORNER_20261215.md`。

## Risks

- 源平面偏差/过分割；共享平面可能不足；重复结构多模态；满秩但错误对应；PlanaReLoc 规模大（7,735+1,023），24 对只作开发。
- 回退：弃配/部分位姿；与 A 融合；若 E0 无位姿收益，停并写失败分析。

## Next step

建 `experiments/freereg_structcorr/`，先画结构图 PNG，再跑 E0 的 6–8 对端到端 pose（RR/RRE/RTE/FPS）。不做覆盖率审计。

## Artifacts

- 详细方案：`idea-stage/IDEA_REPORT_20261214_structural_correspondence.md`
- 实验计划：`refine-logs/EXPERIMENT_PLAN_STRUCTCORR_20261214.md`
- 预注册：`idea-stage/PREREG_STRUCTCORR_20261214.md`
- 故事：`idea-stage/PAPER_STORY_20261214.md`
