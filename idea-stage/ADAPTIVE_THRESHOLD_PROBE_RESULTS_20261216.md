# 自适应阈值 5 方向原型实验结果（2026-12-16）

范围：按批准方案先做 5 个方向的子调研 + 原型探针（不改正式 CP_REGION 配置，不宣称完整配准提升）。
子调研：`research-wiki/ADAPTIVE_THRESHOLD_SURVEY_20261216.md`
原型代码：`experiments/freereg_coarsepose/adaptive_features.py`、`experiments/freereg_coarsepose/probe_adaptive.py`
结果：`output/freereg_coarsepose/adaptive_probe/summary.json`、`soft_edges_3pairs.png`、`D4_descriptor_dist.png`
样例：dev24 `scene0642_02:0->1`, `scene0661_00:18->19`, `scene0588_02:0->1`。

## D1 局部噪声尺度与固定阈值的无量纲倍数
- 估计：`local_depth_noise_scale` = 局部切平面邻居残差 `/` 中位鲁棒尺度。
- 三个样例 σ_med：0.00233 / 0.00250 / 0.00165 m；σ_p90：0.00494 / 0.00559 / 0.00416 m。
- 当前固定阈值换算为 σ 倍数：
  - `jump_thr 0.08 m` = 34.4 / 32.0 / 48.3 σ（跨场景 1.51× 变化）；
  - `plane_tol 0.12 m` = 51.6 / 48.0 / 72.5 σ；
  - `max_rms 0.10 m` = 43.0 / 40.0 / 60.4 σ；
  - `occl_jump 0.085 m` = 36.5 / 34.0 / 51.4 σ；
  - `plane_attach_tol 0.04 m` = 17.2 / 16.0 / 24.2 σ。
- 结论：固定米制阈值在不同 pair 对应不同噪声倍数（约 1.5× 偏差）；应改为以 σ_d 为单位的无量纲残差（z-score）或每帧分位数。

## D2 噪声归一化区域分割（初版）
- 用每 pair 的 σ_med 相对参考 σ（3 样例中位数 = 0.00233 m）缩放区域分割的米制阈值。
- 结果：
  - scene0642_02：scale 1.00 → regions 18→18，edge px 2166→2166；
  - scene0661_00：scale 1.07 → regions 17→18，edge px 2192→2253，B 1050→1049，C 973→1029；
  - scene0588_02：scale 0.71 → regions 17→15，edge px 2052→1810，B 32→0，C 2020→1742。
- 结论：只按 σ_med 线性缩放全部阈值会改变区域与 B/C 统计（允许不同 pair 自适应松紧），但不足以替代真正的鲁棒统计检验（F-test/MDL/图能量）；下一步需按方向 D2 用局部归一化边概率 + 鲁棒模型选择逐项替换。

## D3 软 B/C/P 特征（初版）
- 特征：
  - `occ_z = |ΔD| / max(local_same_label_slope, local_sigma)`（局部同侧梯度 + 噪声归一化的相对深度不连续度）；
  - `crease_z = dihedral_deg / (mean region normal uncertainty_deg)`；
  - softmax 输出 `p_B, p_C`。
- 结果（soft argmax≥0.5 计数对比旧硬分类 B/C）：
  - scene0642_02：soft 412/2414 vs hard 32/2134（occ_z med 0.33, p90 2.11; crease_z med 2.38, p90 9.98）；
  - scene0661_00：soft 1221/1360 vs hard 1050/973（occ_z med 0.78, p90 6.15; crease_z med 0.0, p90 8.03）；
  - scene0588_02：soft 72/2265 vs hard 32/2020（occ_z med 0.09, p90 1.52; crease_z med 4.76, p90 20.98）。
- 结论：相对斜率归一化让 B 不再被原始米制阈值控制，但 soft 阈值/温度仍待校准；需要后续用连续分数进入匹配而非硬类型。

## D4 描述子自归一化探针
- 现有 `max_feat_dist=0.85` 几乎不做筛选：三 pair 查询保留率 99.6% / 97.0% / 99.8%。
- 一/二近邻比值检验：ratio≤0.85 保留 10.4% / 7.7% / 7.1%；
- combination ratio 或 z-score≤-1：保留 23% / 20% / 23%；
- 最近邻距离中位数 0.454 / 0.526 / 0.468（跨 pair 变化），固定 0.85 阈值不能适配分布。
- 结论：匹配端应改为相对比值/分布 z-score/秩筛选；固定描述子距离阈值基本无区分力。

## D5 门控归一化探针（负结果）
- 使用 dev24 CP_REGION sealed 全部候选假设（82 正确 / 817 错误；离线 GT 判定 RRE<20°, RTE<0.5m 仅用于诊断）。
- 以旧门控分数（绝对分数）排序正确假设 AUC = **0.762**；
- 朴素按 pair 内候选分数做 robust z-score：AUC = **0.617**；按 pair 内 rank：AUC = **0.631**。
- 结论：直接把候选分数按 pair 内分布归一化会损害跨 pair 校准（负结果）；门控应使用真正零假设（随机/置乱对应、随机位姿、深度残差零分布）的显著性，而不是候选间简单 z-score。

## 受限/未完成
- 尚未将 5 方向合成新的正式配置，未重跑 dev24/test24；当前 CP_REGION 正式结果保持不变。
- D1 的 σ 仅用 4 邻切平面残差估计，未含传感器深度 z² 噪声模型；D2 仅验证阈值缩放敏感性；D3 软分数尚未接匹配；D4 仅描述子检索层探针；D5 仅候选分数校准探针，真实置换零分布待实现。
