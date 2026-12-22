# RRE-only 粗位姿选择试验计划（2026-12-19，第二轮）

## 研究动机（范围收回）

按用户明确架构：**TF-Global 是粗位姿阶段，只负责把结构/旋转对齐、把 RRE 偏大的 pair 比较小；RTE 留给后续精位姿流程**。上一轮误把平移-only 精化也作为实验内容，不在本阶段目标内，相关 fine 结果只作归档，不再作为本阶段结论。

现有 dev56 诊断（冻结 D4+Structural 26 槽候选池）：
- oracle（离线 GT 仅用于诊断）池内 min RRE<5° 覆盖 **51/56 对**，mean min RRE 3.24°、median 2.62°，RRE<10° 55/56；说明低 RRE 候选绝大多数已经在池里。
- 当前冻结算术基线 `plus_f1`（D4+Structural fixed-ref F1）选中结果仅 29/56 RRE<5°，RRE mean 5.68°、median 5.20°；27/56 对 RRE≥5°，其中 22/27 对的池内已有 RRE<5° 候选，只有 5 对池内无 RRE<5° 候选。
- 因此本阶段主要瓶颈是**粗位姿选择/旋转敏感评分**，不是候选生成；本轮只研究 RRE-only 选择，不研究平移精化。

## 预注册方法（固定 dev56，冻结 plus 26 槽，不改候选、不调参）

在现有 `FixedSourceViewObjective` 分量与结构场之上增加两个固定、连续、无训练、无 GT、无阈值分类的**旋转敏感选择分数**（top-1）：

1. `rot_nn_normal`（软最近邻法向对齐，纯旋转）：
   - 源/目标有效粗法向均匀采样各 200（`p=None`，seed=0），单位化；固定 κ=10。
   - 对候选旋转 R，计算核 `K_ij=exp(κ((R n_s,i·n_t,j)^2−1))`，分数
     `S_nn(R)=0.5*(mean_i max_j K_ij + mean_j max_i K_ij)`。
   - 与已有全对求和的 `J(R)` 不同，使用双向软最近邻抑制密集平面/背景法向堆积导致的全局相关误高；不依赖平移。
2. `rot_corr_max`（旋转后最优平移的结构相关峰，纯旋转）：
   - 对候选旋转 R，复用结构先验冻结的 3D 法向条件化密度互相关定义：`C_R(t)=corr(ρ_s,ρ_t)+2Σ_k corr(ρ_s n_s,k, ρ_t n_t,k)`，固定 h=.10m、σ=.8 vox、zero-padding≥3σ、选区 lag 盒 `[-2,2]^3`、源/目标边权归一化。
   - 分数 `S_corr(R)=max_{t∈[-2,2]^3} C_R(t)`；把平移最大化消去，只评价该旋转是否存在良好结构对应；使用现有 `correlation_peaks(..., n_peaks=1)` 精确取得合法 lag 内最大值（不新增阈值/不改参数）。
   - 该分数不含 GT，不读取候选 T 的平移部分（只取 R）。

对照：同一 26 槽池上的冻结 `plus_d5`、`plus_f1`（从 `eval_structural_ind56_v2.json` 重建并校验指标一致）；上一轮 `plus:rot_edge_normal`、`d4:rot_dist_J` 仅作为参考数值并列，不在本轮重选/调参。

## 指标与成功判据（只围绕 RRE）

- 固定 dev56 56 对（7 scene×8），不删样本；输入断言同前（唯一 ID、每池 13 槽、合法 index/group/src_rank、候选平移盒、基线指标重建一致）。
- 主指标：scene 宏平均 `RRE<5°` 率、`RRE<10°` 率，以及连续 RRE mean/median（连续误差只在 pose_valid 上统计，无效计入 fixed denominator 的命中失败与 bad）。RR/RTE/bad 只作为 v2 协议伴随披露，不作为本轮选择/成功依据。
- **高 RRE 目标（对齐用户目标）**：以 `plus_f1` 选中 RRE≥5° 的 27 对为固定离线对照集合，统计新选择器把其中多少对降到 RRE<5° / <10°；同时报告整体 `RRE<5°` 宏率与计数变化。
- 预注册成功判据（粗阶段）：(a) 新选择器整体 `RRE<5°` 宏率严格高于 `plus_d5` 与 `plus_f1`；(b) `RRE<10°` 宏率不低于二者；(c) 连续 RRE mean 与 median 均不差于二者；(d) 在上述 27 对高 RRE 集合中，超过一半（≥14/27）降到 RRE<5°（或至少明确报告达到多少对，未过半则不算完成用户目标）。配对 W/L 与 McNemar p 仅作探索性、未校正；不因挑最优配置宣布成功。
- 禁止：用 GT RRE/阈值参与选择；用 RR/RTE 反向调 RRE 选择器；做任何平移-only fine refinement。不跑 confirm/test 调参。

## 预算/代码/流程
- 每对：构建固定源场 1 次；26 候选的 `rot_nn_normal` 为固定 200×200 法向核，`rot_corr_max` 为 26 次四通道 3D FFT 相关（与结构先验同参数）。纯 CPU 多进程；输出 JSON；不写系统盘。
- 代码：`experiments/freereg_swapview/eval_rre_selection.py`；诊断依据：`experiments/freereg_swapview/diag_rre_candidates.py`（`output/freereg_swapview/diag_rre_candidates_ind56.json`）；流程图 `idea-stage/figures/rre_selection_flow.png`（脚本 `draw_rre_selection_flow.py`）。
- 评审：运行前提交 Codex `gpt-6-astra` max；修正后再跑；结果写入 `RRE_SELECTION_RESULTS_20261219.md`、`IDEA_REPORT.md`、`EXPERIMENT_TRACKER.md`、`实验树.md`。
