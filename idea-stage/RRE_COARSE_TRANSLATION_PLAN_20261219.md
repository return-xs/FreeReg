# RRE-first 粗位姿 + 平移精化验证计划（2026-12-19）

## 研究动机

用户明确当前架构：**TF-Global 是粗位姿阶段**，目标是让源/目标两侧结构尽量对应上；只要旋转误差（RRE）尽量小、进入正确旋转盆地，剩余平移偏差（RTE）应交给后续精位姿优化处理。当前 v2 结构先验提案已有较高低 RRE 候选覆盖（dev56 Structural pool 38/56 含 RRE<5° 候选；D4+Structural F1 选中 29/56 RRE<5°），其中仍有 12/56 为 RRE<5° 但 RR=0（RTE 中位 .192m）；但旧 `local_refine_source.py` 使用 source-view edge proxy 从 D4 top1 精化，对 RRE<5° 子集 RR 0.500→0.500，说明现有精化目标/流程尚未证明能吃掉低 RRE 的平移偏差。

本试验验证两个相连假设：
1. **粗位姿选择应以旋转/结构对齐为核心**：在冻结的 D4+Structural 26 槽（及单独 13 槽）候选池上，用固定连续、无训练、无 GT、无阈值分类的旋转/结构分量选择器，能否比 D5/F1 选出更高比例的低 RRE 粗位姿（RRE<5°、<10° 与连续 RRE），同时接受平移偏差留给后段。
2. **低 RRE 粗位姿经固定预算的平移局部精化可被利用**：从各选择器输出的粗位姿出发，用冻结的固定源视角 proxy 做固定步长、旋转固定的平移-only pattern search，检查能否在保持/改善 RRE 的同时降低 RTE、提升 RR；不通过 GT 选择或门控。

## 预注册实验设计（固定样本 dev56；named6 可选 sanity）

### 输入候选池（冻结，不重新提案）
- `struct`：Structural-prior v2 13 槽（`structural_ind56_v2.json`）。
- `d4`：D4 orig 13 槽（`tf_candidates_ind56.json`）。
- `plus`：D4+Structural 26 槽（上述两者并集，顺序与 evaluator 一致）。
- 所有 56 对保留在固定分母；同池基线从 `eval_structural_ind56_v2.json` 读取全部三池：`d4_d5/d4_f1`、`struct_d5/struct_f1`、`plus_d5/plus_f1`（新选择器与同池 F1/D5 比较，同时保留 plus 比较）；单池基线只做 coarse 对照，不追加单池 fine 实验。
- 输入断言冻结：pairs-file 无重复 ID、每 pair D4/Structural 各 13 槽、索引非负且不越界、`group` 与 `src_rank` 与候选顺序一致、所有冻结候选 T 合法且平移在 `[-2,2]^3` 内；基线重建按 index/group 重建后重算指标与旧 selection 指标一致（RR/RRE/RTE/RMSE）。

### 预注册粗位姿选择器（连续分数，无 GT）
所有候选先在冻结 `FixedSourceViewObjective` 上批量计算 `score_components`（edge_term/depth_term/normal_term 等），并在固定有效法向样本上计算旋转-only 结构核分数 `J(R)`（与结构先验完全同一定义：200/侧均匀采样、seed0、κ=10、`Σ exp(κ((R n_s·n_t)^2−1))`）：
- `rot_normal_term`：max `normal_term`（固定源视角 proxy 的法向对齐分量；它仍通过投影/facing/support 依赖平移，**不是纯旋转分数**，名称 `rot_` 仅表示 RRE-first 意图）。
- `rot_edge_normal`：max `edge_term + normal_term`（结构边缘 + 法向，两通道等权，去掉深度 Pearson 项；同样仍依赖平移，不是纯旋转分数）。
- `rot_dist_J`：max `J(R)`（纯旋转法向分布核，完全不依赖平移）。
- 对照基线：`plus_d5`、`plus_f1`（已有冻结指标）；同时在 pooled 各池上报告原有 D5/F1 以供参照。

### 指标（统一 v2 离线评测，GT 只用于离线）
- 粗位姿主指标（RRE-first）：按 scene 宏平均的 `RRE<5°` 率、`RRE<10°` 率，以及逐 scene 宏平均的连续 RRE mean/median。固定 56 对分母用于 RR、RRE<5/<10 命中率等；连续 RRE/RTE/RMSE 只对 `pose_valid` 姿态计算实际误差，无效姿态不参与连续均值并计入 bad；逐 scene 报告有效姿态数。RR 与 bad 不是互补事件，必须同时报告。
- 保留原 v2 `RR`/`bad_pose`/RRE/RTE 报告，不以 RRE 指标替代协议；错误但有效的姿态保留实际误差，不设 RRE 上限。
- 配对比较：新选择器相对**同池** D5/F1（及保留的 plus 基线）的 RRE<5°、RRE<10°、RR 命中 W/L + 精确 McNemar p；同时报告 fine 输出与 `plus_d5`/`plus_f1` fine 的配对比较。所有 p 值都是开发集探索性、未做多重比较校正；若据此作显著性结论需预先固定比较族并校正，不得从 9 个新配置中挑最优宣布成功。
- 低 RRE 子集固定统计：对每个选择器按 **coarse 结果一次性固定**两个离线子集：`coarse RRE<5°`、`coarse RRE<5° 且 RR=0`；报告各自分母、fine 后 RR 转化/损失、配对 RTE/RMSE 前后均值/中位、bad/RR0 失败数。

### 平移-only 精化（冻结固定预算）
从每个被选粗位姿出发（固定字段 proxy，无 GT）：
- 旋转保持固定，x 参数（T_s2t 目标坐标系平移）做固定坐标 pattern search；步长 `[0.10, 0.05, 0.025, 0.0125] m`，每级最多 2 次移动，平移 clip 到 `[-2,2]³`；断言初始 clip 不改变冻结起点；目标为冻结 `FixedSourceViewObjective` full score；每起点**固定上限** 49 次 proxy 评估（初始 1 + 4×2×6，实际可更少），记录实际 eval 数/耗时；无阈值。
- 对每个粗选择器输出分别报告 refine 前/后指标、RR wins/losses、RRE<5 保持率、RTE 变化；固定 R 时 RRE 保持不变是正确性不变量，不能作为 fine 有效证据。
- 异常隔离：per-variant coarse 指标、fine refine、fine 指标分别 try/catch；任一失败保留已完成结果并进入固定分母（RR=0/bad=true/连续无效），记录错误计数。
- 不按 dev56 结果调步长/选择器；所有预注册选择器/池全部报告。

### 成功/停止判据（实验决策，不是数据阈值）
- **粗选择器成功**（必须同时满足，针对同池 F1 和 D5）：宏 `RRE<5°` 率**严格大于**同池 F1 与 D5；宏 `RRE<10°` 率不低于同池 F1 与 D5；连续 RRE 宏 mean **和** median 均不差于同池 F1/D5。所有 56 对固定分母、不删样本；W/L 仅作探索性证据，不因保留两个基线比较之一而选最优。
- **完整架构成功**：在粗选择器成功基础上，固定低 RRE 子集（尤其 `RRE<5 & RR=0`）上 fine 平移精化有正向 RR 转化与配对 RTE/RMSE 改善，且全 56 对 fine 后 RR 宏平均优于同池基线 fine、bad 不恶化；否则只能报告粗阶段部分结果或负面。
- 若平移-only 精化在低 RRE 粗位姿上不能稳定降低 RTE 或反而破坏 RRE/RR，则如实报告“当前这套冻结 proxy 与预算未能兑现平移修复”，不否定整个“粗旋转→精位姿”架构，也不把 RRE 降低包装成端到端收益。
- 不跑 confirm/test 调参；结果写入 `IDEA_REPORT.md`/`EXPERIMENT_TRACKER.md`/`实验树.md` 及结果文档。

## 预算/实现
- 每对：构建固定源场 1 次（约 1s）；对 ≤26 个候选计算 `score_components`（批量）+ `J(R)`；选定后按需做平移-only refine（≤49 次 proxy score）。纯 CPU，多进程 8–12 workers；输出 JSON；不写系统盘。
- 代码：`experiments/freereg_swapview/eval_rre_coarse_fine.py`；流程图 `idea-stage/figures/rre_coarse_translation_flow.png`（脚本 `draw_rre_coarse_translation_flow.py`）。
- 无训练、无 RoMa、无 FreeReg 分支/缓存、无 GT 进入选择/精化。
