# RRE-only 粗位姿旋转候选共识选择：结果（2026-12-19，dev56 探索）

## 研究动机与范围

按用户架构，TF-Global 是**粗位姿阶段**：目标是尽量降低 RRE、让源/目标结构旋转对齐；平移偏差留给后续精位姿。本试验**只做 RRE-only 粗选择**，不做任何平移精化、不看 RR/RTE 反向调选择器、无训练/无 GT 评分/无阈值分类。

诊断（`output/freereg_swapview/diag_rre_candidates_ind56.json`）：
- 冻结 dev56 plus 26 槽池（D4 13 + Structural v2 13）oracle min RRE<5° 覆盖 **51/56**，mean min 3.24°、median 2.62°；oracle min RRE<10° 55/56。
- 冻结基线 `plus_f1` 仅选中 29/56 RRE<5°（mean 5.68°、median 5.20°，27/56 RRE≥5°）；其中 22/27 高 RRE 对池内已有 RRE<5° 候选 → 瓶颈是**选择**。
- 第二轮尝试的两个选择器（`rot_nn_normal`, `rot_corr_max`）未达判据（见 `RRE_SELECTION_RESULTS_20261219.md`）；本轮改用候选旋转共识。

## 方法（冻结）

- 候选池冻结为 dev56 plus = D4(13)+Structural(13)=26，槽位/平移不改，无新提案。
- 只用候选 `T_s2t` 的旋转部分 `R_i=T_i[:3,:3]`，计算两两 SO(3) 角 `θ_ij=angle(R_i,R_j)`（`trace(R_i^T R_j)`）。
- 共识分数（连续 Gaussian 核，固定尺度 `σ=10°`，与结构先验粗旋转步长 0.15 rad≈8.6° 同量级，不是分类阈值）：
  \[
  S_{\mathrm{cons}}(R_i)=\sum_{j=1}^{26}\exp\!\left(-\tfrac12(\theta_{ij}/\sigma)^2\right)
  \]
- 取 `argmax_i S_cons(R_i)` 的候选为粗位姿；不读取候选平移，无阈值门控，无 GT，无训练。
- 基线 `plus_d5` / `plus_f1` 从冻结 `eval_structural_ind56_v2.json` 重建并校验指标一致；参考列 `plus:rot_edge_normal`、`d4:rot_dist_J` 来自 `rre_coarse_fine_ind56_v2.json`（只读对照）。
- 第一轮评审线程 `01a28d8c-a56c-7a31-a11f-435f7bbfd188` 与最终评审线程 `01a28d93-4ba2-75d0-83e2-d0bf93b3ad2a` 的意见均已落实到新脚本：输入 56 唯一 ID/7×8/13 槽/`valid_T`/index/group/src_rank/基线指标完整校验；基线指标与固定 high27 集合在任何新方法评分前独立保存；新方法选择/GT评测异常隔离；非有限分数不可选并记录有效分数；高27 pooled 与 scene-macro 分开标注；报告逐 scene 有效数、成功判据原始值、p 探索性未校正。

正确性/完整性：meta `n=56, unique=56, infra_errors=0, new_selection_errors=0, new_metric_errors=0, evaluation_complete=true, high27_locked_n=27`；7 scene×8 对，全部 56 对 pose_valid；全部基线/reference 指标重算与旧结果一致（含 NaN/标志一致性校验）；每对保存全部 26 槽分数、有限性、来源/rank、错误槽；全部 26 槽有限且无错误槽；基线指标快照与 high27 IDs 在评分前锁定保存。

## 总体结果（dev56，scene 宏平均，固定 56 分母）

| 配置 | RRE<5 率（计数） | RRE<10 率（计数） | RRE mean° | RRE median° | 次要：RR | bad_total | RTE mean m |
|---|---:|---:|---:|---:|---:|---:|---:|
| plus_d5（基线） | .518 (29/56) | .929 (52/56) | 5.717 | 5.258 | .3214 | 45 | .213 |
| plus_f1（基线） | .518 (29/56) | .929 (52/56) | 5.678 | 5.197 | .3929 | 43 | .198 |
| **rot_cluster10（本轮）** | **.625 (35/56)** | **.964 (54/56)** | **4.953** | **4.373** | .3393 | 48 | .220 |
| 参考：plus:rot_edge_normal | .571 (32/56) | .875 (49/56) | 11.408 | 4.969 | .4821 | 42 | .249 |
| 参考：d4:rot_dist_J | .607 (34/56) | .911 (51/56) | 5.309 | 4.943 | .3571 | 46 | .198 |

配对比较（新配置 vs 基线，探索性 McNemar p 未校正）：

- vs `plus_d5`：RRE<5 **W13/L7**（p=.263；.625 vs .518）；RRE<10 **W3/L1**（p=.625；.964 vs .929）；RR W8/L7（次要，p=1.0）。
- vs `plus_f1`：RRE<5 **W13/L7**（p=.263）；RRE<10 **W3/L1**（p=.625）；RR W7/L10（次要，p=.629；.339 vs .393）。

## 固定高 RRE 集合（plus_f1 选中 RRE≥5 的 27 对）

| 配置 | 高27中 RRE 下降数 | 降到 <5° | 降到 <10° | 高27 pooled mean 前→后 | 高27 pooled median 前→后 | 高27 scene 宏 mean 前→后 | 高27 scene 宏 median 前→后 |
|---|---:|---:|---:|---:|---:|---:|---:|
| plus_f1 | 0/27 | 0 | 23 | 8.244→8.244 | 7.742→7.742 | 7.804→7.804 | 7.476→7.476 |
| **rot_cluster10** | **21/27 (77.8%)** | **13/27** | **26/27** | **8.244→5.991** | **7.742→5.430** | **7.804→5.097** | **7.476→4.511** |
| 参考 plus:rot_edge_normal | 17/27 | 13/27 | 22/27 | 8.244→18.864 | 7.742→5.305 | 7.804→15.059 | 7.476→6.620 |
| 参考 d4:rot_dist_J | 19/27 | 10/27 | 22/27 | 8.244→6.997 | 7.742→6.805 | 7.804→6.345 | 7.476→6.328 |

## 预注册成功判据核对（原始判据，未移动）

| 判据（rot_cluster10） | 结果 |
|---|---|
| `evaluation_complete=true`（0 infra/选择/指标错误） | **通过** |
| 整体 RRE<5 计数严格 > 两基线（>29，实际要求 ≥30） | **通过**：35/56 |
| 整体 RRE<10 计数 ≥ 两基线（≥52） | **通过**：54/56 |
| 整体 RRE mean ≤ 两基线较小值（≤5.67796°） | **通过**：4.953° |
| 整体 RRE median ≤ 两基线较小值（≤5.19670°） | **通过**：4.373° |
| 高27多数（≥14/27）RRE 下降 | **通过**：21/27 |
| 高27 **scene-macro** mean 与 median 均下降（协议口径） | **通过**：scene 宏 7.804→5.097 / 7.476→4.511；pooled 8.244→5.991 / 7.742→5.430 仅描述 |
| 更强目标：高27 >half（≥14/27）降到 <5° | **未达**：13/27（差 1 对）；但 26/27 已降到 <10° |

**披露（最终评审补充）**：\n- 评分只依赖候选旋转，自项恒为 1 不改变排序；精确并列由 `np.argmax` 选靠前槽位；输出保留所选候选原始 T（含原平移，未做平移精化）；本试验不能描述为完全不读取平移（最终输出携带原 t），但评分/选择不读平移。\n- **重复计票**：D4 每对 13 槽按 8 位小数仅 8–9 个不同旋转（56/56 对有重复）；Structural 53/56 对有重复、唯一数 3–13。因此这是**候选槽位共识**，不是两类独立证据；对称结构/相关错误可形成错误密集簇；按冻结设计不去重。\n- σ=10° 是固定连续核带宽超参数（不是无参数/阈值分类）；`score_s` 仅选择增量耗时，非端到端 FPS；dev56 多轮使用且 pair 非独立，p 仅探索性未校正。\n\n**结论（RRE-only 粗阶段）**：旋转候选共识选择在冻结 dev56 上通过了全部预注册粗阶段成功判据；高 RRE 集合 21/27 对 RRE 下降、26/27 降到 <10°、13/27 降到 <5°，整体 RRE<5 从 29/56 提升到 35/56、RRE<10 从 52/56 提升到 54/56，连续 mean/median 明显下降。配对 W/L 为正（RRE<5 W13/L7、RRE<10 W3/L1），但作为开发集探索性结果不显著（p=.263/.625，多重比较未校正）；更强目标（高27过半<5°）差 1 对未达。

**披露与限制**：
- 本轮只在 RRE 上声称改善；**不声称 RR/bad 改善**：次要指标 RR `.3393` 低于 plus_f1 `.3929`（W7/L10）、bad 48 高于 43、RTE mean .220 高于 .198；按该架构这些平移相关指标留给后续精位姿处理，但必须如实并列。
- RRE 选择阈值（5°/10°）仅离线指标，不进入选择；σ=10° 为固定核尺度（探索诊断中 5–30° 均有类似方向，但本轮只报预注册 10°；不按 dev56 调 σ）。
- 这是开发集 dev56 探索，不是独立确认；p 值未做多重比较校正；不跑 confirm/test 调参；无端到端 FPS；相机链 P0 仍开放；proxy≠D3(render(TQ)) 等前轮限制不变。
- 无平移精化、无训练、无 GT 进入选择路径。下一步若继续，可把本旋转共识选择用于独立固定样本验证/作为粗位姿候选输出，而不是在本 dev56 上调 σ 或加阈值。

## 产物索引

- 计划/图：`idea-stage/RRE_CONSENSUS_SELECTION_PLAN_20261219.md`、`idea-stage/figures/rre_consensus_flow.png`
- 代码：`experiments/freereg_swapview/eval_rre_cluster_selection.py`（诊断 `diag_rre_candidates.py`；第二轮负结果 `eval_rre_selection.py`）
- 主输出：`output/freereg_swapview/rre_cluster_selection_ind56_v2.json`（`summary/high_rre/comparisons/success_checks`）
- 第二轮结果：`output/freereg_swapview/rre_selection_ind56_v1.json`（负结果，备查）
