# RRE-first 粗位姿 + 平移-only 精化：实现/评审审计（2026-12-19）

- 计划/图/结果：`idea-stage/RRE_COARSE_TRANSLATION_PLAN_20261219.md`、`idea-stage/figures/rre_coarse_translation_flow.png`、`idea-stage/RRE_COARSE_TRANSLATION_RESULTS_20261219.md`。
- 代码：`experiments/freereg_swapview/eval_rre_coarse_fine.py`；主输出：`output/freereg_swapview/rre_coarse_fine_ind56_v2.json`、`output/freereg_swapview/rre_coarse_fine_named6_v2.json`（v1 为评审前试跑，已弃用）。

## 评审与修订（thread `01a28d71-ea75-74a2-b715-ebc08305e125`）

已按评审意见完成修订并重跑（v2）：
1. **异常隔离**：per-variant coarse `eval_ours_pair`、fine refine、fine metrics 分开 try；任一失败保留其他结果、进入固定分母（RR=0/bad/连续无效）并计数。v2 meta：infra 0、coarse variant error 0、fine refine error 0、fine metric error 0。
2. **同池粗对照**：读取旧 evaluator 补全 `d4_d5/d4_f1`、`struct_d5/struct_f1`、`plus_d5/plus_f1`（单池基线只 coarse）；重建后按 index/group 验证、重算 RR/RRE/RTE/RMSE 与旧 selection 一致（336/336 通过）；新选择器同时与同池基线和 plus 基线配对比较。
3. **冻结输入断言**：56 个唯一 pair ID、每 pair D4/Structural 各 13 槽、索引非负不越界、group 与 src_rank 与候选元数据一致、所有候选 T 合法且平移在 `[-2,2]^3` 内、初始 clip 不改变起点。
4. **低 RRE 子集统计**：按 coarse 结果一次性固定 `all_fixed_denominator`、`coarse_RRE_lt5`、`coarse_RRE_lt5_RR0`，报告分母、RR 转化/损失、配对 RTE/RMSE 前后均值/中位、bad/RR0 失败数；补 fine 输出与 `plus_d5/plus_f1` fine 的配对比较。
5. **口径修正**：RR/bad 均为 scene 宏平均（dev56 7×8 下相同但实现合规）；连续 RRE/RTE/RMSE 仅对 pose_valid 计算实际误差，无效不计连续均值而计入 bad；计划删除“错误 pose 以 RRE 上限处理”；计划与图统一严格成功判据（`RRE<5` 严格大于同池 F1&D5、`RRE<10` 不低于两者、RRE mean 和 median 均不退化）；p 值明确标为探索性未校正；fine 预算写为固定上限 49（实际更少，mean 30.7–43.6）。
6. **语义说明**：`rot_normal_term`/`rot_edge_normal` 仍经投影、facing、support 依赖平移，不是纯旋转分数；仅 `rot_dist_J` 为纯旋转核。RRE 在 fine 后完全保持（max abs diff 9.36e-13）是旋转固定正确性不变量，不作为 fine 有效证据；RR 与 bad 非互补（同时报告）。

## 诚实性/契约

- 无 GT 进入 components、top-1 选择或 fine 平移搜索；`eval_ours_pair` 的 GT 仅用于离线指标后处理；无训练、无 RoMa、无 FreeReg 分支缓存、无硬阈值分类（RRE<5/<10 仅离线指标）。
- 固定 56 对分母，所有预注册 11 个 fine-enabled 配置及同池基线全部报告；不因结果挑最优配置宣称成功；不调步长/权重。
- 限制：相机链 P0 开放；proxy≠D3(render(TQ))；dev56 非独立确认；p 值未做多重比较校正；计时非端到端 FPS；单池基线无 fine 对照（按评审要求不加）。
