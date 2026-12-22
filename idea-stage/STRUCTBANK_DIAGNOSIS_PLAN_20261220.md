# StructBank-MEV 架构瓶颈诊断计划（2026-12-20）

## 1. 研究动机

当前默认配置 **StructBank-MEV**（内部冻结版本 `d1d_fixedbudget_multievidence_v2_20261220`：anchor + 固定预算 D4/SP 交错 proposal bank + 五通道连续多证据验证头）在 7Scenes/ScanNet 的统一 AGENTS v2 结果已经归档，但在 7Scenes 上 RR 低于 FreeReg DA3（.4642 vs .5166），ScanNet 上高于 DA3（.7079 vs .6218），且两数据集都存在大量“bank 有 RR=1 候选但验证头选错”的 pair。现在**不做模块替换、不调权重、不按数据集改规则**，先用现有冻结结果与候选级数据做离线诊断，回答：

> StructBank-MEV 当前性能瓶颈究竟在 **proposal bank 覆盖**，还是 **连续验证/选择头**？若在验证头，具体是哪个通道/哪类证据、哪条误差轴（旋转 vs 平移）导致？优化优先级应落在哪一部分？

## 2. 待检验假设与可观测诊断

- **H1（proposal coverage bottleneck）**：新 bank oracle RR=1 仍显著低于参考/DA3，且扩大候选池（all27 union）能显著提高 oracle；选择器换什么都不够。
- **H2（verification/selection bottleneck）**：新 bank oracle RR=1 已高于 DA3，但当前选择头兑现率低（`selection_gap = oracle_RR1 − selected_RR` 大），大量 pair 在 bank 内已有 RR1 候选却被选中 RR0；优化应落在选择头的证据/评分。
- **H3（evidence channel / error-axis bottleneck）**：五通道中部分通道对 RR/RRE/RTE 区分弱或负贡献（单通道/leave-one-out/AUC 诊断），且选择错误主要集中在平移误差（低 RRE 但 RTE≥0.1）或旋转误差（RRE≥5）；若平移误差主导，则应优先强化平移/深度一致性证据或 proposal 平移生成，而非继续堆旋转核。
- **H4（dataset domain factor）**：7S 相对 DA3 的落后由 `bank 内无 RR1 候选但 DA3 成功`（proposal coverage 互补）与 `bank 有 RR1 但选错`（selection）共同造成，需量化两者比例与场景分布。

## 3. 诊断数据流（见 `figures/structbank_diagnosis_flow.png`）

所有诊断**离线**使用已冻结的 `full_eval_d1d_7s.json` / `full_eval_d1d_scannet.json` 逐 pair selection 记录（channel_all 原始 27 候选五通道、bank_pool_indices、选中的 T/指标、proposal_coverage）、compare JSON 中 FreeReg raw/DA3 离线指标，以及用公开/已冻结候选文件+GT 离线计算的候选级 RR/RRE/RTE；**GT 只用于离线误差诊断，不进入任何推理/选择/权重修改**。

诊断脚本：`experiments/freereg_d1d/diag_structbank_bottleneck.py` → `output/freereg_swapview/structbank_bottleneck_diagnosis_20261220.json`。

具体计算：
1. 2 数据集分别统计：新/旧 bank oracle RR1（macro/pooled/count）、selected RR、DA3 RR、raw RR、all27 union oracle；`selection_gap`、`proposal_vs_DA3_gap`。
2. pair 级交叉表：`bank_oracle1 & selected0`（selection miss）、`bank_oracle0 & DA3=1`（DA3-only coverage）、`selected1 & DA3=0`、both fail、both success；按 scene 拆分 macro 与计数。
3. Selection miss 的误差轴：选中候选的 RRE/RTE/RMSE 分位、RRE≥5 比例、RTE≥0.1 比例、低 RRE 高 RTE（平移失败）比例、低 RTE 高 RRE（旋转失败）比例；bank 内 oracle RR1 候选的误差统计。
4. 五通道诊断（new bank 内）：单通道 argmax top1 指标、leave-one-out（当前权重去掉某通道）、当前加权组合（复现正式结果）；候选级 AUC（RR1 vs RR0）、与 −RRE/−RTE 的 per-pair Spearman；选中候选与最佳 RR1 候选的分数 margin；按 RRE<5 / RTE<0.1 细分。
5. 预算诊断：新 bank oracle vs all27 union oracle（以及旧 bank），判断扩候选/扩大预算能带来多少上限增益。
6. 成本诊断：从正式 timing 中汇总 full-pool / retained-bank 各通道耗时与占比。

## 4. 探索性决策规则（预分析版本；最终口径以 §6 结果后修订和结果文档为准）

- 若 H2 成立（大致判定：`selection_gap` 显著大于 bank 扩到 all27 的 oracle 增益，且 selection miss 数明显多于 DA3-only/无候选可通过扩池补足的 pair）→ **优先优化验证/选择头**；
- 若 H3 显示某通道单通道/LOO 为负贡献或 AUC 低，或错误集中在平移轴 → **优化对应证据通道/误差轴**（具体到通道名/平移或旋转）；
- 若 H1 成立（扩池 oracle 增益显著、selection 已接近 oracle）→ **优先优化 proposal bank/生成器**；
- 若两者都大 → 给出主次排序与下一步最小优化对象，不把“优化架构”写成泛泛而谈。
- 不根据诊断结果调参或改默认配置；诊断只产出“应优化哪一部分”的结论与证据。

## 5. 评审与执行顺序

1. 写本计划 + 诊断流程图 PNG + 诊断脚本；
2. 提交 Codex `gpt-6-astra` max 评审（含研究动机、诊断是否会被 GT 泄漏/误导、结论规则是否可证伪）；
3. 修复后运行诊断脚本，检查输出；
4. 输出诊断结论文档并更新 `IDEA_REPORT.md` / tracker / 实验树；若结论仍不明确则继续细化诊断，不提前结束。


## 6. 结果后修订记录（2026-12-20，非预注册）

运行诊断并经过 Codex 评审后，保留 §2–§4 作为预分析/探索性设计记录，不把结果后形成的优先级写成预注册规则。最终解释与修正如下（详见 `STRUCTBANK_DIAGNOSIS_RESULTS_20261220.md`）：

- 加严了诊断实现：互斥失败分区 `selected_success / selection_failure_retained_bank_has_RR1 / retention_failure_full_pool_has_RR1_not_retained / generation_coverage_failure_no_pool_RR1`；DA3 deficit 条件分解与恒等式；shared-witness 加权贡献与 paired LOO；RMSE² 的 rot/trans/cross 精确分解与 scene-macro；integrity checks fail-fast；冻结 provenance；成本与 miss 条件宏平均覆盖（7S 7/7 scenes、501 misses；ScanNet 25/31 scenes、70 misses）及实测 sum 残差。
- **不能把“验证/选择头”称为数据证明的最大瓶颈**：全池无 RR1 的 generation coverage failure 在两数据集都大于 selection failure（7S 34.20pp vs 18.01pp；ScanNet 14.95pp vs 12.10pp），故“生成覆盖”是失败占比更大的独立研究目标。数据支持的是：retention/slot 扩容不是主要覆盖瓶颈（仅 1.38/2.16pp oracle 新增覆盖上界，且扩池会改变 bank 内 z-score/竞争，不能当无条件收益）；因此“先研究 bank 内连续验证/选择机制，再研究新 proposal 生成”是**基于可控性和已有正确候选的研究顺序建议**，不是预注册优先级。
- **不能宣称五个通道分别必要或当前组合最优**：normal_dot 是当前比较中 macro RR 最强的单通道，组合相对 only_normal_dot 有明确 RRE/RTE 误差控制收益；但 ScanNet 当前样本 `loo_nn` 的 RR/RRE/RTE/bad_pose 均略优于完整组合，7S `loo_nn`/`loo_d5` RR 略升但 RRE/RTE 变差。D5 的结论限定为“冻结选择失败、对照最高 combined 分数 RR1 witness 时，D5 平均加权负向分数贡献最大（pooled −2.148 / scene-macro −1.515）”，不证明权重过大；删除 D5 在 7S 修复 184、破坏 149 并恶化 RRE/RTE。
- **误差轴改为失败表征**：RTE 超阈覆盖 94%/93% 的 selection miss，7S RRE≥5° 子群 40.3% 大于 ScanNet 17.1%；但 RMSE² 分解中两数据集旋转项均值都高于平移项均值，cross 项强抵消，`no_cross` 比例不是总 RMSE² 的因果贡献率；不能预测只改善平移会获得主要收益。
- **DA3 反转解释限制为事件构成**：7S 上 selection miss 9.36pp、bank 不覆盖 12.00pp（全池无 RR1 11.50pp，retention 0.50pp）、本方法独有成功 16.12pp，净 DA3−本方法 +5.24pp；ScanNet 对应 5.43 / 5.41（4.70/0.71）/ 19.46pp，净 −8.62pp。该分解尚未解释具体域差异机制（深度质量、场景几何、可见性等）。

修订后的诊断流程图：`figures/structbank_diagnosis_flow.png`（由 `figures/draw_structbank_diagnosis_flow.py` 生成；图中不再书写预注册决策规则，而标注为探索性诊断映射）。
