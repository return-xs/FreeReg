# 多表示提案池 + 跨目标场证据（StructBank-MEV 架构优化诊断，2026-12-21；已按 round1 评审修订）

## 1. 研究动机（必须先回答）
用户明确停止实例场研究，回到 **StructBank-MEV** 继续寻找当前架构问题并优化。目标：统一 AGENTS v2、7Scenes test 2629 固定 manifest 下，**RR 超过 FreeReg DA3 (`da3_prune`) `0.5165937284327083`**，同时 RRE/RTE/bad 等指标不劣于当前 D1-D default（归档精确：`RRE_mean 6.399527139830122`、`RTE_mean 0.19096631022938285`、`RRE_median 4.486135669613754`、`RTE_median 0.15522161549337232`、`bad_pose_rate 0.7300973237067412`、`bad_pose_total 1832`、`n_valid_pairs 2629`）。不改默认直到达标且评审通过；不训练、无 GT/标注进推理/选择、无硬阈值分类、不删样本/不调数据集特异参数。

已知诊断（`idea-stage/STRUCTBANK_DIAGNOSIS_RESULTS_20261220.md`）：
- 当前 14 槽 bank oracle RR1 macro `.6442`，selected `.4642`，selection failure 18.01pp；完整 27 proposal 池 oracle `.6580`。
- 当前五通道 z-sum 在 7S 为 `.4642 / 6.3995 / .19097`；简单单通道/rank/copeland 替换均 ≤.465。
- **D5 已使用 `filled_target_field`**；需要检验的是 `FixedSourceViewObjective` 的目标场表示（raw vs filled）与候选来源/表示的交互，而非“验证头完全不看 filled”。
- 仓库已有冻结的独立结构表示提案：`dense_grid+filled`、`point2500+raw`。离线 GT-only 审计：当前 bank oracle RR1 macro `.6442`；当前 bank + 这两表示 union oracle `.7485`；14 槽四流 round-robin 去重 bank 的 oracle 需按本计划冻结去重/顺序契约重算（此前 120 对探针仅为样本内探索性信号，不是结论）。
- 候选原始池数量按公式 `1 + n_D4 + n_raw + n_filled + n_point`，7S 去重前每对实际 48–53 个（公式 1+nD4+nraw+nfill+npoint，理论最大 53）。

## 2. 代号映射表
| 代号 | 含义 |
|---|---|
| `pool_raw` | 全部原始冻结候选：`anchor` + `D4` + `SP dense_grid+raw` + `SP dense_grid+filled` + `SP point2500+raw`；仅用于审计数量/覆盖 |
| `pool_unique` | `pool_raw` 按原始顺序（anchor→D4→SP raw→SP filled→SP point）做数值去重（`rtol=0, atol=1e-9`，保留首次出现，后续同数值候选记录 `duplicate_of`）；所有公式/覆盖只在 `pool_unique` 上计算，避免重复候选改变 zscore 样本权重 |
| `current_bank14` | 当前 StructBank-MEV 归档固定 bank（anchor + 原 D4/SP raw 交错流 13 槽，`bank_pool_indices`，来自 `full_eval_d1d_7s.json`；仅作默认复现/对照） |
| `bank_b14_rr4` | 四流固定预算 bank：anchor 首位；按原始 rank 遍历流 `D4_r, sp_raw_r, sp_filled_r, sp_point_r`；与已保留候选数值相同者跳过并记录 `duplicate_of`；继续扫描直至保留 13 个 proposal 或流耗尽；合法 underfill 不补造、不按分数重排。无重复时槽位分配 **D4/raw/filled/point = 4/3/3/3** |
| `candidate_id` | 冻结标识 `pair_id|stream|r{rank}`；同时保存 `pose_hash`、`duplicate_of`、`retained_ids`、`underfill` |
| `f_raw` | `FixedSourceViewObjective` 在 `dense_source_grid × raw_target_field` 的分量（`normal_dot, edge_cd, edge_term, depth_corr, depth_term, normal_term, score, support_*`） |
| `f_fill` | 同源代码在 `dense_source_grid × filled_target_field` 的同一分量族 |
| `M_raw5` | 默认五通道公式：`3*z_d5 + 4*z_f_raw.nd + 2*z_f_raw.edge + 2*z_rot + 1*z_nn`（在**当前候选集合内**分别计算 zscore；先取子集再 zscore，不先全池 zscore 再切片） |
| `M_fill5` | 同权重五通道，将 FixedSourceView 目标场替换为 filled：`3*z_d5 + 4*z_f_fill.nd + 2*z_f_fill.edge + 2*z_rot + 1*z_nn` |
| `M_dual_avg` | **主跨表示对照（保持证据总权重）**：`0.5*M_raw5 + 0.5*M_fill5`；两者在同一候选子集内分别标准化后平均，不再重新标准化；满足 `f_fill==f_raw ⇒ M_dual_avg==M_raw5` |
| `M_dual` | 次要加权变体：`3*z_d5 + 4*z_raw.nd + 4*z_fill.nd + 2*z_raw.edge + 2*z_fill.edge + 2*z_rot + 1*z_nn`（fixed-field 权重总量 12 而非默认 6；仅作对照，不单独证明互补） |
| `M_raw_nd` / `M_fill_nd` | 单通道 normal_dot 对照（raw/fill，当前子集内 zscore） |
| `model` | 原候选 `T_s2t` 原样输出；无精修/无新增生成器/无训练 |

## 3. 诊断实现契约（新目录 `experiments/freereg_multirep/`，已复制 `pipeline/`）
1. **Phase 1（GT-free 选择阶段）**：workers 只接收净化推理字段 `image_file/cloud_file/target_cloud/scene`；从 `output/freereg_swapview/` 冻结 proposal 文件读取候选 T（anchor + D4 + 3 个 SP 表示），逐候选计算冻结连续证据：D5（`point_cache_2500+filled_target_field`）、`f_raw`、`f_fill`、rot（D1-A）、nn（`nn_abs`）；zscore 按候选集合内 population（ddof=0；std≤1e-12→全零）。无 GT/标签/阈值分类/训练/精修。所有候选必须有限 SE(3)；失败显式报错不静默缩池。保存候选 `candidate_id, stream, rank, pose_hash, duplicate_of`、`pool_unique_indices`、`bank_b14_rr4` 元数据（`retained_ids, retained_indices, slots_by_stream, duplicate_skipped, underfill`）及每对分项计时。
2. **Phase 2（GT-only 离线评估，所有选择完成并保存后才加载）**：读取 `output/freereg_d1d/allrep_candidate_metrics_7s.json`（offline GT evaluator：现有 `_cand_metrics`，`T_s2t`→`inv(T)` 对 `T_gt_c2i`，RMSE 用目标 `pcd_points`），按 `(pair_id, stream, rank, pose_hash)` 严格连接；缺项/错配/hash 不符即 abort。记录 `manifest_hash, proposal_hashes, evaluator_version/hash, pose_convention, metrics_cache_hash`。所有公式在 `current_bank14 / bank_b14_rr4 / pool_unique` 上预注册并全部报告，不调参。
3. **默认逐对复现**：逐对检查当前 bank 候选身份/`selected_pool_index`/`selected_source/rank`/archived T/五通道数值（与归档 `channels_all` 差≤1e-9）/argmax/选中候选 metrics（差≤1e-9）；完整 prefix ranks/roles 对照 `all_ranks/all_roles`；核对 `M_raw5` 在 `current_bank14` 上复现归档 summary 全字段（RR/RRE mean+median/RTE mean+median/bad rate+total/n_valid，容差 1e-9；精确值见上）。
4. **指标契约**：固定 2629 pair 与各 scene `N_s`；`RR_macro=mean_s(mean_i RR_i)`，`bad_pose_rate` 同理；`bad_pose_total` 为全局计数。RRE/RTE 每个 scene 内对所有有效位姿（含错误位姿）先 mean/median 再跨 scene 等权平均；无效输出保留固定分母：RR=0/bad=1/RRE=RTE=null，不参与 RRE/RTE；无有效位姿 scene 记录 None 并使 macro 为 None（不静默删 scene）；通过条件要求 n_valid_pairs 不减少（默认 2629/2629 有效）。pose-only 方法的 valid 以输出位姿有效判断（非 `<4` 对应），IR/FMR=null 并注明 `not_applicable_pose_only`。
5. **配对覆盖与选择报告**：对三候选集合分别报告 oracle RR1/RRE<5/RTE<.1/both5 scene-macro、count、pool 大小、selected RR、selection gap；相对 current bank 报告 added/lost/common/both_fail 覆盖与成员校验（原始身份用于默认复现；审计通过 `duplicate_of` 映射到全局代表身份并核验 T 数值一致，不要求原始 id 字面为子集）；对 raw→fill、raw→dual_avg、default→各集合/公式报告逐 scene repairs/regressions，并校验 `ΔRR_macro = mean_s((repairs_s - regressions_s)/N_s)`；全局净修复数/2629 仅作 pooled 增量，不作 macro。
6. **预注册通过条件（探索筛查）**：分别输出 `pool_unique_screen_pass` / `bank_b14_rr4_screen_pass`：`RR > 0.5165937284327083` 且 `RRE_mean <= 6.399527139830122` 且 `RTE_mean <= 0.19096631022938285` 且 n_valid_pairs≥2629 且无 invalid/scene 无有效位姿；同时逐项记录 median/bad/valid 与默认比较的 `other_metrics_nonworse`；若退化明确标记权衡，不写“其他指标不劣”。**探索性披露**：默认权重/通道/bank 规则与前轮 7S full 探索有关；本轮为运行前冻结的探索性诊断计划，7S full 结果属于探索性筛查而非独立确认；ScanNet/val322 另按预声明迁移复核。不删除不可执行条件（已删除“regressions 不失控”）。
7. **成本披露**：分列归档 anchor/D4/三个 SP 的生成耗时（仅引用不重计，缺失记 null）、raw/fill 表示构建、全池评分、14 槽 replay 评分（D5/rot/nn/fixedfield）、聚合；记录 CPU 核数/jobs/线程环境/缓存状态；明确并行 worker 组件计时不是端到端 FPS；不把 14 槽结果称为与默认等总计算预算。
8. **产物**：`build_allrep_metrics.py`（offline GT-only 指标缓存，17MB JSON，不进入选择）、`multirep_diag.py`、`test_multirep_units.py`；输出 `output/freereg_d1d/allrep_candidate_metrics_7s.json`、`multirep_evidence_7s.json`、`multirep_diagnosis_summary.json` 与 `.log`；图 `idea-stage/figures/multirep_evidence_flow.png`（脚本 `draw_multirep_evidence_flow.py`）；同步 `实验树.md`、`IDEA_REPORT.md` 代号映射/总档案入口与结果记录。评审：round1 session `01a297fe-ba2c-7723-883e-8dcb38e353c3` **ACCEPT WITH FIXES**；以上已按其 1–8 条最小修正修订；新实现已提交代码评审；round2 指出 RRE/RTE 列长度/文字/计时修正已补并加负例，待再次准入评审后运行 7S full 诊断。默认 `config/d1d_default.yaml` 冻结未改。


## 5. 执行结果（2026-12-21，已运行；7S full 2629 达标）
- 代码评审：round1 REJECT（C1/C2/M1-M5+MINOR）→ 修复；round2 REJECT（M3 列长度/措辞/计时/文档）→ `strict_join_check`+负例+文档；round3 ACCEPT WITH FIXES（无 blocking，收尾已修）。11/11 单测 PASS；`--limit 2` Phase-1 smoke 2 对/5.0s。
- 全量：Phase1 scoring+selection 956.52s（24 workers，共享 CPU），Phase2 5.70s；默认逐对复现 max diff 通道 0.0 / T 0.0 / 指标 ≤2.80e-12 / 汇总 ≤5.33e-14；无 provenance/join/replay 异常；JSON 严格。
- 结果：**`pool_unique × M_dual` RR .542424 > DA3 .516594；RRE_mean 6.298838 ≤ 6.399527；RTE_mean .169255 ≤ .190966；median/bad/valid 全部不劣于默认；screen_pass=True, other_metrics_nonworse=True**。`bank_b14_rr4 × M_dual` 亦达标（RR .518662, RRE 6.3893, RTE .17441）；主等权 M_dual_avg 未达标（.4872）。全部组合与 per-scene/paired/cost 见 `idea-stage/D1E_MULTIREP_RESULTS_20261221.md`；默认 `config/d1d_default.yaml` 未改，新候选配置 `config/d1d_multirep_v1.yaml`。
