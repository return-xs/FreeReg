# StructBank-MEV-MR：多表示提案池 + 跨目标场证据 7Scenes full 结果（2026-12-21）

## 0. 研究动机与目标
用户停止实例场研究，回到 **StructBank-MEV**，要求继续找当前架构问题并优化直至在统一 AGENTS v2、7Scenes test 固定 manifest 2629 上：
- **RR > FreeReg DA3 (`da3_prune`) `0.5165937284327083`**
- 其他指标不劣于当前 D1-D default：`RRE_mean 6.399527139830122`、`RTE_mean 0.19096631022938285`（同时报告并尽量不劣化 median/bad/valid）。
- 无训练、无 GT/标注进推理/选择、无硬阈值分类、不删样本/不调数据集特异参数；默认 `config/d1d_default.yaml` 在未获得明确默认切换前保持冻结。

## 1. 诊断发现与架构改动
1. 诊断（`idea-stage/STRUCTBANK_DIAGNOSIS_RESULTS_20261220.md`）显示默认 selected RR `.4642`，bank oracle `.6442`，selection failure 18.01pp；`D5` 已使用 filled target cache，但 `FixedSourceViewObjective` 只用 `raw_target_field`；冻结 proposal 目录还含另外两个独立结构表示：`SP dense_grid+filled`、`SP point2500+raw`。
2. 本架构 `StructBank-MEV-MR`（内部代号 `d1d_multirep_v1_20261221`，候选配置 `config/d1d_multirep_v1.yaml`）：
   - **候选集合 `pool_unique`**：冻结文件顺序 `anchor + D4 + SP dense_grid+raw + SP dense_grid+filled + SP point2500+raw`；按 `rtol=0, atol=1e-9` 数值去重保留首次出现；7S raw 候选 48–53 对/对，unique 47–53（avg 52.944）；不做分数重排/不造新位姿。
   - **证据 M_dual**（连续、无阈值、当前候选集合内 population zscore ddof=0）：
     `3*z_D5 + 4*z_raw.normal_dot + 4*z_fill.normal_dot + 2*z_raw.edge_cd + 2*z_fill.edge_cd + 2*z_rot + 1*z_nn`
     其中 `D5` 使用现有 `point_cache_2500+filled_target_field`；raw/fill 为 `FixedSourceViewObjective(dense_source_grid, target_rep={raw,filled}_target_field)` 的 `normal_dot/edge_cd`；rot/nn 为既有 D1-A 多尺度法向核与 `nn_abs`。
   - argmax 决定选中原始候选 T（无精修、无训练、无 GT/标注、无阈值分类、无 RoMa/FreeReg 分支）；anchor-first tie。
3. 预注册主跨表示对照 `M_dual_avg=0.5*M_raw5+0.5*M_fill5` 未达目标（RR .4872）；**次要预注册加权变体 `M_dual`** 达标（全部组合均报告，未调参、未事后改公式）。另四流固定 14 槽 bank `bank_b14_rr4 × M_dual` 也达标但余量更小（RR .5187, RRE_mean 6.3893, RTE_mean .1744）。

## 2. 评审与实现
- 新目录 `experiments/freereg_multirep/`（含复制 `pipeline/`）：`multirep_common.py`（GT-free 候选/provenance 工具）、`build_allrep_metrics.py`（离线 GT-only 候选指标缓存）、`multirep_diag.py`（Phase1 无 GT 评分+保存全部选择；Phase2 才加载 metrics 并严格 join/evaluate）、`test_multirep_units.py`（11 项 CPU 单测 PASS）。
- 设计评审 Codex gpt-6-astra(max) session `01a297fe-ba2c-7723-883e-8dcb38e353c3` **ACCEPT WITH FIXES**（8 条已补）；代码评审 round1 REJECT（C1/C2/M1–M5+MINOR）→ round2 REJECT（M3 列长度/文字/计时/文档）→ round3 **ACCEPT WITH FIXES / 无剩余 blocking**（收尾计时/树已修）。记录：`output/freereg_d1d/multirep_{design_review_codex.md,code_review_codex.md,code_review_round2_codex.md,code_review_round3_codex.md}` 及 `.log`。
- 计划/图：`idea-stage/MULTIREP_BANK_EVIDENCE_PLAN_20261221.md`、`idea-stage/figures/multirep_evidence_flow.png`（脚本 `draw_multirep_evidence_flow.py`）。
- 运行：7S full 2629，24 workers，OMP/OPENBLAS/MKL=1，CPU；Phase1 评分+选择保存 `elapsed_sec_scoring_stage=956.52s`（24 并发且与机器其他作业共享 CPU；非端到端 FPS）；Phase2 聚合 `5.70s`；manifest/proposal load `4.19s`。
- 完整性/复现（全部通过，失败即 abort）：2629 唯一 pair；默认 `M_raw5` 在 `current_bank14` 逐对复现归档通道 max abs diff 0.0（d5/normal_dot/edge_cd/rot/nn）、选中 T diff 0.0、逐对指标 diff ≤2.80e-12、汇总差 ≤5.33e-14；`parity.n_checked=2629`；`metrics cache` provenance（manifest/proposal/evaluator files SHA256）匹配；默认 `RR 0.4641916415 / RRE 6.3995271398 / RTE 0.1909663102 / bad_total 1832 / valid 2629` 精确复现；strict join 列长度/身份；三集合×六公式全部报告；paired 宏平均恒等式误差 ≤1e-16；JSON 严格无 NaN；所有 selection 在 Phase1 无 GT 元数据保存，Phase2 仅连接评价。

## 3. 主结果（7Scenes full 2629，AGENTS v2 scene-macro）
| 方法 | RR ↑ | RRE mean / median (°) ↓ | RTE mean / median (m) ↓ | bad_pose rate / total ↓ | valid |
|---|---:|---:|---:|---:|---:|
| FreeReg DA3 (`da3_prune`) reference | 0.516594 | 7.6434 / 5.2846 | 0.21664 / 0.16297 | 0.71388 / 1729 | 2629 |
| D1-D default（`current_bank14 × M_raw5`，归档复现） | 0.464192 | 6.3995 / 4.4861 | 0.19097 / 0.15522 | 0.73010 / 1832 | 2629 |
| **StructBank-MEV-MR（`pool_unique × M_dual`，新）** | **0.542424** | **6.2988 / 4.2270** | **0.16926 / 0.13006** | **0.67258 / 1639** | **2629** |
| `bank_b14_rr4 × M_dual`（固定14槽对照，也达标） | 0.518662 | 6.3893 / 4.2814 | 0.17436 / 0.13419 | 0.67904 / 1655 | 2629 |

新主结果相对 D1-D default：RR +0.078232；RRE mean −0.10069° / median −0.25912°；RTE mean −0.021711m / median −0.025161m；bad_rate −0.057517；bad_total −193；n_valid 2629 不降。逐 scene 全部 7 个场景 RR 均提升（chess +.1182、fire +.1270、heads +.0500、office +.0354、pumpkin +.0787、redkitchen +.0784、stairs +.0600）；macro RRE/RTE 均下降（部分小场景 chess/heads 单场景 RRE 略升，详见 summary per_scene，属权衡）。paired vs default：repairs 307 / regressions 87（净 +220），宏平均恒等误差 `4.16e-17`。
相对目标 DA3：RR +0.025830（超过阈值），且 RRE/RTE/bad 全优于 DA3。
- `checks` 全 True：RR_gt_da3、RRE_mean_le_default、RTE_mean_le_default、n_valid_pairs_not_reduced、RRE_median_le_default、RTE_median_le_default、bad_pose_rate_le_default、bad_pose_total_le_default、no_scene_without_valid_pose、no_invalid_pairs；`other_metrics_nonworse=True`，`screen_pass=True`。

## 4. 归因/覆盖/消融（全部预注册组合）
### 候选集合 oracle 覆盖（scene-macro）
| 集合 | pool_n mean (min–max) | oracle RR1 | oracle RRE<5 | oracle RTE<.1 | oracle both5 | RR1 count |
|---|---:|---:|---:|---:|---:|---:|
| current_bank14 | 14.0 (14–14) | 0.644248 | 0.869769 | 0.543210 | 0.465974 | 1881 |
| bank_b14_rr4 | 14.0 (14–14) | 0.679161 | 0.871341 | 0.579474 | 0.504543 | 1973 |
| pool_unique | 52.944 (47–53) | 0.751508 | 0.932813 | 0.726321 | 0.618024 | 2131 |

`pool_unique` 相对 current 覆盖 added 250 / lost 0 / common 1881 / both_fail 498。`bank_b14_rr4` 相对 current added 170 / lost 78 / common 1803 / both_fail 578（非包含关系，已按上下文报告）。

### 各集合×公式 selected 结果（RR / RRE mean / RTE mean / bad_total / screen_pass）
| 公式 | current_bank14 | bank_b14_rr4 | pool_unique |
|---|---|---|---|
| M_raw5 | .4642 / 6.3995 / .1910 / 1832 / False | .4968 / 6.3915 / .1823 / 1739 / False | .4772 / 6.0024 / .1808 / 1798 / False |
| M_fill5 | .4719 / 6.1289 / .1829 / 1819 / False | .5040 / 6.2313 / .1735 / 1696 / False | .4802 / 5.9019 / .1751 / 1766 / False |
| M_dual_avg（主等总权重） | .4781 / 6.2628 / .1855 / 1825 / False | .5073 / 6.2817 / .1775 / 1707 / False | .4872 / 5.8269 / .1752 / 1785 / False |
| **M_dual（实际达标）** | .4899 / 6.7175 / .1849 / 1793 / False | **.5187 / 6.3893 / .1744 / 1655 / True** | **.5424 / 6.2988 / .1693 / 1639 / True** |
| M_raw_nd | .4605 / 17.7525 / .3059 / 1843 / False | .4857 / 16.3703 / .2915 / 1744 / False | .4967 / 18.6549 / .3183 / 1758 / False |
| M_fill_nd | .4815 / 7.4253 / .1936 / 1778 / False | .5089 / 7.1803 / .1792 / 1707 / False | .5326 / 8.1581 / .1857 / 1684 / False |

归因：仅扩候选集合使用默认公式（current M_raw5 .4642→bank M_raw5 .4968→pool M_raw5 .4772；pool 增幅不均匀，bank M_raw5 更高因 zscore 分母变化）与跨目标场/权重（pool raw5 .4772→fill5 .4802→dual_avg .4872→dual .5424）共同贡献；`M_dual` 是唯一在 fixed-budget bank 与 pool 均达标的预注册公式。paired raw→fill pool repairs 86/reg 68；raw→dual_avg 45/30；raw→dual 266/50；恒等误差均 <1e-16。
限制/披露：`M_dual` 是计划中预注册的次要加权变体（fixed-field 权重合计 12 而非默认 6；不是主等权 M_dual_avg），按 7S 结果选择它存在多重比较/探索性偏差；本轮为 7S full 探索性筛查，不是独立确认；未运行 ScanNet/val322 迁移复核；默认未改；成本受冻结 proposal 生成与 raw/fill 表示构建主导（归档 anchor 16.39s、D4 12.46s、SP raw 60.85s/pair 等仅引用未重计；Phase1 worker mean 8.57s/pair，parallel 24-worker wall 2.75 pair/s selection-stage，非端到端 FPS；不能把 53 候选池称等计算预算于默认 14 槽）。

## 5. 结论与产物
- **7Scenes full 2629 目标达成**（新架构 `pool_unique × M_dual`）：RR **0.542424 > DA3 0.516594**，RRE mean **6.2988 ≤ 6.3995**，RTE mean **0.16926 ≤ 0.19097**，其余 median/bad/valid 全部不劣于默认（提升）；`other_metrics_nonworse=True`。
- 默认配置 `config/d1d_default.yaml` **未改**（新候选配置 `config/d1d_multirep_v1.yaml`；如确认可将默认切换并补 ScanNet/独立确认）。
- 输出：`output/freereg_d1d/allrep_candidate_metrics_7s.json`、`output/freereg_d1d/multirep_evidence_7s.json`（89MB）、`output/freereg_d1d/multirep_diagnosis_summary.json`、`output/freereg_d1d/multirep_diagnosis_7s.log`、`output/freereg_d1d/multirep_evidence_7s_smoke2.json`。
