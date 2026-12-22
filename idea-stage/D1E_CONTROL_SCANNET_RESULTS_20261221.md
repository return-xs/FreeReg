# StructBank-MEV-MR 后续：M_raw5_geomx2 归因对照 + ScanNet full 551 评测结果（2026-12-21）

## 0. 研究动机与目标
7Scenes full 2629 上新架构 `StructBank-MEV-MR = pool_unique × M_dual` 已达到用户目标：RR **0.542423629 > FreeReg DA3 0.516593728**，RRE mean **6.298839 ≤ D1-D default 6.399527**，RTE mean **0.169255 ≤ 0.190966**，median/bad/valid 全不劣于默认。但上一轮主等权跨表示对照 `M_dual_avg` 仅 RR .4872，达标的是预注册次要加权变体 `M_dual`（FixedSourceView 几何总权重 12，raw/fill 各 6）。用户要求：
1. 做 **`M_raw5_geomx2 = 3zD5 + 8z_raw.normal_dot + 4z_raw.edge_cd + 2z_rot + 1z_nn`** 对照（FixedSourceView 几何总权重同为 12，但全部来自 raw），判断 `M_dual` 的收益是否只是几何权重×2；
2. **评测 ScanNet full 551**（统一 AGENTS v2 固定 manifest/分母），完整报告 7 公式×3 集合与 D1-D default / FreeReg DA3 / FreeReg raw。
全程 training-free；无 GT 进入选择/评分；无硬阈值分类；不删样本/不调数据集特异参数；默认 `config/d1d_default.yaml` 保持不变。

## 1. 实现、评审与隔离
- 实验目录 `experiments/freereg_multirep/`：`multirep_common.py`（数据集配置/白名单推理 manifest/唯一 pair_id 校验）、`build_inference_manifests.py`（离线从 GT manifest 投影仅 `pair_id,scene,image_file,cloud_file,target_cloud,intrinsics` 的白名单 manifest，无 GT pose 字段）、`build_allrep_metrics.py`（GT-only 离线候选指标缓存，不进选择）、`multirep_diag.py`（Phase1 无 GT 抽取/评分/保存全部选择 → 屏障后才读 GT metrics）、`test_multirep_units.py`（19 项单测 PASS）。
- 评审：设计 Codex gpt-6-astra(max) session `01a298a2-24d8-73c0-bbba-c450ea293437` **ACCEPT WITH FIXES**；代码 round1 session `01a298aa-e882-76c2-b364-f9a2ca8f8dc6` **REJECT**（reuse 默认覆盖原证据、旧 6×3 完整性可绕过、Phase1 加载 GT manifest、重复 pair_id 被吞、无效位姿 schema 过严、pose_hash 唯一性误判、差值不全、逐 pair 计时累计）→ 全部修复；round2 session `01a298b5-ea96-7e30-a758-3e62a10de763` **ACCEPT WITH FIXES**（仅 MINOR：计划 sp_filled 候选数下限应为 11，已修；无剩余 CRITICAL/MAJOR）。记录 `output/freereg_d1d/multirep_control_scannet_{design,code_review,code_review_round2}_codex.md` 及日志。
- GT 隔离：Phase1 与 7S reuse 只读白名单推理 manifest；完整 GT manifest/full/compare/metrics 只在全部选择写入 evidence JSON 后于 Phase2 加载；Phase1 记录白名单与源 manifest SHA256 供 Phase2 核对；提案传入选择器前只保留身份与 `T`。
- 7S control 使用 `--reuse-evidence output/freereg_d1d/multirep_evidence_7s.json`：校验 2629 pair、冻结提案身份/顺序、三集合索引、旧 6 公式×3 集合选择不变（全部逐项相等），从已保存 GT-free 通道在集合内重新 population zscore (ddof=0) 计算 7 公式 argmax，写入 `output/freereg_d1d/multirep_evidence_7s_control.json` 后才进入 Phase2。旧 6×3 全部指标与旧归档 summary **max diff = 0**；默认 `current_bank14 × M_raw5` 逐对复现：通道/T max diff 0、指标 max diff `2.80e-12`、汇总 `≤5.33e-14`。
- ScanNet full 551：白名单 manifest 551（31 scene），冻结提案 anchor+D4(13)+SP raw(12–13)/filled(11–13)/point(12–13)；`pool_unique` 去重后 50–53（mean 52.942）；默认 parity：通道/T diff 0、指标 max diff `2.88e-12`，`current_bank14 × M_raw5` 复现归档 default RR .707939268 / RRE 4.678130 / RTE .142233 等所有 8 指标。
- Metrics provenance：两份 GT-only 缓存因 `multirep_common.py` 修改后重建，manifest/proposal/5 个 evaluator 文件 SHA256 与 expected provenance 全部匹配；JSON 严格 `allow_nan=False`；strict join/列长度/duplicate_of membership/paired 恒等式/无效位姿分母处理全部通过（0 invalid）。

## 2. 7Scenes full 2629 结果与四格归因（control refresh）
- 四格（FixedSourceView 几何总权重 6/12 × raw/split），主集合 `pool_unique`：
  | 几何总权重 | 仅 raw | raw/fill 各半 |
  |---|---|---|
  | 6 | `M_raw5`: RR .477217 / RRE 6.002418 / RTE .180763 / bad 1798 | `M_dual_avg`: RR .487151 / RRE 5.826886 / RTE .175239 / bad 1785 |
  | 12 | `M_raw5_geomx2`: RR .528249 / RRE 7.660692 / RTE .188736 / bad 1679 | **`M_dual`: RR .542424 / RRE 6.298839 / RTE .169255 / bad 1639** |
- 主归因比较（同集合、同标准化、同顺序、同 tie-break）：`M_dual` vs `M_raw5_geomx2`：
  - RR **+0.014174**（paired repairs 91 / regressions 49；7 个 scene 净 ΔRR 均 ≥0：chess +.0461、fire +.0218、heads 0、office +.0079、pumpkin +.0164、redkitchen +.0070、stairs 0）；
  - RRE mean **−1.361853°**（7.6607→6.2988）、RTE mean **−0.019481 m**（.1887→.1693）、bad_total **−40**（1679→1639），valid 2629 不变。
- 其他边：`M_raw5→M_raw5_geomx2` RR +.051032 (230/56) 但 RRE mean +1.658275°；`M_dual_avg→M_dual` RR +.055272 (250/49)、RRE +.471953°、RTE −.005983、bad −146；`M_raw5→M_dual_avg` RR +.009934 (45/30)、RRE −.175532°。
- `M_raw5_geomx2` 在全三集合均 **screen_pass=False**（`pool_unique` RRE mean 7.6607 > default 6.3995；`bank_b14_rr4` 8.9334；`current_bank14` 8.6420）且 nonworse=False；它虽 RR .528249 > DA3 .516594，但误差不满足不劣于默认。`M_dual` 仍是唯一在 pool_unique 与 bank_b14_rr4 均达标的预注册公式。
- 覆盖：`pool_unique` oracle RR1 .751508 / RRE<5 .932813 / RTE<.1 .726321 / both .618024 vs current .644248/.869769/.543210/.465974；coverage vs current added 250/lost 0/common 1881/both_fail 498；pool_n 47–53（mean 52.944）。
- 7S primary `M_dual` vs default paired repairs/regressions 307/87；7 场景 RR 全部提升；per-scene RRE 5 场景改善、2 场景略升（chess 4.8652→4.9495，heads 7.7378→10.1748），RTE 6 场景改善、heads 略升（.1485→.1547），已如实列入表。
- 对 7S 解释（严格限定）：在同为几何总权重 12 下，filled 替换方案 `M_dual` 相对 raw 权重×2 的 `M_raw5_geomx2` 在 RR 与全部误差/bad 指标上均更好；这说明该 FixedSourceView 证据配比下，filled 目标场相对单纯 raw 加权提供了额外净收益。但不能称统计显著，也不能断言收益“一定来自互补”或证明双向协同；D5 与候选池本身仍含 filled，系数总量相同不等于组合方差相同，且可能出现不同 pair 收益/损失抵消。7S full 为探索性诊断，非独立盲确认。

## 3. ScanNet full 551 结果（预声明迁移诊断）
- 主报告对象 `pool_unique × M_dual`：**RR .732451 / RRE mean 4.605133 (median 2.456057) / RTE mean .129975 (median .097330) / bad rate .399161 / bad_total 224 / valid 551**。
- 相对参考（完整差值）：
  - vs D1-D default：RR **+0.024512**；RRE mean **−0.072996°** (median −0.123106)；RTE mean **−0.012258 m** (median −0.007392)；bad_total **−29** (253→224)；valid 551 不变。
  - vs FreeReg DA3：RR **+0.110664**；RRE mean **−0.249743°** (median −1.014780)；RTE mean **−0.051526 m** (median −0.036048)；bad_total **−106** (330→224)。
  - vs FreeReg raw：RR **+0.207811**；RRE mean **−1.988556°** (median −1.922346)；RTE mean **−0.107343 m** (median −0.075175)；bad_total **−133** (357→224)。
  - `checks` 全 True：RR_gt_da3, RRE_mean_le_default, RTE_mean_le_default, n_valid_pairs_not_reduced, RRE_median_le_default, RTE_median_le_default, bad_pose_rate_le_default, bad_pose_total_le_default, no_scene_without_valid_pose, no_invalid_pairs；`screen_pass=True, other_metrics_nonworse=True`。该“辅助比较条件”全部满足，但它是预注册辅助比较，不是用户评测请求的门槛；不因任一公式未过而判评测失败。
- 全部 7×3 已报告（见下表与 JSON）：ScanNet 上 `pool_unique × M_raw5` RR .744575、`M_raw5_geomx2` RR .740977 均高于 `M_dual`，但 RRE mean 5.0672 / 5.0481 均 > default 4.6781，screen_pass=False/nonworse=False；`M_fill5` screen_pass=True 但 RRE median 2.6560 > default 2.5792 导致 nonworse=False；`M_dual_avg` screen/nonworse=True (RR .729637)；`bank_b14_rr4 × M_dual` RR .712775 / RRE 3.860055 / RTE .134221 / bad 242 (screen/nonworse=True)；`current_bank14 × M_dual` RR .719837 / RRE 3.747959 / RTE .130540 / bad 244 (screen/nonworse=True)。
- 四格 ScanNet（pool_unique）：`M_dual` vs `M_raw5_geomx2` → RR **−0.008525**（repairs 9/regressions 14），RRE mean **−0.442975°**，RTE mean **−0.006342 m**，bad_total **−4**；即 ScanNet 上 raw 权重×2 的 RR 略高于 dual，但 dual 的误差与 bad 更好。`M_raw5→geomx2` RR −.003599 (9/9)、RRE −.019136；`M_dual_avg→M_dual` RR +.002814 (14/11)、RRE −.037699、RTE −.002365、bad −7；`M_raw5→M_dual_avg` RR −.014938 (6/14)、RRE −.424412。
- 覆盖：ScanNet `pool_unique` oracle RR1 .885571 / RRE<5 .987730 / RTE<.1 .856054 / both .832361，vs current .828979/.956608/.775599/.761506；coverage added 29/lost 0/common 467/both_fail 55；`bank_b14_rr4` vs current added 7/lost 16。pool_unique 50–53（mean 52.942）。
- 逐场景：31 场景中，primary `M_dual` vs default RR 改善 12 / 持平 13 / 下降 6；RRE mean 改善 21 / 持平 1 / 下降 9；RTE mean 改善 23 / 持平 1 / 下降 7（具体 31 行见下表）；场景间有 tradeoff（如 scene0457_01 RRE 变差、scene0569_00 RR 下降），不隐藏。

## 4. 跨数据集解释、限制与披露
- **对用户对照问题的直接回答**：7S 上 `M_dual` 相对同几何总权重 12 的 `M_raw5_geomx2` RR +.014174 且 RRE/RTE/bad 全面更好；但 ScanNet 上 RR 方向相反（−.008525），尽管 RRE/RTE/bad 仍更好（−.443°/ −.00634m / −4 bad）。因此“filled 目标场带来额外 RR 净收益”在 7S 成立、在 ScanNet RR 上未复现；两数据集一致的是 dual 的误差/坏位姿更优，且两公式均超过 DA3 RR（ScanNet: .732451/.740977 > .621788；7S: .542424/.528249 > .516594）。
- **限制/披露**：`M_dual` 原为预注册次要加权变体，经 7S 结果被选为主架构；本轮 7S full 与 ScanNet full 属探索性/迁移诊断，非独立盲确认；多重比较未做显著性检验；ScanNet 与 7S 的候选/场景分布不同；`pool_unique` 50–53 候选/对相对 default 14 槽不是等计算预算；未对 ScanNet 调参/改公式/删样本；候选池与 D5 仍含 filled 目标表示，归因只限 FixedSourceView 证据配比。
- **成本/吞吐**：7S control 复用验证+重选（2629 对）wall **61.56s**（其中验证占主导；逐 pair refresh 计时 mean 1.74ms，仅公式 argmax/选择刷新，**不是 Phase1 全量评分，不是端到端 FPS**）；7S Phase2 聚合 6.99s；manifest/proposal load 5.32s。ScanNet full Phase1（551 对，24 CPU workers，已缓存输入/结构场，无 GT）wall **194.42s**，mean per-pair worker total **7.972s** (median 7.891, min 2.972, max 12.563)，Phase2 1.62s，manifest/proposal load 0.77s；selection-stage 约 2.83 pair/s（并行，非端到端 FPS；含缓存读取/证据计算，不含冻结 proposal 生成/模型端到端；归档 proposal generation 未重计）。7S 旧 Phase1 full 956.52s 与本轮 ScanNet 194.4s 的 wall 差异包含机器负载/数量，不能解读为架构加速；端到端 FPS 本轮未测。
- **产物/哈希**：默认 `config/d1d_default.yaml` 未改，SHA256 `52a362175df175cf0d173d20b7a13fb30e7e694a60a74b7b39c804ddf2b16145`；候选配置 `config/d1d_multirep_v1.yaml`（default:false）。输出：`output/freereg_d1d/inference_manifest_{7s,scannet}.json`、`output/freereg_d1d/allrep_candidate_metrics_{7s,scannet}.json`、`output/freereg_d1d/multirep_evidence_7s_control.json`、`output/freereg_d1d/multirep_diagnosis_summary_7s_control.json`、`output/freereg_d1d/multirep_evidence_scannet.json`、`output/freereg_d1d/multirep_diagnosis_summary_scannet.json`、日志 `multirep_control_7s.log`/`multirep_diagnosis_scannet.log`，及单测/评审记录。证据/日志/SHA provenance 在 summary meta 中完整保存。

## 5. 完整表格（绝对指标、paired、覆盖、per-scene）

### References — 7Scenes full 2629（control refresh）
| reference | branch/source | RR | RRE mean/med | RTE mean/med | bad rate/total | valid |
|---|---|---:|---:|---:|---:|---:|
| default | new_bank_multiev | 0.464191642 | 6.399527 / 4.486136 | 0.190966 / 0.155222 | 0.730097 / 1832 | 2629 |
| da3 | da3_prune | 0.516593728 | 7.643393 / 5.284638 | 0.216643 / 0.162972 | 0.713876 / 1729 | 2629 |
| raw | freereg_raw_reference | 0.397844701 | 10.659835 / 7.114687 | 0.284463 / 0.199202 | 0.772193 / 1839 | 2629 |

### All 7 formulas × 3 sets — 7Scenes full 2629（control refresh）
| set | formula | RR | RRE mean / med | RTE mean / med | bad rate / total | valid | screen | nonworse |
|---|---|---:|---:|---:|---:|---:|---|---|
| current_bank14 | M_raw5 | 0.464191642 | 6.399527 / 4.486136 | 0.190966 / 0.155222 | 0.730097 / 1832 | 2629 | False | True |
| current_bank14 | M_fill5 | 0.471882155 | 6.128889 / 4.383440 | 0.182904 / 0.143941 | 0.729224 / 1819 | 2629 | False | True |
| current_bank14 | M_dual_avg | 0.478078764 | 6.262847 / 4.442128 | 0.185517 / 0.151778 | 0.730678 / 1825 | 2629 | False | False |
| current_bank14 | M_dual | 0.489908315 | 6.717536 / 4.557348 | 0.184894 / 0.145513 | 0.727295 / 1793 | 2629 | False | False |
| current_bank14 | M_raw5_geomx2 | 0.476408401 | 8.641952 / 4.649153 | 0.206769 / 0.153158 | 0.726856 / 1813 | 2629 | False | False |
| current_bank14 | M_raw_nd | 0.460468893 | 17.752516 / 11.051013 | 0.305907 / 0.226721 | 0.739167 / 1843 | 2629 | False | False |
| current_bank14 | M_fill_nd | 0.481462714 | 7.425258 / 4.754950 | 0.193630 / 0.147316 | 0.721744 / 1778 | 2629 | False | False |
| bank_b14_rr4 | M_raw5 | 0.496837047 | 6.391453 / 4.316744 | 0.182284 / 0.145017 | 0.707206 / 1739 | 2629 | False | True |
| bank_b14_rr4 | M_fill5 | 0.504025324 | 6.231334 / 4.273766 | 0.173549 / 0.135094 | 0.687428 / 1696 | 2629 | False | True |
| bank_b14_rr4 | M_dual_avg | 0.507337689 | 6.281666 / 4.198436 | 0.177496 / 0.138156 | 0.694876 / 1707 | 2629 | False | True |
| bank_b14_rr4 | M_dual | 0.518661714 | 6.389296 / 4.281351 | 0.174412 / 0.134163 | 0.678958 / 1655 | 2629 | True | True |
| bank_b14_rr4 | M_raw5_geomx2 | 0.501326972 | 8.933365 / 4.600109 | 0.210179 / 0.143748 | 0.701433 / 1703 | 2629 | False | False |
| bank_b14_rr4 | M_raw_nd | 0.485672371 | 16.370268 / 5.736915 | 0.291451 / 0.168776 | 0.713994 / 1744 | 2629 | False | False |
| bank_b14_rr4 | M_fill_nd | 0.508874981 | 7.180334 / 4.640686 | 0.179166 / 0.135457 | 0.694131 / 1707 | 2629 | False | False |
| pool_unique | M_raw5 | 0.477216999 | 6.002418 / 4.236453 | 0.180763 / 0.145939 | 0.717376 / 1798 | 2629 | False | True |
| pool_unique | M_fill5 | 0.480249091 | 5.901949 / 4.255697 | 0.175051 / 0.138592 | 0.709825 / 1766 | 2629 | False | True |
| pool_unique | M_dual_avg | 0.487151332 | 5.826886 / 4.248383 | 0.175239 / 0.142292 | 0.714145 / 1785 | 2629 | False | True |
| pool_unique | M_dual | 0.542423629 | 6.298839 / 4.227014 | 0.169255 / 0.130061 | 0.672580 / 1639 | 2629 | True | True |
| pool_unique | M_raw5_geomx2 | 0.528249357 | 7.660692 / 4.332689 | 0.188736 / 0.136272 | 0.684927 / 1679 | 2629 | False | False |
| pool_unique | M_raw_nd | 0.496740047 | 18.654909 / 7.662768 | 0.318269 / 0.210582 | 0.713810 / 1758 | 2629 | False | False |
| pool_unique | M_fill_nd | 0.532649405 | 8.158098 / 4.524328 | 0.185697 / 0.134195 | 0.682414 / 1684 | 2629 | False | False |

### Four-cell paired (pool_unique) — 7Scenes full 2629（control refresh）
| comparison | repairs | regressions | ΔRR macro | ΔRRE mean | ΔRTE mean | Δbad total | Δvalid |
|---|---:|---:|---:|---:|---:|---:|---:|
| _paired_raw5_to_geomx2 | 230 | 56 | 0.051032357 | 1.658275 | 0.007974 | -119 | 0 |
| _paired_dualavg_to_dual | 250 | 49 | 0.055272298 | 0.471953 | -0.005983 | -146 | 0 |
| _paired_geomx2_to_dual | 91 | 49 | 0.014174273 | -1.361853 | -0.019481 | -40 | 0 |
| _paired_raw_to_dual_avg | 45 | 30 | 0.009934332 | -0.175532 | -0.005524 | -13 | 0 |
| _paired_raw_to_dual | 266 | 50 | 0.065206630 | 0.296421 | -0.011507 | -159 | 0 |
| _paired_raw_to_fill | 86 | 68 | 0.003032091 | -0.100469 | -0.005711 | -32 | 0 |

### Four-cell absolute pool_unique — 7Scenes full 2629（control refresh）
| formula | RR | RRE mean/med | RTE mean/med | bad rate/total | valid |
|---|---:|---:|---:|---:|---:|
| M_raw5 | 0.477216999 | 6.002418 / 4.236453 | 0.180763 / 0.145939 | 0.717376 / 1798 | 2629 |
| M_dual_avg | 0.487151332 | 5.826886 / 4.248383 | 0.175239 / 0.142292 | 0.714145 / 1785 | 2629 |
| M_raw5_geomx2 | 0.528249357 | 7.660692 / 4.332689 | 0.188736 / 0.136272 | 0.684927 / 1679 | 2629 |
| M_dual | 0.542423629 | 6.298839 / 4.227014 | 0.169255 / 0.130061 | 0.672580 / 1639 | 2629 |

### Primary M_dual pool_unique deltas — 7Scenes full 2629（control refresh）
vs_default: RR +0.078232, RRE_mean -0.100688, RRE_median -0.259122, RTE_mean -0.021711, RTE_median -0.025161, bad_pose_rate -0.057517, bad_pose_total -193.000000, n_valid_pairs +0.000000
vs_da3: RR +0.025830, RRE_mean -1.344554, RRE_median -1.057624, RTE_mean -0.047388, RTE_median -0.032912, bad_pose_rate -0.041296, bad_pose_total -90.000000, n_valid_pairs +0.000000
vs_raw: RR +0.144579, RRE_mean -4.360996, RRE_median -2.887673, RTE_mean -0.115208, RTE_median -0.069141, bad_pose_rate -0.099613, bad_pose_total -200.000000, n_valid_pairs +0.000000
paired vs default: 307 / 87
coverage current_bank14 {'oracle_RR1_scene_macro': 0.6442477037091, 'oracle_RRE_lt5_scene_macro': 0.8697689902657894, 'oracle_RTE_lt01_scene_macro': 0.5432101388868673, 'oracle_both5_scene_macro': 0.4659739890582486, 'oracle_RR1_count': 1881, 'mean_pool_n': 14.0, 'min_pool_n': 14, 'max_pool_n': 14} cov {'added': 0, 'lost': 0, 'common': 1881, 'both_fail': 748}
coverage bank_b14_rr4 {'oracle_RR1_scene_macro': 0.6791614935398097, 'oracle_RRE_lt5_scene_macro': 0.8713405168132745, 'oracle_RTE_lt01_scene_macro': 0.5794737840331496, 'oracle_both5_scene_macro': 0.5045428861414367, 'oracle_RR1_count': 1973, 'mean_pool_n': 14.0, 'min_pool_n': 14, 'max_pool_n': 14} cov {'added': 170, 'lost': 78, 'common': 1803, 'both_fail': 578}
coverage pool_unique {'oracle_RR1_scene_macro': 0.7515082852876599, 'oracle_RRE_lt5_scene_macro': 0.9328129179716628, 'oracle_RTE_lt01_scene_macro': 0.7263207204017477, 'oracle_both5_scene_macro': 0.61802430577966, 'oracle_RR1_count': 2131, 'mean_pool_n': 52.94370483073412, 'min_pool_n': 47, 'max_pool_n': 53} cov {'added': 250, 'lost': 0, 'common': 1881, 'both_fail': 498}

### Primary M_dual per-scene vs default — 7Scenes full 2629（control refresh）
| scene | n | RR default | RR M_dual | ΔRR | RRE mean default | RRE mean M_dual | RTE mean default | RTE mean M_dual |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| chess | 347 | 0.518732 | 0.636888 | +0.118156 | 4.8652 | 4.9495 | 0.1504 | 0.1192 |
| fire | 504 | 0.416667 | 0.543651 | +0.126984 | 11.7809 | 11.5296 | 0.2647 | 0.2181 |
| heads | 60 | 0.266667 | 0.316667 | +0.050000 | 7.7378 | 10.1748 | 0.1485 | 0.1547 |
| office | 508 | 0.765748 | 0.801181 | +0.035433 | 5.3500 | 4.3739 | 0.1417 | 0.1285 |
| pumpkin | 305 | 0.606557 | 0.685246 | +0.078689 | 4.4536 | 3.5516 | 0.1576 | 0.1475 |
| redkitchen | 855 | 0.454971 | 0.533333 | +0.078363 | 5.1613 | 4.6564 | 0.2040 | 0.1716 |
| stairs | 50 | 0.220000 | 0.280000 | +0.060000 | 5.4479 | 4.8561 | 0.2699 | 0.2452 |

### References — ScanNet full 551
| reference | branch/source | RR | RRE mean/med | RTE mean/med | bad rate/total | valid |
|---|---|---:|---:|---:|---:|---:|
| default | new_bank_multiev | 0.707939268 | 4.678130 / 2.579163 | 0.142233 / 0.104722 | 0.447170 / 253 | 551 |
| da3 | da3_prune | 0.621787591 | 4.854876 / 3.470836 | 0.181501 / 0.133377 | 0.572443 / 330 | 551 |
| raw | freereg_raw_reference | 0.524640047 | 6.593689 / 4.378403 | 0.237318 / 0.172505 | 0.638985 / 357 | 551 |

### All 7 formulas × 3 sets — ScanNet full 551
| set | formula | RR | RRE mean / med | RTE mean / med | bad rate / total | valid | screen | nonworse |
|---|---|---:|---:|---:|---:|---:|---|---|
| current_bank14 | M_raw5 | 0.707939268 | 4.678130 / 2.579163 | 0.142233 / 0.104722 | 0.447170 / 253 | 551 | True | True |
| current_bank14 | M_fill5 | 0.692683362 | 4.117213 / 2.656797 | 0.135457 / 0.102564 | 0.453017 / 258 | 551 | True | False |
| current_bank14 | M_dual_avg | 0.705357639 | 4.071885 / 2.578537 | 0.135421 / 0.102834 | 0.434439 / 248 | 551 | True | True |
| current_bank14 | M_dual | 0.719836626 | 3.747959 / 2.544136 | 0.130540 / 0.101800 | 0.431427 / 244 | 551 | True | True |
| current_bank14 | M_raw5_geomx2 | 0.713522123 | 4.804755 / 2.555188 | 0.143267 / 0.105976 | 0.449193 / 255 | 551 | False | False |
| current_bank14 | M_raw_nd | 0.703096504 | 5.022323 / 2.730945 | 0.151517 / 0.113062 | 0.461590 / 262 | 551 | False | False |
| current_bank14 | M_fill_nd | 0.707813242 | 4.093304 / 2.555847 | 0.139774 / 0.103399 | 0.416033 / 230 | 551 | True | True |
| bank_b14_rr4 | M_raw5 | 0.719436696 | 4.708714 / 2.402591 | 0.144059 / 0.102877 | 0.427242 / 243 | 551 | False | False |
| bank_b14_rr4 | M_fill5 | 0.705072063 | 3.984800 / 2.524315 | 0.136538 / 0.103239 | 0.433966 / 244 | 551 | True | True |
| bank_b14_rr4 | M_dual_avg | 0.709063008 | 4.087071 / 2.554391 | 0.136084 / 0.102049 | 0.426142 / 240 | 551 | True | True |
| bank_b14_rr4 | M_dual | 0.712775053 | 3.860055 / 2.448630 | 0.134221 / 0.100954 | 0.427143 / 242 | 551 | True | True |
| bank_b14_rr4 | M_raw5_geomx2 | 0.703518753 | 4.961432 / 2.386881 | 0.145177 / 0.099376 | 0.438436 / 242 | 551 | False | False |
| bank_b14_rr4 | M_raw_nd | 0.712697107 | 6.180852 / 2.635116 | 0.162351 / 0.106944 | 0.452577 / 256 | 551 | False | False |
| bank_b14_rr4 | M_fill_nd | 0.704237079 | 4.594631 / 2.566292 | 0.150763 / 0.099294 | 0.423760 / 239 | 551 | False | False |
| pool_unique | M_raw5 | 0.744575249 | 5.067245 / 2.562358 | 0.138141 / 0.100806 | 0.418976 / 238 | 551 | False | False |
| pool_unique | M_fill5 | 0.714016101 | 4.614041 / 2.655991 | 0.135547 / 0.101880 | 0.410304 / 233 | 551 | True | False |
| pool_unique | M_dual_avg | 0.729637428 | 4.642832 / 2.575346 | 0.132340 / 0.100329 | 0.403790 / 231 | 551 | True | True |
| pool_unique | M_dual | 0.732451498 | 4.605133 / 2.456057 | 0.129975 / 0.097330 | 0.399161 / 224 | 551 | True | True |
| pool_unique | M_raw5_geomx2 | 0.740976543 | 5.048108 / 2.462621 | 0.136316 / 0.098013 | 0.404882 / 228 | 551 | False | False |
| pool_unique | M_raw_nd | 0.722372962 | 5.952562 / 2.545021 | 0.149829 / 0.102850 | 0.434276 / 244 | 551 | False | False |
| pool_unique | M_fill_nd | 0.704485604 | 5.412874 / 2.485606 | 0.151291 / 0.099284 | 0.414414 / 226 | 551 | False | False |

### Four-cell paired (pool_unique) — ScanNet full 551
| comparison | repairs | regressions | ΔRR macro | ΔRRE mean | ΔRTE mean | Δbad total | Δvalid |
|---|---:|---:|---:|---:|---:|---:|---:|
| _paired_raw5_to_geomx2 | 9 | 9 | -0.003598706 | -0.019136 | -0.001825 | -10 | 0 |
| _paired_dualavg_to_dual | 14 | 11 | 0.002814070 | -0.037699 | -0.002365 | -7 | 0 |
| _paired_geomx2_to_dual | 9 | 14 | -0.008525045 | -0.442975 | -0.006342 | -4 | 0 |
| _paired_raw_to_dual_avg | 6 | 14 | -0.014937822 | -0.424412 | -0.005801 | -7 | 0 |
| _paired_raw_to_dual | 11 | 16 | -0.012123752 | -0.462111 | -0.008166 | -14 | 0 |
| _paired_raw_to_fill | 13 | 30 | -0.030559149 | -0.453204 | -0.002594 | -5 | 0 |

### Four-cell absolute pool_unique — ScanNet full 551
| formula | RR | RRE mean/med | RTE mean/med | bad rate/total | valid |
|---|---:|---:|---:|---:|---:|
| M_raw5 | 0.744575249 | 5.067245 / 2.562358 | 0.138141 / 0.100806 | 0.418976 / 238 | 551 |
| M_dual_avg | 0.729637428 | 4.642832 / 2.575346 | 0.132340 / 0.100329 | 0.403790 / 231 | 551 |
| M_raw5_geomx2 | 0.740976543 | 5.048108 / 2.462621 | 0.136316 / 0.098013 | 0.404882 / 228 | 551 |
| M_dual | 0.732451498 | 4.605133 / 2.456057 | 0.129975 / 0.097330 | 0.399161 / 224 | 551 |

### Primary M_dual pool_unique deltas — ScanNet full 551
vs_default: RR +0.024512, RRE_mean -0.072996, RRE_median -0.123106, RTE_mean -0.012258, RTE_median -0.007392, bad_pose_rate -0.048009, bad_pose_total -29.000000, n_valid_pairs +0.000000
vs_da3: RR +0.110664, RRE_mean -0.249743, RRE_median -1.014780, RTE_mean -0.051526, RTE_median -0.036048, bad_pose_rate -0.173282, bad_pose_total -106.000000, n_valid_pairs +0.000000
vs_raw: RR +0.207811, RRE_mean -1.988556, RRE_median -1.922346, RTE_mean -0.107343, RTE_median -0.075175, bad_pose_rate -0.239825, bad_pose_total -133.000000, n_valid_pairs +0.000000
paired vs default: 28 / 14
coverage current_bank14 {'oracle_RR1_scene_macro': 0.8289794721945266, 'oracle_RRE_lt5_scene_macro': 0.9566081187969885, 'oracle_RTE_lt01_scene_macro': 0.7755986028343154, 'oracle_both5_scene_macro': 0.7615064184005751, 'oracle_RR1_count': 467, 'mean_pool_n': 14.0, 'min_pool_n': 14, 'max_pool_n': 14} cov {'added': 0, 'lost': 0, 'common': 467, 'both_fail': 84}
coverage bank_b14_rr4 {'oracle_RR1_scene_macro': 0.8190069027979477, 'oracle_RRE_lt5_scene_macro': 0.9508318048909823, 'oracle_RTE_lt01_scene_macro': 0.7345985790760095, 'oracle_both5_scene_macro': 0.7240580401293986, 'oracle_RR1_count': 458, 'mean_pool_n': 14.0, 'min_pool_n': 14, 'max_pool_n': 14} cov {'added': 7, 'lost': 16, 'common': 451, 'both_fail': 77}
coverage pool_unique {'oracle_RR1_scene_macro': 0.8855705234826249, 'oracle_RRE_lt5_scene_macro': 0.9877301955761894, 'oracle_RTE_lt01_scene_macro': 0.8560543398035682, 'oracle_both5_scene_macro': 0.8323613166562256, 'oracle_RR1_count': 496, 'mean_pool_n': 52.94192377495463, 'min_pool_n': 50, 'max_pool_n': 53} cov {'added': 29, 'lost': 0, 'common': 467, 'both_fail': 55}

### Primary M_dual per-scene vs default — ScanNet full 551
| scene | n | RR default | RR M_dual | ΔRR | RRE mean default | RRE mean M_dual | RTE mean default | RTE mean M_dual |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| scene0025_01 | 31 | 0.645161 | 0.709677 | +0.064516 | 6.9292 | 5.3113 | 0.1789 | 0.1916 |
| scene0030_02 | 15 | 0.800000 | 0.933333 | +0.133333 | 2.0925 | 1.6581 | 0.1202 | 0.0771 |
| scene0057_01 | 12 | 0.416667 | 0.333333 | -0.083333 | 3.7815 | 2.8833 | 0.2077 | 0.1398 |
| scene0146_02 | 23 | 0.869565 | 0.782609 | -0.086957 | 2.3268 | 2.2434 | 0.0803 | 0.0717 |
| scene0197_01 | 23 | 1.000000 | 1.000000 | +0.000000 | 1.8989 | 1.8487 | 0.0559 | 0.0534 |
| scene0208_00 | 3 | 1.000000 | 1.000000 | +0.000000 | 1.9389 | 1.9389 | 0.0394 | 0.0394 |
| scene0223_00 | 13 | 0.769231 | 0.923077 | +0.153846 | 2.4488 | 2.7080 | 0.1165 | 0.1020 |
| scene0224_00 | 28 | 0.642857 | 0.714286 | +0.071429 | 7.6633 | 7.2034 | 0.1771 | 0.1570 |
| scene0229_01 | 5 | 0.600000 | 0.600000 | +0.000000 | 3.0451 | 3.2486 | 0.1274 | 0.1348 |
| scene0231_01 | 10 | 0.600000 | 0.600000 | +0.000000 | 1.9108 | 2.0576 | 0.1035 | 0.0914 |
| scene0262_01 | 18 | 0.833333 | 0.888889 | +0.055556 | 5.2380 | 5.0209 | 0.1207 | 0.1128 |
| scene0265_02 | 20 | 0.950000 | 0.950000 | +0.000000 | 3.1160 | 3.0808 | 0.0862 | 0.0840 |
| scene0286_02 | 17 | 0.764706 | 0.705882 | -0.058824 | 2.7607 | 2.6135 | 0.1142 | 0.1122 |
| scene0309_00 | 6 | 0.666667 | 0.666667 | +0.000000 | 2.7007 | 2.4810 | 0.1219 | 0.1137 |
| scene0334_02 | 10 | 0.000000 | 0.000000 | +0.000000 | 3.5016 | 3.3362 | 0.3727 | 0.3989 |
| scene0335_02 | 22 | 0.818182 | 0.772727 | -0.045455 | 2.4726 | 2.6191 | 0.1302 | 0.1137 |
| scene0353_00 | 17 | 0.647059 | 0.823529 | +0.176471 | 3.2984 | 2.8171 | 0.1088 | 0.0866 |
| scene0406_02 | 22 | 0.500000 | 0.590909 | +0.090909 | 28.2974 | 20.4385 | 0.3754 | 0.2276 |
| scene0457_01 | 15 | 0.600000 | 0.600000 | +0.000000 | 4.5685 | 15.6241 | 0.1788 | 0.2629 |
| scene0474_01 | 18 | 0.777778 | 0.833333 | +0.055556 | 4.0849 | 3.2760 | 0.1366 | 0.1045 |
| scene0477_01 | 21 | 0.809524 | 0.809524 | +0.000000 | 25.2045 | 25.2720 | 0.4528 | 0.4641 |
| scene0493_01 | 30 | 0.733333 | 0.866667 | +0.133333 | 1.6609 | 1.5737 | 0.0988 | 0.0861 |
| scene0569_00 | 19 | 0.789474 | 0.684211 | -0.105263 | 1.9120 | 1.7580 | 0.0866 | 0.0836 |
| scene0575_02 | 45 | 0.688889 | 0.711111 | +0.022222 | 2.6582 | 2.6070 | 0.1150 | 0.1072 |
| scene0578_01 | 10 | 0.400000 | 0.400000 | +0.000000 | 2.4852 | 2.6596 | 0.0687 | 0.0755 |
| scene0588_02 | 6 | 0.666667 | 0.833333 | +0.166667 | 2.0899 | 1.6471 | 0.0715 | 0.0595 |
| scene0642_02 | 23 | 0.869565 | 0.869565 | +0.000000 | 2.9946 | 2.9077 | 0.1071 | 0.1048 |
| scene0661_00 | 25 | 0.520000 | 0.520000 | +0.000000 | 3.4492 | 4.1060 | 0.1154 | 0.1246 |
| scene0676_01 | 12 | 0.916667 | 0.916667 | +0.000000 | 3.1877 | 3.0305 | 0.0772 | 0.0752 |
| scene0694_00 | 14 | 0.928571 | 1.000000 | +0.071429 | 2.7249 | 2.1477 | 0.1652 | 0.0751 |
| scene0701_01 | 18 | 0.722222 | 0.666667 | -0.055556 | 2.5802 | 2.6413 | 0.0986 | 0.0984 |


## 附录：全部 7 公式×3 集合相对 default/DA3/raw 完整差值

#### 7Scenes full 2629（control refresh） — 相对 default 的完整差值（全部 7 公式×3 集合）
| set | formula | ΔRR | ΔRRE_mean | ΔRRE_median | ΔRTE_mean | ΔRTE_median | Δbad_rate | Δbad_total | Δvalid |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| current_bank14 | M_raw5 | +0.000000000 | -0.000000 | -0.000000 | +0.000000 | +0.000000 | +0.000000 | +0 | +0 |
| current_bank14 | M_fill5 | +0.007690513 | -0.270638 | -0.102696 | -0.008062 | -0.011281 | -0.000874 | -13 | +0 |
| current_bank14 | M_dual_avg | +0.013887122 | -0.136680 | -0.044008 | -0.005449 | -0.003443 | +0.000581 | -7 | +0 |
| current_bank14 | M_dual | +0.025716674 | +0.318009 | +0.071212 | -0.006072 | -0.009708 | -0.002802 | -39 | +0 |
| current_bank14 | M_raw5_geomx2 | +0.012216760 | +2.242425 | +0.163017 | +0.015802 | -0.002063 | -0.003241 | -19 | +0 |
| current_bank14 | M_raw_nd | -0.003722748 | +11.352989 | +6.564877 | +0.114941 | +0.071500 | +0.009070 | +11 | +0 |
| current_bank14 | M_fill_nd | +0.017271072 | +1.025730 | +0.268814 | +0.002663 | -0.007906 | -0.008354 | -54 | +0 |
| bank_b14_rr4 | M_raw5 | +0.032645405 | -0.008075 | -0.169392 | -0.008682 | -0.010205 | -0.022891 | -93 | +0 |
| bank_b14_rr4 | M_fill5 | +0.039833682 | -0.168193 | -0.212370 | -0.017417 | -0.020127 | -0.042669 | -136 | +0 |
| bank_b14_rr4 | M_dual_avg | +0.043146047 | -0.117861 | -0.287700 | -0.013470 | -0.017066 | -0.035221 | -125 | +0 |
| bank_b14_rr4 | M_dual | +0.054470072 | -0.010232 | -0.204785 | -0.016554 | -0.021058 | -0.051140 | -177 | +0 |
| bank_b14_rr4 | M_raw5_geomx2 | +0.037135331 | +2.533838 | +0.113973 | +0.019213 | -0.011473 | -0.028664 | -129 | +0 |
| bank_b14_rr4 | M_raw_nd | +0.021480729 | +9.970741 | +1.250779 | +0.100485 | +0.013555 | -0.016103 | -88 | +0 |
| bank_b14_rr4 | M_fill_nd | +0.044683340 | +0.780807 | +0.154550 | -0.011801 | -0.019765 | -0.035966 | -125 | +0 |
| pool_unique | M_raw5 | +0.013025358 | -0.397110 | -0.249682 | -0.010204 | -0.009283 | -0.012721 | -34 | +0 |
| pool_unique | M_fill5 | +0.016057449 | -0.497578 | -0.230439 | -0.015915 | -0.016630 | -0.020272 | -66 | +0 |
| pool_unique | M_dual_avg | +0.022959690 | -0.572641 | -0.237753 | -0.015728 | -0.012930 | -0.015952 | -47 | +0 |
| pool_unique | M_dual | +0.078231988 | -0.100688 | -0.259122 | -0.021711 | -0.025161 | -0.057517 | -193 | +0 |
| pool_unique | M_raw5_geomx2 | +0.064057715 | +1.261165 | -0.153446 | -0.002230 | -0.018950 | -0.045170 | -153 | +0 |
| pool_unique | M_raw_nd | +0.032548405 | +12.255382 | +3.176632 | +0.127302 | +0.055360 | -0.016288 | -74 | +0 |
| pool_unique | M_fill_nd | +0.068457763 | +1.758571 | +0.038192 | -0.005269 | -0.021026 | -0.047683 | -148 | +0 |

#### 7Scenes full 2629（control refresh） — 相对 da3 的完整差值（全部 7 公式×3 集合）
| set | formula | ΔRR | ΔRRE_mean | ΔRRE_median | ΔRTE_mean | ΔRTE_median | Δbad_rate | Δbad_total | Δvalid |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| current_bank14 | M_raw5 | -0.052402087 | -1.243865 | -0.798502 | -0.025677 | -0.007751 | +0.016222 | +103 | +0 |
| current_bank14 | M_fill5 | -0.044711574 | -1.514504 | -0.901198 | -0.033739 | -0.019032 | +0.015348 | +90 | +0 |
| current_bank14 | M_dual_avg | -0.038514964 | -1.380545 | -0.842510 | -0.031126 | -0.011194 | +0.016803 | +96 | +0 |
| current_bank14 | M_dual | -0.026685413 | -0.925856 | -0.727290 | -0.031749 | -0.017459 | +0.013420 | +64 | +0 |
| current_bank14 | M_raw5_geomx2 | -0.040185327 | +0.998559 | -0.635485 | -0.009875 | -0.009814 | +0.012980 | +84 | +0 |
| current_bank14 | M_raw_nd | -0.056124835 | +10.109124 | +5.766375 | +0.089264 | +0.063749 | +0.025292 | +114 | +0 |
| current_bank14 | M_fill_nd | -0.035131015 | -0.218135 | -0.529688 | -0.023013 | -0.015657 | +0.007868 | +49 | +0 |
| bank_b14_rr4 | M_raw5 | -0.019756682 | -1.251940 | -0.967894 | -0.034359 | -0.017956 | -0.006669 | +10 | +0 |
| bank_b14_rr4 | M_fill5 | -0.012568404 | -1.412058 | -1.010872 | -0.043094 | -0.027878 | -0.026448 | -33 | +0 |
| bank_b14_rr4 | M_dual_avg | -0.009256040 | -1.361727 | -1.086202 | -0.039147 | -0.024817 | -0.018999 | -22 | +0 |
| bank_b14_rr4 | M_dual | +0.002067985 | -1.254097 | -1.003287 | -0.042231 | -0.028809 | -0.034918 | -74 | +0 |
| bank_b14_rr4 | M_raw5_geomx2 | -0.015266756 | +1.289973 | -0.684529 | -0.006464 | -0.019224 | -0.012442 | -26 | +0 |
| bank_b14_rr4 | M_raw_nd | -0.030921357 | +8.726876 | +0.452277 | +0.074808 | +0.005804 | +0.000118 | +15 | +0 |
| bank_b14_rr4 | M_fill_nd | -0.007718747 | -0.463059 | -0.643952 | -0.037478 | -0.027516 | -0.019744 | -22 | +0 |
| pool_unique | M_raw5 | -0.039376729 | -1.640975 | -1.048184 | -0.035881 | -0.017034 | +0.003501 | +69 | +0 |
| pool_unique | M_fill5 | -0.036344638 | -1.741444 | -1.028941 | -0.041592 | -0.024381 | -0.004051 | +37 | +0 |
| pool_unique | M_dual_avg | -0.029442397 | -1.816506 | -1.036255 | -0.041404 | -0.020680 | +0.000269 | +56 | +0 |
| pool_unique | M_dual | +0.025829901 | -1.344554 | -1.057624 | -0.047388 | -0.032912 | -0.041296 | -90 | +0 |
| pool_unique | M_raw5_geomx2 | +0.011655628 | +0.017300 | -0.951949 | -0.027907 | -0.026700 | -0.028949 | -50 | +0 |
| pool_unique | M_raw_nd | -0.019853682 | +11.011516 | +2.378130 | +0.101625 | +0.047609 | -0.000066 | +29 | +0 |
| pool_unique | M_fill_nd | +0.016055676 | +0.514705 | -0.760310 | -0.030946 | -0.028777 | -0.031461 | -45 | +0 |

#### 7Scenes full 2629（control refresh） — 相对 raw 的完整差值（全部 7 公式×3 集合）
| set | formula | ΔRR | ΔRRE_mean | ΔRRE_median | ΔRTE_mean | ΔRTE_median | Δbad_rate | Δbad_total | Δvalid |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| current_bank14 | M_raw5 | +0.066346941 | -4.260307 | -2.628551 | -0.093497 | -0.043981 | -0.042096 | -7 | +0 |
| current_bank14 | M_fill5 | +0.074037454 | -4.530946 | -2.731247 | -0.101559 | -0.055262 | -0.042969 | -20 | +0 |
| current_bank14 | M_dual_avg | +0.080234063 | -4.396987 | -2.672559 | -0.098946 | -0.047424 | -0.041515 | -14 | +0 |
| current_bank14 | M_dual | +0.092063615 | -3.942298 | -2.557339 | -0.099569 | -0.053689 | -0.044898 | -46 | +0 |
| current_bank14 | M_raw5_geomx2 | +0.078563701 | -2.017883 | -2.465534 | -0.077694 | -0.046044 | -0.045337 | -26 | +0 |
| current_bank14 | M_raw_nd | +0.062624193 | +7.092682 | +3.936326 | +0.021444 | +0.027519 | -0.033026 | +4 | +0 |
| current_bank14 | M_fill_nd | +0.083618013 | -3.234577 | -2.359737 | -0.090833 | -0.051887 | -0.050449 | -61 | +0 |
| bank_b14_rr4 | M_raw5 | +0.098992346 | -4.268382 | -2.797943 | -0.102179 | -0.054185 | -0.064987 | -100 | +0 |
| bank_b14_rr4 | M_fill5 | +0.106180623 | -4.428500 | -2.840921 | -0.110914 | -0.064108 | -0.084765 | -143 | +0 |
| bank_b14_rr4 | M_dual_avg | +0.109492988 | -4.378169 | -2.916251 | -0.106967 | -0.061046 | -0.077317 | -132 | +0 |
| bank_b14_rr4 | M_dual | +0.120817013 | -4.270539 | -2.833336 | -0.110051 | -0.065039 | -0.093236 | -184 | +0 |
| bank_b14_rr4 | M_raw5_geomx2 | +0.103482272 | -1.726469 | -2.514578 | -0.074284 | -0.055454 | -0.070760 | -136 | +0 |
| bank_b14_rr4 | M_raw_nd | +0.087827670 | +5.710434 | -1.377772 | +0.006988 | -0.030426 | -0.058199 | -95 | +0 |
| bank_b14_rr4 | M_fill_nd | +0.111030281 | -3.479501 | -2.474001 | -0.105297 | -0.063745 | -0.078062 | -132 | +0 |
| pool_unique | M_raw5 | +0.079372299 | -4.657417 | -2.878234 | -0.103700 | -0.053263 | -0.054817 | -41 | +0 |
| pool_unique | M_fill5 | +0.082404390 | -4.757886 | -2.858990 | -0.109412 | -0.060611 | -0.062368 | -73 | +0 |
| pool_unique | M_dual_avg | +0.089306631 | -4.832948 | -2.866304 | -0.109224 | -0.056910 | -0.058048 | -54 | +0 |
| pool_unique | M_dual | +0.144578929 | -4.360996 | -2.887673 | -0.115208 | -0.069141 | -0.099613 | -200 | +0 |
| pool_unique | M_raw5_geomx2 | +0.130404656 | -2.999142 | -2.781998 | -0.095727 | -0.062930 | -0.087266 | -160 | +0 |
| pool_unique | M_raw_nd | +0.098895346 | +7.995074 | +0.548081 | +0.033806 | +0.011380 | -0.058383 | -81 | +0 |
| pool_unique | M_fill_nd | +0.134804704 | -2.501737 | -2.590359 | -0.098766 | -0.065007 | -0.089779 | -155 | +0 |


#### ScanNet full 551 — 相对 default 的完整差值（全部 7 公式×3 集合）
| set | formula | ΔRR | ΔRRE_mean | ΔRRE_median | ΔRTE_mean | ΔRTE_median | Δbad_rate | Δbad_total | Δvalid |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| current_bank14 | M_raw5 | +0.000000000 | +0.000000 | -0.000000 | +0.000000 | +0.000000 | +0.000000 | +0 | +0 |
| current_bank14 | M_fill5 | -0.015255906 | -0.560916 | +0.077634 | -0.006776 | -0.002159 | +0.005848 | +5 | +0 |
| current_bank14 | M_dual_avg | -0.002581629 | -0.606244 | -0.000626 | -0.006812 | -0.001888 | -0.012730 | -5 | +0 |
| current_bank14 | M_dual | +0.011897358 | -0.930170 | -0.035026 | -0.011692 | -0.002922 | -0.015743 | -9 | +0 |
| current_bank14 | M_raw5_geomx2 | +0.005582855 | +0.126626 | -0.023975 | +0.001034 | +0.001253 | +0.002023 | +2 | +0 |
| current_bank14 | M_raw_nd | -0.004842764 | +0.344193 | +0.151782 | +0.009284 | +0.008339 | +0.014420 | +9 | +0 |
| current_bank14 | M_fill_nd | -0.000126026 | -0.584826 | -0.023316 | -0.002459 | -0.001323 | -0.031136 | -23 | +0 |
| bank_b14_rr4 | M_raw5 | +0.011497428 | +0.030585 | -0.176572 | +0.001826 | -0.001846 | -0.019928 | -10 | +0 |
| bank_b14_rr4 | M_fill5 | -0.002867205 | -0.693330 | -0.054848 | -0.005695 | -0.001483 | -0.013204 | -9 | +0 |
| bank_b14_rr4 | M_dual_avg | +0.001123740 | -0.591058 | -0.024771 | -0.006149 | -0.002673 | -0.021027 | -13 | +0 |
| bank_b14_rr4 | M_dual | +0.004835785 | -0.818075 | -0.130532 | -0.008012 | -0.003768 | -0.020027 | -11 | +0 |
| bank_b14_rr4 | M_raw5_geomx2 | -0.004420515 | +0.283303 | -0.192282 | +0.002944 | -0.005346 | -0.008733 | -11 | +0 |
| bank_b14_rr4 | M_raw_nd | +0.004757839 | +1.502723 | +0.055954 | +0.020118 | +0.002221 | +0.005407 | +3 | +0 |
| bank_b14_rr4 | M_fill_nd | -0.003702189 | -0.083498 | -0.012871 | +0.008530 | -0.005428 | -0.023409 | -14 | +0 |
| pool_unique | M_raw5 | +0.036635981 | +0.389115 | -0.016805 | -0.004092 | -0.003916 | -0.028194 | -15 | +0 |
| pool_unique | M_fill5 | +0.006076833 | -0.064088 | +0.076828 | -0.006686 | -0.002843 | -0.036865 | -20 | +0 |
| pool_unique | M_dual_avg | +0.021698160 | -0.035297 | -0.003817 | -0.009893 | -0.004393 | -0.043379 | -22 | +0 |
| pool_unique | M_dual | +0.024512230 | -0.072996 | -0.123106 | -0.012258 | -0.007392 | -0.048009 | -29 | +0 |
| pool_unique | M_raw5_geomx2 | +0.033037275 | +0.369979 | -0.116541 | -0.005916 | -0.006710 | -0.042287 | -25 | +0 |
| pool_unique | M_raw_nd | +0.014433694 | +1.274433 | -0.034142 | +0.007596 | -0.001873 | -0.012894 | -9 | +0 |
| pool_unique | M_fill_nd | -0.003453664 | +0.734744 | -0.093557 | +0.009058 | -0.005438 | -0.032755 | -27 | +0 |

#### ScanNet full 551 — 相对 da3 的完整差值（全部 7 公式×3 集合）
| set | formula | ΔRR | ΔRRE_mean | ΔRRE_median | ΔRTE_mean | ΔRTE_median | Δbad_rate | Δbad_total | Δvalid |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| current_bank14 | M_raw5 | +0.086151677 | -0.176747 | -0.891674 | -0.039268 | -0.028655 | -0.125273 | -77 | +0 |
| current_bank14 | M_fill5 | +0.070895771 | -0.737663 | -0.814040 | -0.046043 | -0.030814 | -0.119425 | -72 | +0 |
| current_bank14 | M_dual_avg | +0.083570048 | -0.782991 | -0.892300 | -0.046080 | -0.030543 | -0.138003 | -82 | +0 |
| current_bank14 | M_dual | +0.098049035 | -1.106917 | -0.926700 | -0.050960 | -0.031577 | -0.141015 | -86 | +0 |
| current_bank14 | M_raw5_geomx2 | +0.091734532 | -0.050121 | -0.915648 | -0.038233 | -0.027402 | -0.123250 | -75 | +0 |
| current_bank14 | M_raw_nd | +0.081308913 | +0.167447 | -0.739892 | -0.029984 | -0.020316 | -0.110853 | -68 | +0 |
| current_bank14 | M_fill_nd | +0.086025651 | -0.761573 | -0.914990 | -0.041727 | -0.029978 | -0.156409 | -100 | +0 |
| bank_b14_rr4 | M_raw5 | +0.097649105 | -0.146162 | -1.068245 | -0.037442 | -0.030501 | -0.145201 | -87 | +0 |
| bank_b14_rr4 | M_fill5 | +0.083284471 | -0.870076 | -0.946522 | -0.044962 | -0.030138 | -0.138477 | -86 | +0 |
| bank_b14_rr4 | M_dual_avg | +0.087275417 | -0.767805 | -0.916445 | -0.045417 | -0.031328 | -0.146300 | -90 | +0 |
| bank_b14_rr4 | M_dual | +0.090987462 | -0.994822 | -1.022206 | -0.047280 | -0.032423 | -0.145300 | -88 | +0 |
| bank_b14_rr4 | M_raw5_geomx2 | +0.081731162 | +0.106556 | -1.083956 | -0.036323 | -0.034001 | -0.134006 | -88 | +0 |
| bank_b14_rr4 | M_raw_nd | +0.090909516 | +1.325976 | -0.835720 | -0.019150 | -0.026434 | -0.119866 | -74 | +0 |
| bank_b14_rr4 | M_fill_nd | +0.082449488 | -0.260245 | -0.904545 | -0.030738 | -0.034083 | -0.148682 | -91 | +0 |
| pool_unique | M_raw5 | +0.122787658 | +0.212368 | -0.908478 | -0.043360 | -0.032571 | -0.153467 | -92 | +0 |
| pool_unique | M_fill5 | +0.092228510 | -0.240835 | -0.814846 | -0.045954 | -0.031498 | -0.162138 | -97 | +0 |
| pool_unique | M_dual_avg | +0.107849837 | -0.212044 | -0.895491 | -0.049161 | -0.033048 | -0.168652 | -99 | +0 |
| pool_unique | M_dual | +0.110663907 | -0.249743 | -1.014780 | -0.051526 | -0.036048 | -0.173282 | -106 | +0 |
| pool_unique | M_raw5_geomx2 | +0.119188952 | +0.193232 | -1.008215 | -0.045184 | -0.035365 | -0.167560 | -102 | +0 |
| pool_unique | M_raw_nd | +0.100585371 | +1.097686 | -0.925816 | -0.031671 | -0.030528 | -0.138167 | -86 | +0 |
| pool_unique | M_fill_nd | +0.082698013 | +0.557997 | -0.985231 | -0.030209 | -0.034093 | -0.158028 | -104 | +0 |

#### ScanNet full 551 — 相对 raw 的完整差值（全部 7 公式×3 集合）
| set | formula | ΔRR | ΔRRE_mean | ΔRRE_median | ΔRTE_mean | ΔRTE_median | Δbad_rate | Δbad_total | Δvalid |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| current_bank14 | M_raw5 | +0.183299221 | -1.915560 | -1.799240 | -0.095085 | -0.067782 | -0.191816 | -104 | +0 |
| current_bank14 | M_fill5 | +0.168043315 | -2.476476 | -1.721606 | -0.101860 | -0.069941 | -0.185968 | -99 | +0 |
| current_bank14 | M_dual_avg | +0.180717592 | -2.521804 | -1.799866 | -0.101897 | -0.069671 | -0.204546 | -109 | +0 |
| current_bank14 | M_dual | +0.195196579 | -2.845730 | -1.834267 | -0.106777 | -0.070704 | -0.207558 | -113 | +0 |
| current_bank14 | M_raw5_geomx2 | +0.188882076 | -1.788934 | -1.823215 | -0.094050 | -0.066529 | -0.189793 | -102 | +0 |
| current_bank14 | M_raw_nd | +0.178456456 | -1.571367 | -1.647458 | -0.085801 | -0.059443 | -0.177396 | -95 | +0 |
| current_bank14 | M_fill_nd | +0.183173195 | -2.500386 | -1.822556 | -0.097543 | -0.069105 | -0.222952 | -127 | +0 |
| bank_b14_rr4 | M_raw5 | +0.194796648 | -1.884975 | -1.975812 | -0.093259 | -0.069628 | -0.211744 | -114 | +0 |
| bank_b14_rr4 | M_fill5 | +0.180432015 | -2.608890 | -1.854089 | -0.100779 | -0.069266 | -0.205020 | -113 | +0 |
| bank_b14_rr4 | M_dual_avg | +0.184422961 | -2.506618 | -1.824012 | -0.101234 | -0.070456 | -0.212843 | -117 | +0 |
| bank_b14_rr4 | M_dual | +0.188135006 | -2.733635 | -1.929773 | -0.103097 | -0.071550 | -0.211843 | -115 | +0 |
| bank_b14_rr4 | M_raw5_geomx2 | +0.178878706 | -1.632257 | -1.991522 | -0.092140 | -0.073128 | -0.200549 | -115 | +0 |
| bank_b14_rr4 | M_raw_nd | +0.188057060 | -0.412837 | -1.743287 | -0.074967 | -0.065561 | -0.186409 | -101 | +0 |
| bank_b14_rr4 | M_fill_nd | +0.179597032 | -1.999058 | -1.812111 | -0.086555 | -0.073210 | -0.215225 | -118 | +0 |
| pool_unique | M_raw5 | +0.219935202 | -1.526445 | -1.816045 | -0.099177 | -0.071698 | -0.220009 | -119 | +0 |
| pool_unique | M_fill5 | +0.189376054 | -1.979648 | -1.722412 | -0.101771 | -0.070625 | -0.228681 | -124 | +0 |
| pool_unique | M_dual_avg | +0.204997380 | -1.950857 | -1.803058 | -0.104978 | -0.072175 | -0.235195 | -126 | +0 |
| pool_unique | M_dual | +0.207811451 | -1.988556 | -1.922346 | -0.107343 | -0.075175 | -0.239825 | -133 | +0 |
| pool_unique | M_raw5_geomx2 | +0.216336496 | -1.545581 | -1.915782 | -0.101001 | -0.074492 | -0.234103 | -129 | +0 |
| pool_unique | M_raw_nd | +0.197732914 | -0.641127 | -1.833383 | -0.087488 | -0.069655 | -0.204710 | -113 | +0 |
| pool_unique | M_fill_nd | +0.179845557 | -1.180816 | -1.892797 | -0.086026 | -0.073221 | -0.224571 | -131 | +0 |

