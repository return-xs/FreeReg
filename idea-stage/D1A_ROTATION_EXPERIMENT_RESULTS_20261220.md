# D1-A 多尺度法向取向连续选择：正式全量结果（2026-12-20）

## 研究动机与冻结方法
- 问题：Anchor-D5 dense_grid+raw 只切换 44/2629（7S）对，RRE 相对 TF-Global V2 baseline 仍仅小幅降低；D5 的连续平移/结构场似然对绝对旋转的候选内区分弱。需要在不改变输出位姿、不硬筛选、不用 GT/训练/阈值分类的前提下，在冻结候选 bank 内加入对旋转敏感且不使用 GT 的连续证据，同时不劣化 RR/RTE。
- 冻结公式：候选 bank 仍为 frozen TF-Global V2 default top1 anchor（非 GT）+ SP 13 槽（合法 underfill）。D5 通道沿用 `anchor_d5_selector.score_candidates_d5`（版本 `anchor_d5_common_tfglobal_v2_v2`）；旋转证据通道读取同一声明结构缓存（source `structural_cache/src`、target `structural_cache/tgt_conf_adap_v2`）法向，单位化后单个 `RandomState(0)` 先抽源侧再抽目标侧各至多300个 normals（cache signed 权重 wP 按和归一化；和不为0；near-cancel guard 1e-12），只用候选旋转 `R` 计算
  `E_rot(T)=mean_{κ∈{5,10,25,50}} Σ_{a,b} w_a v_b exp(-κ(1−((R n_a)·n_b)^2))`。
  逐 pair 对候选 bank 做 population z-score（std≤1e-12 时置 0 的数值退化保护），`S_i = z_D5_i + 0.1 z_rot_i`，argmax 并列按候选顺序（anchor 优先），返回选中候选原始完整 T，不精化、不改 T、无槽位投票、无阈值分类、无 GT 进入推理。冻结常数：κ={5,10,25,50} 等权，λ=0.1，N=300，seed=0，z guard 1e-12。
- 代码/计划/图：`experiments/freereg_swapview/d1a_rotation_selector.py`、`experiments/freereg_swapview/eval_full_d1a_rotation.py`、`experiments/freereg_swapview/analyze_d1a_rotation_results.py`；`idea-stage/D1A_ROTATION_EXPERIMENT_PLAN_20261220.md`；`idea-stage/figures/d1a_rotation_flow.png`。
- 输入冻结候选：7S `structural_full_7s_rep_dense_grid_raw.json` + `output/freereg_coarsepose/7scenes/TF_GLOBAL_CONF_ADAP_V2.json`；SN `structural_full_scannet551_rep_dense_grid_raw.json` + `output/freereg_coarsepose/scannet_2d3d/TF_GLOBAL_CONF_ADAP_V2.json`。

## 形式验证（统一 AGENTS v2 离线评测，完整固定分母）
- 7Scenes full（2629 对）：`evaluation_complete=True`, `n_eval_errors=0`, 0 contract failures, baseline protocol `passed`（2629/2629 checked, 0 mismatch）；underfill 13 对，SP 候选数范围 10..13；D1-A 选择 anchor 2529 / SP 100，switches vs D5-top1 T0 62（anchor→SP 59，SP→anchor 3）。
- ScanNet full（551 对）：`evaluation_complete=True`, `n_eval_errors=0`, 0 contract failures, baseline protocol `passed`（551/551 checked, 0 mismatch）；underfill 5 对，候选 12..13；D1-A anchor 541 / SP 10，switches vs T0 2（anchor→SP 2，SP→anchor 0）。
- 两数据集相对 T0（Anchor-D5 dense_grid+raw D5-top1）与 TF-Global V2 baseline 的 6 项 acceptance checks（RR≥T0、RRE mean< T0、RRE median< T0、RTE mean≤T0、RTE median≤T0、valid pairs 不减少；以及 baseline 非弱化）全部通过，`acceptance_pass=True`, `acceptance_failed_checks=[]`。

## 7Scenes 全量结果（scene-macro，固定分母 2629）
| 方法 | RR | RRE mean° | RRE median° | RTE mean m | RTE median m | bad | RRE<5 | RRE<10 | valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TF-Global V2 baseline | .328626 | 8.279276 | 5.388177 | .240165 | .192709 | 2112 | 1475 | 2311 | 2629 |
| Anchor-D5 D5-top1 T0 | .332954 | 7.743208 | 5.336323 | .233766 | .191664 | 2107 | 1497 | 2333 | 2629 |
| **D1-A rotation** | **.336605** | **7.679314** | **5.308160** | **.232829** | **.190085** | **2095** | **1520** | **2339** | 2629 |

- D1-A − T0：ΔRR +.003651，ΔRRE mean −.063894°，ΔRRE median −.028163°，ΔRTE mean −.000937 m，ΔRTE median −.001578 m，Δbad −12。
- D1-A − TF V2 baseline：ΔRR +.007979，ΔRRE mean −.599962°，ΔRRE median −.080017°，ΔRTE mean −.007335 m，ΔRTE median −.002624 m，Δbad −17。
- 逐对 vs T0（2629）：RR better/worse/tie = 15/3/2611；连续 RRE ≥1e-12 better/worse/tie = 51/11/2567；连续 RTE better/worse/tie = 43/19/2567。RRE<5 阈值计数 vs T0：W/L=24/1（RRE<10 W/L=7/1），均为派生计数不用于选择。
- 逐对 vs TF V2 baseline：RR 27/2/2600；连续 RRE 87/13/2529；连续 RTE 79/21/2529；RRE<5 W 45/L 0，RRE<10 W 29/L 1。
- 逐 scene 风险：7S 最坏相对 T0 是 `redkitchen`：ΔRRE_mean +.0446°、ΔRTE_mean +.00316 m、ΔRR +.00234；`heads`/`stairs` 不变；其余 scene 的 RRE 均值均不劣化。相对 TF V2 baseline 最坏是 `fire`：ΔRRE_mean +.0514°、ΔRTE_mean −.00180 m、ΔRR +.00397；其余场景均值改善或持平。完整逐 scene/逐对诊断见 `output/freereg_swapview/d1a_rotation_analysis_7s.json`。
- 选择计时（仅选择评分，12 jobs，最终 v2 复跑）：wall 37.37 s，mean .157 s/pair，median .158 s/pair；不含缓存构建与离线评测，**不称端到端 FPS**。

## ScanNet 全量结果（scene-macro，固定分母 551）
| 方法 | RR | RRE mean° | RRE median° | RTE mean m | RTE median m | bad | RRE<5 | RRE<10 | valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TF-Global V2 baseline | .619132 | 4.958993 | 3.051262 | .167876 | .126795 | 319 | 427 | 524 | 551 |
| Anchor-D5 D5-top1 T0 | .625884 | 4.609206 | 3.018023 | .163249 | .124995 | 314 | 432 | 528 | 551 |
| **D1-A rotation** | **.625884** | **4.604538** | **3.015342** | **.163092** | **.124836** | **314** | **432** | **528** | 551 |

- D1-A − T0：ΔRR 0，ΔRRE mean −.004668°，ΔRRE median −.002681°，ΔRTE mean −.000157 m，ΔRTE median −.000159 m，Δbad 0。
- D1-A − TF V2 baseline：ΔRR +.006753，ΔRRE mean −.354455°，ΔRRE median −.035920°，ΔRTE mean −.004784 m，ΔRTE median −.001960 m，Δbad −5。
- 逐对 vs T0（551）：仅 2 对切换，连续 RRE 2 better/0 worse/549 tie，RR 全 tie，RTE 1 better/1 worse/549 tie；RRE<5 计数全 tie（两对改善仍落在同一阈值侧）。vs baseline：RR 4/0/547，连续 RRE 10/0/541，RTE 9/1/541；RRE<5 W/L 5/0，RRE<10 W/L 4/0。
- 逐 pair/逐 scene 诊断见 `output/freereg_swapview/d1a_rotation_analysis_scannet.json`。
- 选择计时（仅选择评分，12 jobs，最终 v2 复跑）：wall 7.82 s，mean .157 s/pair，median .160 s/pair；非端到端 FPS。

## 诚实限制与解释边界
1. **探索性选择偏差**：正式冻结前，我们在已提取的 7S/SN 全量冻结候选特征上扫描过规则族（zadd/reladd/logadd/hinge 等）和权重，找到 5 条双数据集通过符号不等式的规则，随后选定多尺度等权核 + λ=0.1 作为冻结公式。因此这不是独立预注册的无偏确认；正式全量复跑用于统一协议/实现校验和如实报告，后续不得据全量结果再调参。dev56 是 7S full 子集，非独立；smoke 的 `acceptance_pass=False`（仅 `vs_t0.RTE_mean` +.0008m）不作正式结论。
2. **增量幅度**：相对 Anchor-D5 T0 的旋转证据增量很小，尤其 ScanNet 只切换 2/551 对（ΔRRE mean −.0047°）；7S 切换 62/2629 对（约 2.36%），51 改善/11 变差 RRE，因此总体改善依赖少数切换，不能宣称大幅提升，也不能把 anchor-D5 已取得的相对 TF-V2 增益归功于旋转通道。
3. **法向缓存依赖**：E_rot 依赖 D1–D3 结构缓存与法向质量/权重；对结构平面缺失、法向估计偏差或强对称场景可能失效；未证明在缓存分布变化下泛化。cache 权重存在极少数 signed 微小值（例如 -1.8e-6），代码按缓存契约允许 signed 权重并要求归一化和非零，这是 smoke 首轮发现并修正的接口问题；不将 signed 权重解释为物理置信度。
4. **显存/训练/数据偷看**：无训练、无 RoMa、无 FreeReg 分支/特征/缓存；无阈值分类/无 GT 进推理；无按数据集特判；GT 仅离线评测。`zscore_std_eps=1e-12` 仅为数值退化 guard，不是质量门控；λ=0.1/κ 集合为固定超参并披露。
5. **P0 上游未闭合**：本实验不改变 P0 相机/深度契约状态（接口契约统一+样本支持，上游生成/采样链与物理标定仍有限制）；本实验不使用 DA3 深度与相机内参做选择，只使用缓存 P/NP/wP 法向，且不把缓存来源当作独立物理证据。
6. **协议/输出**：IR/FMR 对 pose-only 方法记为 N/A；固定全量 manifest denominator；无 invalid pose 退化（valid 2629/551 与 T0、baseline 相同）；FPS 仅报告选择评分归档分量，不含端到端系统开销。

## 产物
- 正式 JSON：`output/freereg_swapview/full_eval_d1a_rotation_7s.json`、`output/freereg_swapview/full_eval_d1a_rotation_scannet.json`；
- 日志：同名 `.log`；smoke：`output/freereg_swapview/d1a_rotation_dev56.json` / `.log`；
- 逐 scene/逐对分析：`output/freereg_swapview/d1a_rotation_analysis_{7s,scannet}.json`。

## v2 评审加固、最终复跑与独立 val 确认（2026-12-20 更新）
- 评审：首轮 Codex `gpt-6-astra` max thread `01a2923c-08f9-7ee1-a806-0fd427ce7a92` REJECT（探索性选择偏差 + 5 MAJOR + 3 MINOR）；修复后 delta 复核 ACCEPT WITH FIXES（认可 val 单次确认方案；剩余 val 接入/联合指纹/基线验收等见 `D1A_ROTATION_REVIEW_20261220.md`），随后完成全部修复并冻结。
- 加固内容：`acceptance_pass` 与 `metric_checks_pass` 分离（full+complete+protocol+historical/bank checks+metric checks）；D5 T0 与 D1A 分支隔离（rotation 失败不抹 T0）；SP 契约失败置 invalid metric 保留固定分母；空指标/全失败无崩溃；固定 `dense_grid+raw`、approved input sha256/历史 T0 分数/index/T/metric 检查（7S 2629、SN 551、dev56 56 全 0 mismatch，max score diff 0.0）、bank 成员检查、valid/逐 scene 损失与共同有效敏感性、signed 权重 near-cancel guard；单元测试 `d1a_rotation_correctness_tests.json` 全部通过（含分支隔离/坏契约/hash tamper 检测）。
- 最终 v2 正式全量复跑（结果数值与探索阶段完全一致；固定分母 2629/551）：两数据集 `evaluation_complete=True`, `n_eval_errors=0`, 0 contract/0 D1A selection failures, baseline protocol passed, historical T0/bank checks passed, common-valid 2629/551 passed, `acceptance_pass=True`；`check_d1a_joint_acceptance.py` 输出 `output/freereg_swapview/d1a_rotation_joint_acceptance.json`：`joint_acceptance_pass=True`（两报告 selector_contract / code_fingerprints / versions / environment 完全一致，且与当前冻结代码文件 hash 一致）。7S/SN 缓存中分别有 1/0 个 pair 抽样含 signed 微小负权重，已记录计数并通过 near-cancel guard。
- 独立确认：在未参与 D1-A 规则搜索的 7Scenes val322（与 test 零交集）上执行了**一次性预声明正式确认评测**，结果通过全部预声明 vs T0 与 vs 新 TF-Global V2 baseline checks（详见 `D1A_VAL_CONFIRMATION_RESULTS_20261220.md`、`output/freereg_swapview/val_confirm_d1a_rotation.json`）。因此结论为：**D1-A 规则获得独立 val 确认；7S test2629/SN test551 的原全量结果仍属探索性证据；不宣称已独立确认 ScanNet 或双数据集泛化。**

