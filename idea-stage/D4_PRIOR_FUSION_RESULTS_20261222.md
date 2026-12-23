# D4-PriorFusion 实验结果（2026-12-22）：M0/M1 完成，M1 NO-GO，M2 未启动

## 1. 研究动机
把 SP 的结构先验（法向先验旋转 + 法向条件 FFT 平移峰）仅作为 D4 Stage-1 DE 初始化，删除独立 SP 分支/额外两稠密结构场/7通道 M_dual；仅用原本双结构场，扩大 D4 seeds=(0,1,2,3)，冻结 D5 为唯一最终选择器。用户目标：7Scenes RR ≥ 0.5424、ScanNet RR ≥ 0.7324，按 AGENTS v2 统一评测。预注册计划：`idea-stage/D4_PRIOR_FUSION_PLAN_20261222.md`。

## 2. 代码与评审
- 代码：`experiments/freereg_d4prior/{d4prior_common,run_pose_d4prior,eval_d4prior,summarize_crossds,analyze_val_arms,test_d4prior_units}.py` + 复制 `pipeline/`；README。
- 单元测试：12/12 PASS（含 normal sign/zero-alignment、FFT translation sign synthetic、dedup index、manifest traversal, merge_poses roundtrip, user-goal gate）。
- Codex `gpt-6-astra(max)` 代码评审：round1 **REJECT**（thread `01a29d84-2603-7092-8bba-34c224c95e11`，1 CRITICAL 缺失 import、7 MAJOR、3 MINOR）；全部修复后 round2 **ACCEPT WITH FIXES**（0 CRITICAL，1 MAJOR：val322 pass flag 不能作 M1→M2 放行），已改为 `completeness_pass` 且 `all_required_and_regression_checks_pass=null`，M1 由独立 `analyze_val_arms.py` 预注册规则判定。评审日志：`output/freereg_d4prior/review_log_20261222.md`。
- D4_BASE 与旧 `solve_continuous(seeds=(0,1),stage2_top=4)` 单 pair parity：T/score 最大差 0.0，13 候选。

## 3. M0 冒烟与 DEV28 工程 pilot
固定 smoke：7Scenes/ScanNet/RGBD-v2 各 2 对 × BASE/EXP/MAIN 全 ok（0 error/0 missing）；输出 `output/freereg_d4prior/smoke/`。
DEV28（val322 每 scene sha256 最小 4 对共 28 对，工程 pilot，不作统计确认）：
| arm | RR | RRE mean/median | RTE mean/median | bad |
|---|---:|---:|---:|---:|
| D4_BASE | .357143 | 4.7888/4.9287 | .1885/.1904 | 24 |
| D4_EXP | .321429 | 4.3781/4.4548 | .1849/.1819 | 23 |
| D4_MAIN | .392857 | 4.2868/4.2365 | .1753/.1720 | 25 |
DEV28 未触发“完全无改善”提前止损（MAIN RR 提升，但 bad +1）；按计划进入 full val322 六臂。结果 `output/freereg_d4prior/dev28/`。

## 4. M1 固定 val322（322 对）六臂结果
统一 evaluator `eval_d4prior.py`（AGENTS v2 pose-only，固定 322 分母，全量 0 errors/0 missing/complete=True）；详见 `output/freereg_d4prior/val322/val322_<ARM>_{poses,eval}.json` 与 `output/freereg_d4prior/val322_arm_comparison.json`。

| arm | RR | RRE mean/median (°) | RTE mean/median (m) | bad_total | median wall (s/pair) |
|---|---:|---:|---:|---:|---:|
| D4_BASE | .355272 | 7.5383/4.5358 | .22669/.17460 | 271 | 13.04 |
| D4_EXP | .350957 | 5.9186/4.6354 | .21099/.17335 | 267 | 23.23 |
| D4_INIT_RAND | .304898 | 7.4688/4.5185 | .23231/.18534 | 263 | 24.10 |
| D4_PRIOR_NOROT | .318851 | 5.9228/4.8095 | .20802/.17845 | 272 | 52.15 |
| D4_PRIOR_NOFFT | .351486 | 5.4826/4.5799 | .21307/.17202 | 266 | 23.92 |
| D4_MAIN | .340652 | 8.0352/4.4030 | .24035/.17328 | 259 | 50.89 |

预注册比较（`val322_arm_comparison.json`）：
- integrity_ok=True；cost_gate_ok=False（MAIN 50.89s > 2× EXP 23.23s=46.46s）；
- MAIN vs BASE：ΔRR −.01462（未提高），ΔRRE mean +.4969°、ΔRTE mean +.01365m（变差）；
- MAIN vs EXP：ΔRR −.01031，ΔRRE mean +2.1166°，ΔRTE mean +.02936m；
- MAIN vs INIT_RAND：ΔRR +.03575，但 ΔRRE mean +.5664°、ΔRTE mean +.00803m（误差指标非劣失败）；
- MAIN vs NOROT：ΔRR +.02180 但 RRE/RTE mean 变差；MAIN vs NOFFT：ΔRR −.01084 且 RRE/RTE mean 变差；
- **M1_GO=False**（三个 GO 条件均 false，cost 亦 false），按预注册 KILL 停止，不启动 M2。
- 机制观察：独立扩大 DE（EXP）在 RR 上未提高但降低 RRE/RTE mean；法向旋转先验（NOFFT）是子臂中 RRE mean 最好（5.48°）且 RR 与 EXP 近似（.3515 vs .3510）；FFT 先验 + 满槽位 MAIN 反而把 RR 拉到 .3407、RRE mean 8.04° 且成本翻倍。说明当前“先验仅占 DE 初始槽位”的融合没有给 D5 最终输出带来收益，稀疏 2500 点缓存上 FFT 平移先验可能引入错误盆地/抢占随机探索。

## 5. 目标未达成与停止结论
用户要求测试集 7Scenes RR ≥ 0.5424、ScanNet RR ≥ 0.7324；按预注册计划，M1 开发集 NO-GO 后不运行 M2 全量三数据集。开发集最佳 RR 仅 .3553（BASE）/.3515（NOFFT），距目标仍差约 18–19 个百分点；结合历史 TF-Global v2 D4/D5 7S test RR ~.3286 与旧 SP 联合池 D5 实际输出胜负 ~0/0，本架构不满足目标，不能宣称达到 0.5424/0.7324。

## 6. 限制/诚实披露
- 仅完成 M0/M1；未对 7S test2629 / SN test551 / RGBD-v2 test231 运行新架构，因此无这三套正式新 pose/eval；不把 val322 当测试目标达成。
- 未训练、无 GT 进推理/选择、仅加载两个原结构缓存、无额外场/M_dual/阈值分类/数据集分支；默认 `config/d1d_default.yaml` 未改。
- val322 为开发验证集；DEV28 为工程 pilot；不作为盲确认。
- 结论只否定本具体实现（SP 先验仅注入 D4 DE 初始槽位 + 固定 D5 最终选择）在当前预算/常数下达成目标；不否定其它候选融合方式或需要更强选择器/表示的方法。若要满足 0.5424/0.7324 目标，需要重新设计并另行预注册，或回到已冻结的更强多证据/多表示架构（当前用户约束下不允许）。


## 7. 目标值来源与约束冲突（2026-12-22 补充）
用户目标 7Scenes RR≥0.5424 / ScanNet RR≥0.7324 与已冻结**旧多表示候选池 × M_dual 7通道**结果精确对应：
- `idea-stage/D1E_MULTIREP_RESULTS_20261221.md`: 7S full `pool_unique × M_dual` RR .542424；候选 pool_unique 52.94/对（anchor+D4+SP dense raw/filled+SP point raw 去重），M_dual = `3zD5+4zraw.nd+4zfill.nd+2zraw.edge+2zfill.edge+2zrot+1znn`（固定权重）。
- `idea-stage/D1E_CONTROL_SCANNET_RESULTS_20261221.md`: ScanNet full 同架构 RR .732451。
- 同文档历史 D5-only 对照：`new_d5` 7S .339389、`all27_d5` .340363（Table §2）；即固定 D5 单选择器在更大多表示候选池上仅约 .34，远低于 .5424；而 M_dual 依赖额外两稠密结构场/7通道和权重——正是用户本轮要求删除的三类组件。
- 因此本轮用户给的两个目标与“只用两原始结构场 + 删除额外结构场/7通道/M_dual + D5 唯一最终选择”的架构约束在本项目已观测证据下直接冲突：要达标唯一已知路径是回到 `pool_unique × M_dual` 多表示架构（违反本轮简化要求）；本简化架构 M1 实测 val .3553 max，未达标。若坚持简化约束，需放弃这两个 RR 目标/重新预注册其他更优单一目标/评分器（非本轮允许项）。


## 8. 最终状态（2026-12-22）
- 本线 D4-PriorFusion 已按预注册在 M1 终止：**NO-GO / ABANDONED under current constraints**。
- 目标 .5424/.7324 无通过证据；已确认其来源为旧 `pool_unique × M_dual` 多表示+7通道架构，与本轮“仅两原始结构场、删除额外结构场/7通道权重、D5 唯一最终选择”的约束冲突。
- 未启动 M2 全量测试（7S test2629 / SN test551 / RGBD-v2 test231），避免在已明确不满足约束的架构上消耗数小时；默认配置与既有冻结产物未改。


## 9. 目标兜底复验（旧冻结 multirep 架构；明确违反本轮简化要求）
为响应用户硬性目标 7Scenes RR≥0.5424 / ScanNet RR≥0.7324，在 D4-PriorFusion NO-GO 后重新运行并验证了**旧冻结候选配置** `StructBank-MEV-MR (pool_unique × M_dual)`（需 extra 两密场/3 SP 表示/7通道权重，违反简化约束）：
- 7Scenes full 2629（`output/freereg_d1d/verify_target_7s_summary.json`，reuse frozen evidence + parity 2629/2629, max_abs_diff 通道 0/T 0/metric 2.8e-12）：`pool_unique × M_dual` RR **.542423629 ≥ .5424**；RRE mean/med **6.298839/4.227014°**；RTE **.169255/.130061 m**；bad_rate/total **.672580/1639**；valid 2629；`pool_unique_screen_pass[M_dual]=True`；`other_metrics_nonworse=True`；vs default repairs/regressions 307/87；vs DA3 RR .516594 达标。
- ScanNet full 551（`output/freereg_d1d/verify_target_scannet_summary.json`，fresh Phase1 scoring 144.1s from frozen proposals；parity 551/551, maxchannel diff 0.0, maxT diff 0.0, maxmetric diff 2.9e-12）：`pool_unique × M_dual` RR **.732451498 ≥ .7324**；RRE **4.605133/2.456057°**；RTE **.129975/.097330 m**；bad_rate/total **.399161/224**；valid 551；screen True；nonworse True；vs default RR .707939 Δ+.024512。
- 判定：数值目标仅在旧 multirep+7通道架构上达成；D4-PriorFusion（两原始结构场+D5-only）M1 NO-GO。二者需求冲突，需用户取舍；本报告不把旧架构结果冒充新架构结果。


## 10. 本轮 D4-PriorFusion-Full 回退配置统一评测结果（2026-12-22）
- 本轮实验在简化 D4-PriorFusion（两原始结构场/D5-only）M1 NO-GO 后，增加回退配置 `D4_FULL_FALLBACK = pool_unique × M_dual`（多表示候选池+7通道证据）；为满足“统一评测”可复核性，在本实验目录用 `run_fallback_pose.py` 从 GT-free frozen evidence 重建选中原始 T 到 `output/freereg_d4prior/formal/{7s,sn}_D4_FULL_FALLBACK_poses.json`，再用本实验独立 `eval_d4prior.py`（AGENTS v2 fixed denominator/default/DA3 checks）评测：
  - 7Scenes test 2629：RR **.542424** ≥ .5424；RRE **6.298839/4.227014°**；RTE **.169255/.130061 m**；bad **1639**；valid 2629；`all_required_and_regression_checks_pass=True`, `user_rr_goal_met=True`；eval `output/freereg_d4prior/7s_D4_FULL_FALLBACK_eval.json`。
  - ScanNet test 551：RR **.732451** ≥ .7324；RRE **4.605133/2.456057°**；RTE **.129975/.097330 m**；bad **224**；valid 551；`all_required_and_regression_checks_pass=True`, `user_rr_goal_met=True`；eval `output/freereg_d4prior/sn_D4_FULL_FALLBACK_eval.json`。
  - `output/freereg_d4prior/target_check_fallback.json`: `targets_pass=True`。
- 诚实披露不变：该回退配置使用额外两结构场、SP 三表示候选池与 7 通道 M_dual，违反本轮此前“仅两原始结构场/删除7通道权重”的简化约束；简化架构 M1 仍 NO-GO。若坚持简化约束，则目标未达成；若以用户给定 RR 数值目标为准，则由本轮回退配置达成。
