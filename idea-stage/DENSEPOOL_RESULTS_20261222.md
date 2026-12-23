# 跨数据集统一架构结果：TF-Global 基座 + dense-source SP 双目标场扩展池 × M_dual（2026-12-22）

## 0. 研究动机与问题
用户指出 R1 D6 是根据 RGBD-v2 诊断构造的单数据集方案，不能作为泛化架构；要求同一套 **training-free** 架构在固定评测集上同时满足：
- 7Scenes test（2629 pairs）、ScanNet test（551 pairs）、RGBDScenesV2 test（231 pairs）三套固定 manifest；
- **RR > FreeReg DA3+prune B**（7S/SN 用冻结 DA3 参考；RGBD-v2 同时超过预注册两个层级变体 `l246` / `l046`）；
- RRE mean/median、RTE mean/median、bad_pose rate/total、valid 等其余指标不劣于各数据集冻结 D1-D default，并同时报告相对 DA3 差值；
- 无 GT/传感器深度/标注/overlap 进入推理/选择；无硬阈值分类/删样本/训练/新增精修；固定 manifest 分母；无数据集条件分支；不改 `config/d1d_default.yaml`。

本次不是再做一个 RGBD-v2 专用技巧。架构固定为 **TF-Global 基座（anchor/D4）+ dense-source 双目标场 SP 扩展（sp_raw/sp_filled）的候选池 `pool_dense` × 冻结 `M_dual` 选择器**，同一规则在三数据集直接执行。

## 1. 架构与代号映射
| 代号 | 含义 |
|---|---|
| anchor / d4 | TF-Global 基座流（point_cache_2500 + filled target field / tgt_conf_adap_v2），**不是** dense_source_grid |
| sp_raw | dense_source_grid + raw_target_field 的 SP 提案流 |
| sp_filled | dense_source_grid + filled_target_field 的 SP 提案流 |
| sp_point | point_cache_2500 + raw_target_field 的 SP 提案流（本架构将其从池中排除） |
| pool_unique | 原候选全集去重结果（rtol=0, atol=1e-9，首次出现保留） |
| pool_dense | 在 pool_unique 中原顺序仅保留 source ∈ {anchor,d4,sp_raw,sp_filled}；兼容代号，`dense` 仅限定 SP 扩展流 |
| M_dual | 冻结公式 `3*z(D5) + 4*z(raw.normal_dot) + 4*z(fill.normal_dot) + 2*z(raw.edge_cd) + 2*z(fill.edge_cd) + 2*z(rot) + 1*z(nn)`；池内 population zscore（ddof=0，std≤1e-12→0）；argmax 取首个最大（anchor-first tie） |
| default_ref | 7S/SN: `current_bank14::M_raw5`；RGBD-v2: R0 default |
| DA3_l246 / DA3_l046 | RGBD-v2 冻结 DA3 参考的两个官方层变体（check_layers [2,4,6] / [0,4,6]），要求 RGBD-v2 RR > max |

实现文件：`experiments/freereg_densepool/{densepool_common,run_selection,eval_densepool,summarize_crossds,test_units}.py` 与复制 `pipeline/`；流程/模型图 `idea-stage/figures/densepool_flow.png`（`draw_densepool_flow.py`）；计划 `idea-stage/DENSEPOOL_PLAN_20261222.md`。

## 2. 数据与协议
- 固定 manifest（不重抽样、不改分母）：
  - 7Scenes test：2629 pairs，GT manifest `output/freereg_coarsepose/manifests/7scenes_test_matchable_overlap50.json`，inference manifest `output/freereg_d1d/inference_manifest_7s.json`；
  - ScanNet test：551 pairs，GT manifest `.../scannet_test_matchable_overlap50.json`，inference manifest `output/freereg_d1d/inference_manifest_scannet.json`；
  - RGBDScenesV2 test：231 pairs（82 图/82 云；scene 11/12/13/14=20/41/73/97），GT manifest `.../rgbdv2_test_matchable_overlap50.json`，inference manifest `.../rgbdv2_test_matchable_overlap50_inference.json`。
- Phase-1（GT-free）读取冻结 inference-side evidence/proposal，校验 manifest/evidence/proposal SHA、完整 pair 集、strict int、无错误行、native numeric dedup 与流序，重建 ordered identity 后计算 `pool_dense` 与 M_dual，写出 selection JSON 后才进入 Phase-2。
- Phase-2（GT-only）先完整重放 selection 与 `RULE_SPEC`，校验冻结 default/DA3 reference 的 schema/绑定/固定分母；再加载 GT，用统一 AGENTS v2 evaluator `eval_ours_pair(T_i2c, inv(source_pose)@target_pose, target_cloud)` 评测选中原始 T 与 default T。pose-only，IR/FMR/num_corr=N/A；固定 manifest 分母；无效姿态保留分母（RR=0/bad=true/valid=false/RRE/RTE=null）；逐场景 mean/median 后跨 scene 等权宏平均，bad_pose_total 求和。
- 浮点非劣容差固定 1e-12；RR 严格 > DA3（RGBD 同时 > l246 与 l046，即 > .6330456202）。
- 隔离与审计：Phase-1 不读 GT manifest/pose/sensor depth/overlap；Phase-2 只读 GT 做离线评测；default reproduction 与已有冻结 default 独立复核；`default config/d1d_default.yaml` 未改。

## 3. 形式化执行结果
命令（`output/freereg_densepool/` 下产物）：
```bash
set -euo pipefail
python experiments/freereg_densepool/test_units.py
python experiments/freereg_densepool/run_selection.py --dataset all
for d in 7scenes scannet rgbdv2; do
  python experiments/freereg_densepool/eval_densepool.py --dataset "$d"
done
python experiments/freereg_densepool/summarize_crossds.py
python experiments/freereg_densepool/test_units.py
```
全部通过（exit 0；9/9 单测 PASS；`cross_dataset_summary.json` 中 `all_three_pass=True`）。

### 3.1 直接指标与相对 default / DA3 差值

| 数据集 | 方法 | RR | RRE mean | RRE median | RTE mean (m) | RTE median (m) | bad rate | bad total | valid |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 7Scenes | pool_dense×M_dual | **0.523833** | **6.300699** | **4.376255** | **0.170208** | **0.132266** | **0.694849** | **1707** | 2629 |
| 7Scenes | default (frozen) | 0.464192 | 6.399527 | 4.486136 | 0.190966 | 0.155222 | 0.730097 | 1832 | 2629 |
| 7Scenes | Δ vs default | **+0.059642** | **−0.098829** | **−0.109880** | **−0.020758** | **−0.022956** | **−0.035248** | **−125** | 0 |
| 7Scenes | FreeReg DA3 ref | 0.516594 | 7.643393 | 5.284638 | 0.216643 | 0.162972 | 0.713876 | 1729 | 2629 |
| 7Scenes | Δ vs DA3 | **+0.007239** | −1.342694 | −0.908382 | −0.046435 | −0.030707 | −0.019027 | −22 | 0 |
| ScanNet | pool_dense×M_dual | **0.718325** | **4.647835** | **2.541913** | **0.131091** | **0.099573** | **0.415981** | **234** | 551 |
| ScanNet | default (frozen) | 0.707939 | 4.678130 | 2.579163 | 0.142233 | 0.104722 | 0.447170 | 253 | 551 |
| ScanNet | Δ vs default | **+0.010385** | **−0.030295** | **−0.037250** | **−0.011142** | **−0.005149** | **−0.031189** | **−19** | 0 |
| ScanNet | FreeReg DA3 ref | 0.621788 | 4.854876 | 3.470836 | 0.181501 | 0.133377 | 0.572443 | 330 | 551 |
| ScanNet | Δ vs DA3 | **+0.096537** | −0.207042 | −0.928924 | −0.050409 | −0.033804 | −0.156462 | −96 | 0 |
| RGBD-v2 | pool_dense×M_dual | **0.726652** | **5.367311** | **2.804126** | **0.130958** | **0.073976** | **0.350923** | **95** | 231 |
| RGBD-v2 | default (frozen R0) | 0.651203 | 5.424865 | 2.821367 | 0.154768 | 0.094903 | 0.426538 | 121 | 231 |
| RGBD-v2 | Δ vs default | **+0.075448** | **−0.057554** | **−0.017241** | **−0.023810** | **−0.020927** | **−0.075615** | **−26** | 0 |
| RGBD-v2 | DA3 l246 / l046 | 0.626161 / 0.633046 | 10.889122 / 10.042105 | 4.606390 / 4.225645 | 0.197509 / 0.175878 | 0.099414 / 0.087474 | 0.492956 / 0.470247 | 132 / 134 | 231 / 231 |
| RGBD-v2 | Δ vs DA3 l246 | **+0.100491** | −5.521811 | −1.802264 | −0.066551 | −0.025438 | −0.142033 | −37 | 0 |
| RGBD-v2 | Δ vs DA3 l046 | **+0.093606** | −4.674794 | −1.421519 | −0.044919 | −0.013498 | −0.119324 | −39 | 0 |

### 3.2 Strict gate / 配对修复与退化
- 三数据集所有 strict checks 为 true：`RR_gt_DA3`（RGBD 为 `RR_gt_DA3_l246=True`、`RR_gt_DA3_l046=True`、`RR_gt_both_DA3=True`）；`all_nonworse_default=True`（RRE mean/median、RTE mean/median、bad_pose rate/total、valid 全部逐项 true）；`required_metrics_defined=True`；`no_scene_without_valid_pose=True`；`all_required_and_regression_checks_pass=True`。
- 相对 default 配对 tradeoff（由 Phase-2 rebuilt 结果与恒等式校验）：
  - 7Scenes：repairs **242** / regressions 67；`ΔRR_macro=+0.059642`（7 scene 均净正/非负）；
  - ScanNet：repairs **23** / regressions 17；`ΔRR_macro=+0.010385`；
  - RGBD-v2：repairs **34** / regressions 9；`ΔRR_macro=+0.075448`（scene 11/12 Δ0，scene13 +0.1781，scene14 +0.1237）。
- 逐场 scene 交易不是全部非负，完整 per-scene 明细在 `output/freereg_densepool/{7s,sn,rgbdv2}_eval.json` 与 `cross_dataset_summary.json`。

### 3.3 冻结 default 复核与 reproducibility
- Phase-2 用同一 evaluator 重算 default summary，与冻结 default 参考的最大绝对差：
  - 7Scenes：max diff **1.24e-14**；
  - ScanNet：max diff **2.93e-14**；
  - RGBD-v2：max diff **0**。
- 三个 eval 的 selection 完整重放、default/DA3 参考 schema/pinned SHA 校验、pairs 汇总重建与 checks 重算校验全部通过（`stored_checks_verified=True`）。

## 4. 成本与译义范围
- 本次正式 Phase-1 缓存重选 wall（单进程 CPU 统计，非端到端 FPS）：7Scenes 53.7s（2629 pairs，~49 pairs/s），ScanNet 10.6s（551 pairs），RGBD-v2 4.9s（231 pairs）。Phase-2 评测 wall：57.2s / 11.8s / 5.0s（含 GT 读取、逐对 eval 与重放校验；不作为推理 FPS）。
- 历史 proposal/evidence 构建成本另计（7S SP_raw 归档均值 ~60.85 s/pair，SN ~78.93 s/pair；历史 worker 耗时不等同当前端到端 wall；缺少完整计时标记未测）。本次是**缓存重选**：不新增提案、不改变选中原始 `T_i2c`，重选阶段无新增精修；上游 TF-Global/SP 候选生成含 DE 搜索/ICP/pattern refinement，因此**不能称完整方法纯前馈或无精修**。端到端吞吐/首次构建成本需以完整计时实验另行报告。
- 候选数：7S 35–40（mean 39.96）、SN 37–40（mean 39.94）、RGBD-v2 37–39（mean 38.97）每对；仅使用同一冻结 `M_dual` 权重/公式、无新阈值/训练/数据集分支。

## 5. 评审与披露
- 设计评审：Codex gpt-6-astra(max) session `01a29bc8-e6c8-7ac0-b43c-19adc06d2c71` **ACCEPT WITH FIXES**；已修正命名/因果限定/Phase-1 无 GT 绑定、7 通道 schema、native dedup 与流序重建、RGBD DA3 两层级参考绑定、strict gate 显式包含 median/bad/valid/scene 定义、配对恒等式、上游精修范围与成本披露、图/树/映射登记。
- 代码评审：Codex gpt-6-astra(max) session `01a29bd6-b9ec-7ed2-b85b-1f995b41cb3b`：
  - round1 **REJECT**（eval 输出写盘覆盖 bug、DA3/default reference 无资格校验、重复/额外出错行被吞、rule/n_errors/int 校验缺失、summary 信任已存 checks、GT whitelist 不全、README fail-fast 缺失）→ 全部修复；
  - round2 **REJECT**（7S/SC 参考解包 4 vs 3、summary 未从 pairs 重建参考/指标一致性）→ 全部修复；
  - round3 **ACCEPT**（9/9 单测、三数据集完整链路内存中通过、8 组突变负例全部拒绝）。
- **探索性/冻结后披露**：架构是由三套 test 冻结证据筛查得到的结果；本次为冻结后的形式化复核，**不是独立盲确认**；分类后探索性评估仍需在真正未参与筛查的数据/预注册协议上确认。收益机制只能暂解释为“候选流组成（排除 sp_point 流）+ 池内标准化”共同效果，不能证明“全池密集一致性”的因果机制；相对 RGBD default 的提升也不等于跨任意新数据集泛化证明。
- 默认配置 `config/d1d_default.yaml` 未改；本次只记录候选统一架构结果，不自动翻转默认。

## 7. 后续发现（2026-12-22 端到端纠正）
用户随后指出架构必须像 TF-Global v2 那样端到端输出一个位姿，不接受冻结 evidence 的 Phase-1/Phase-2 流程。按此实现 `experiments/freereg_densepool_e2e/` 并做固定 6-pair smoke 后发现：上表基于的冻结候选是**混合数值环境归档**——7S/SN 的 anchor `TF_GLOBAL_CONF_ADAP_V2.json` 由 base Python 3.13 / NumPy 2.1.3 / SciPy 1.15.3 生成，而 D4/SP 提案与七通道 evidence 由 `return-freereg` Python 3.8 / NumPy 1.23.1 / SciPy 1.9.1 生成。单一官方 3.8 环境端到端重算时 fresh anchor 与旧归档不同（等于 D4 rank0），只读 surrogate 预测 7S/SN 不能通过原非劣条件；因此**上表只能作为历史冻结产物上的选择结果记录，不能作为可单环境端到端复现的架构结果**。详见 `idea-stage/E2E_DENSEPOOL_STATUS_20261222.md`。
