# D1-A 独立确认结果：7Scenes val 322 对（冻结后单次正式评测，2026-12-20）

## 研究动机与确认性质
外部评审要求：在正式全量 7S/SN 上选择规则/超参属于探索性，必须提供真正未参与 D1-A 规则选择的确认性证据。本实验在方法/常数/代码冻结后，对从未出现在规则搜索、特征提取或正式全量(2629/551)中的 `7scenes_val_subset300_overlap50`（322 对，7 scene；pair/image/cloud 与 test 零交集）执行**一次性**预声明确认评测；未查看 val 指标后修改任何参数/阈值/常数。

预先声明的通过条件（同时相对 T0 与新建 TF-Global V2 anchor baseline）：
- 相对 T0（同一 bank 的 D5 top1）：ΔRR≥0、ΔRRE_mean<0、ΔRRE_median<0、ΔRTE_mean≤0、ΔRTE_median≤0、valid 不减少、D1-A 所有 pair 有效；
- 相对新生成 TF-Global V2 anchor baseline：RR、RRE mean/median、RTE mean/median 不劣化 + valid 不减少；
- 协议完整性：固定 322 分母、0 eval errors、0 契约失败、baseline protocol passed（与独立用 `eval_agreement_v2.eval_ours_pair` 生成的 compare JSON 逐对一致）、bank 成员校验通过；GT 仅离线评测，推理无 GT/无训练/无阈值分类/不改输出 T。若失败则记录未通过、不得据 val 调参；本次结果**通过**。

## 确认配置与缓存冻结
- 输入：val manifest sha256 `d2ce0809...`；源 DA3 244 个（tfopt_dev，无 GT）；target cloud 246 个；缓存 base `output/freereg_swapview/d1a_val_confirm/base`，490 个缓存文件 sha256 全部锁定于 `cache_manifest.json`（sha256 `aeec5497...`，evaluator `_verify_cache_manifest` 实测 490/490 通过，0 mismatch）。
- 缓存 builder：源 `build_structural_cloud(seed=1,stride=4,maxpts=2500)`；目标 `build_rendered_target_field(radius=None,conf_ratio=3.5,conf_floor=0.5,stride=4,maxpts=2500,seed=1)`；参数/环境记录在 cache_manifest。诚实披露：历史 test 归档缓存与当前 canonical builder 复算在 test 上 P 完全一致，源 NP/wP 最大差约 4e-4/9e-4，目标 P 一致但 wP 最大差约 .186（和权重 903.81 vs 900.14）；历史 builder 精确版本未归档，不能称字节级同实现。val 上新 anchor、T0、D1-A 共享同一套当前 canonical 缓存，比较公平；本结果确认的是该冻结 canonical-builder 流程。`tfopt_dev` 早期曾用于 TF-Global 优化实验：故 val 并非整套上游方法从未接触，但对冻结 D1-A 规则搜索/特征提取/正式选择完全未用，作为 D1-A 规则的独立确认。
- 候选生成（GT-free）：新 TF-Global V2 anchor（`solve_continuous(seeds=(0,1),stage2_top=4)`, target_dir tgt_conf_adap_v2；322/322 无 error；sha256 `55c7f46c...`）；新 SP proposals（同一 `run_structural_prior.run_one`，dense_source_grid+raw_target_field，proxy=representation，rng=independent；322/322 无 error，候选 12–13/对，underfill 2 对；sha256 `15ea9ab4...`）。
- baseline compare JSON（独立调用官方 `eval_agreement_v2.eval_ours_pair` 从 anchor records 生成）：322/322 checked，all passed；sha256 `a76c1ef4...`。
- 冻结 selector/evaluator 代码 hash 与 selector contract 记录在 val result JSON；会话只执行一次正式 val 评测（`output/freereg_swapview/val_confirm_d1a_rotation.json`，日志 `output/freereg_swapview/d1a_val_confirm/eval_val_confirm.log`）。

## 正式结果（scene-macro，固定分母 322；evaluation_complete=True, n_eval_errors=0, contract_failures=0, baseline_compare_status=passed, bank_membership passed, acceptance_pass=True, failed_checks=[]）
| 方法 | RR | RRE mean° | RRE median° | RTE mean m | RTE median m | bad | RRE<5 | RRE<10 | valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 新 TF-Global V2 anchor baseline | .355272 | 7.538328 | 4.535772 | .226692 | .174599 | 271 | 192 | 298 | 322 |
| Anchor-D5 D5-top1 T0（同 bank） | .357151 | 6.665924 | 4.523846 | .214473 | .173078 | 268 | 195 | 301 | 322 |
| **D1-A rotation（冻结）** | **.362206** | **6.618223** | **4.439836** | **.213333** | **.172477** | **266** | **199** | **301** | 322 |

- D1-A − T0：ΔRR **+.005054**，ΔRRE mean **−.047701°**，ΔRRE median **−.084010°**，ΔRTE mean **−.001140 m**，ΔRTE median **−.000601 m**，Δbad **−2**；全部预声明 checks true；valid 322/322，共同有效敏感性 322/322 passed。
- D1-A − 新 baseline：ΔRR **+.006934**，ΔRRE mean **−.920105°**，ΔRRE median **−.095936°**，ΔRTE mean **−.013360 m**，ΔRTE median **−.002122 m**，Δbad **−5**；全部 vs baseline checks true。
- 选择统计：D1-A anchor 310 / SP 12；T0 anchor 317 / SP 5；switches vs T0 = 9（anchor→SP 8，SP→anchor 1）；underfill 2；SP candidates 12–13；无负权重抽样对。逐 pair vs T0：连续 RRE 7 better / 2 worse / 313 tie；RR 2 better / 0 worse / 320 tie；RTE 6 better / 3 worse / 313 tie；RRE<5 count 199 vs 195（阈值计数仅描述）；RRE<10 301 vs 301。逐 pair vs baseline：RR 3/0/319，RRE<5 7/0/315，RRE<10 3/0/319。
- 逐 scene 风险 vs T0：最坏 `redkitchen` ΔRRE_mean +.014607°、ΔRTE_mean +.000399 m、ΔRR 0；`fire`/`heads` 不变；其余 scene RRE 改善（如 `chess` −.071245°）。完整逐 scene/逐对诊断：`output/freereg_swapview/d1a_val_confirm_analysis.json`。
- 计时：选择评分仅 wall 4.51 s（12 jobs，mean .154 s/pair，median .160 s/pair），不含 GT-free 缓存/anchor/SP 构建（caches 11.5 s + anchor 157.9 s + SP 1552.0 s）与离线评测；非端到端 FPS。

## 结论与边界（按预声明表述）
- **通过**：冻结 D1-A 在未参与 D1-A 规则选择的 7Scenes val322 上通过预声明的单次确认验收（相对同 bank T0 与新建 TF-Global V2 anchor baseline 均非劣且 RRE 改善）。这提供了对 D1-A 规则的独立于探索集的新证据。
- **限制**：仅 7Scenes val（同场景新序列/新点云，且上游早期 TF-Global 优化曾用 tfopt_dev，不能称整套上游从未见）；**7Scenes test2629 与 ScanNet test551 的原全量结果仍是探索性证据**，不能宣称已独立确认 ScanNet 或双数据集泛化。缓存使用当前 canonical builder（与历史归档 wP 有微小差异，见上）。结果来自一次预声明单次评测；不再据此调参或继续扩大结论。

## 最终外部复核（2026-12-20）
- Codex `gpt-6-astra` max（thread `01a2923c-08f9-7ee1-a806-0fd427ce7a92`）最终 **ACCEPT**：认可冻结 D1-A 在未参与该 selector 规则/超参选择的 7Scenes val322 固定 bank 上通过单次预声明验收，以及边界限定；独立复核确认 9 项测试、490 缓存 hash、四份报告方法身份一致、644 次 T0/D1-A 输出均为原 bank 成员、固定分母/宏平均/common-valid/switch 统计一致。
- 非阻断 MINOR 记录：计划旧措辞/通用 `t0_reference` 文案仍偏“历史参照”（实际结构化状态 `not_applicable_new_split`）；cache_manifest 无 builder 源码 hash，追加事后审计 `output/freereg_swapview/d1a_val_confirm/cache_builder_source_audit_POSTHOC.json`（不改冻结产物）；val 图已重画真实依赖边；测试字段文案已修正。未修改冻结 selector/evaluator，也未重跑正式 val。
- 接受的限定结论：**在未参与该 selector 规则及超参数选择的 7Scenes val322 固定候选 bank 上，冻结 D1-A 通过一次预声明 scene 宏平均验收：相对同 bank T0 改善 RRE mean/median，RR/RTE 不劣化，同时相对新生成 TF-Global anchor 非劣。** 这是该缓存实现与固定 bank 条件下的规则确认；上游曾接触该 val；不是逐 pair/逐 scene 非劣保证，也不是统计显著性/独立 ScanNet 泛化证明；9 对切换中 2 对 RRE 变差、redkitchen 局部退化已披露。
