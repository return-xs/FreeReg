# D1-A 独立确认实验计划：7Scenes val 322 对（2026-12-20，冻结后未见 GT 评测）

## 动机与独立性
外部评审指出：正式全量 7S/SN 上扫描规则族与权重后选定 `zadd pair_ms λ=0.1`，存在探索性选择偏差，不能以同一数据复跑作为无偏确认。为满足“真正未参与规则选择的确认性证据”，采用已有但从未被 D1-A 规则搜索/特征提取/正式全量使用的 **7Scenes val_subset300_overlap50（322 对，7 scene；pair/image/cloud 与 test 2629 零交集）**。方法、常数、特征公式与评测协议已在冻结后才接触该 val 集；不因 val 结果修改方法或常数（若失败则如实报告失败/方案不可用）。

## 冻结流程（training-free，无 GT 进推理）
1. val 输入：从 `output/freereg_coarsepose/tfopt_dev/da3` 读取 244 张源 DA3 深度；target cloud 来自 val manifest；结构缓存用与 test 冻结定义相同的 canonical builder 构建（源 `build_structural_cloud`；目标 `build_rendered_target_field`；P/NP/wP，无 GT）到独立目录 `output/freereg_swapview/d1a_val_confirm/base`。注意历史 test 归档缓存为旧存档，builder 复算显示源 P 完全一致、`NP/wP` 最大差约 4e-4/9e-4；目标 P 完全一致、`wP` 最大差约 .1855（负例 maxdiff .1856；权重和 903.81 vs 900.14，旧实现/参数细节尚无归档可精确复原），**不能声称与历史 archive 字节级同实现**；当前 canonical builder 的版本、全部参数、环境与 490 个缓存文件 sha256 已写入 `cache_manifest.json` 并由 evaluator approved spec 校验；val 上新 anchor、T0、D1-A 共享同一套当前 builder 缓存，比较公平；结果仅确认该冻结 canonical-builder 流程。
2. 冻结 anchor：在 val 上运行 TF-Global V2 default solver（`seeds=(0,1), stage2_top=4`, `target_dir=structural_cache/tgt_conf_adap_v2`, 其余默认）得到每对 anchor 原始 T（不是 GT）。
3. 冻结 SP proposals：在 val 上运行同一 `run_structural_prior.run_one`（representation `dense_source_grid + raw_target_field`, proxy `representation`, rng_mode `independent`, 13 槽/underfill 合法），生成与正式实验同契约的候选 bank。
4. 冻结 selector：与正式实验完全相同 `d1a_rotation_selector`（D5 channel + 多尺度法向 zadd λ=0.1；无 GT/训练/阈值分类/精修；输出原候选 T；`d1a_rotation_selector.py` 不再修改）。历史 T0 参考 = 同一 bank 的 D5 top1（从 anchor+SP 在 evaluator 同 bank 重算）。
5. 离线评测：统一 AGENTS v2；固定 322 分母；**正式验收同时要求** vs T0 的 ΔRR≥0、ΔRRE_mean/median<0、ΔRTE_mean/median≤0、valid 不减少，以及 vs 新生成 TF-Global V2 anchor baseline 的 RR/RRE mean/median/RTE mean/median 非劣化；同时满足完整性/零错误/baseline protocol 检查/有效位姿保护。baseline protocol 检查使用独立调用官方 `eval_agreement_v2.eval_ours_pair` 生成的 val compare JSON（不是假装历史归档）。输出 `output/freereg_swapview/val_confirm_d1a_rotation.json`。

## 产物与流程图
- 流程图 PNG：`idea-stage/figures/d1a_val_confirmation_flow.png`（脚本 `draw_d1a_val_confirmation_flow.py`）：展示 GT-free 输入→缓存/候选生成→冻结 D1A 推理→离线评测，不显示训练。
- 代码：`experiments/freereg_swapview/run_d1a_val_confirm.py`（artifact stages: caches/anchor/sp）、`eval_full_d1a_rotation.py`（增加 approved val-confirm scenario 锁定输入指纹与独立评测；selector 不变）。
- 结果/结论：`output/freereg_swapview/val_confirm_d1a_rotation.json`、`idea-stage/D1A_VAL_CONFIRMATION_RESULTS_20261220.md`。**首次查看 val 指标前冻结**生成器/评分依赖/全部实参/环境/缓存身份（cache_manifest sha256 纳入 approved inputs）与 selector/evaluator 代码 hash；只做一次正式 val 评测；不看结果调参。若 val 满足验收：仅称“冻结 D1-A 在未参与规则选择的 7Scenes val322 上通过单次预声明验收；7S/SN 原全量仍为探索性证据”，不称已独立确认 ScanNet 或双数据集泛化。若有效评测失败：如实记录“冻结 D1-A 未通过独立确认”，不据 val 调参后沿用标签；若契约/执行错误：确认未完成不计通过。
- 历史用途披露：`tfopt_dev` 曾用于早期 TF-Global 优化实验，故 val322 不是整套上游方法从未见过的数据；但对本次冻结 D1-A 的规则搜索/特征提取/正式全量选择完全未参与（pair/image/cloud/序列均零交集），作为 D1-A 规则的独立确认。
