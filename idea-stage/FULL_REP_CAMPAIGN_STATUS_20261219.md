# 全量 representation 对比 campaign（7Scenes 2629 + ScanNet 551，3 组合）

状态：**已完成**（2026-12-19 20:51 → 2026-12-20 07:28；canonical env return-freereg py3.8.5 / NumPy1.23.1 / SciPy1.9.1 / OpenCV4.3.0，OMP/OPENBLAS/MKL=1）。结果完整性与对比见 `FULL_REP_COMPARE_RESULTS_20261220.md`。

## 目标
对用户选定的 3 个组合，在 7Scenes(2629对/7scene) 与 ScanNet(551对/31scene) 全量 manifest 上生成完整 D4+SP 候选并运行统一 v2 对比：
1. `dense_grid+raw` = dense_source_grid + raw_target_field（representation proxy）
2. `dense_grid+filled` = dense_source_grid + filled_target_field（canonical 重建）
3. `point2500+raw` = point_cache_2500 + raw_target_field（representation proxy）
对手为历史归档 `TF_GLOBAL_CONF_ADAP_V2.json`（同一 evaluator 重算，按 `compare_*_conf_adap_v2.json` 全量逐对校对协议）。

## 为什么需要先跑全量候选
- 7Scenes 全量 D4 13 槽候选不存在（旧任务被停，无 full JSON）；ScanNet D4 551 对已有 `tf_candidates_scannet551.json`（551/551 coverage）。
- 3 个 SP representation 全量候选均未生成。测定当前有效 CPU 约 12 核（16 jobs），单对 SP 约 20–36 CPU 秒；全量 3×(2629+551)=9540 对 SP + 2629 对 D4 预计需要数小时。
- 因此本轮先实现并启动可续跑分块 campaign；全部候选完成后自动执行全量 evaluator，再输出与 TF-Global V2 的对比报告。

## 代码/产物
- 全量 evaluator：`experiments/freereg_swapview/eval_full_representation_compare.py`（dev56 smoke 通过：3 variants 匹配 matrix 指标，baseline compare 协议通过）。
- 分块续跑 campaign：`experiments/freereg_swapview/run_full_representation_campaign.py`（64 pairs/chunk, 16 jobs；已完成的 chunk 文件存在即跳过；缺失/未完成自动重跑）。
- manifests/chunks：`output/freereg_swapview/full_campaign/manifests/{7scenes,scannet}/chunk_XXX.json`
- chunk outputs：`output/freereg_swapview/full_campaign/chunks_out/<task_key>/chunk_XXX.json`
- logs：`tmp/full_campaign_driver.log`、`output/freereg_swapview/full_campaign/logs/*.log`
- 最终产物（均已完成，7S 2629/SN 551, 0 error；evaluators both evaluation_complete=True, baseline protocol passed）：
  - `output/freereg_swapview/tf_candidates_7s_full.json`
  - `output/freereg_swapview/structural_full_7s_rep_dense_grid_raw.json`
  - `output/freereg_swapview/structural_full_7s_rep_dense_grid_filled.json`
  - `output/freereg_swapview/structural_full_7s_rep_point2500_raw.json`
  - `output/freereg_swapview/structural_full_scannet551_rep_dense_grid_raw.json`
  - `output/freereg_swapview/structural_full_scannet551_rep_dense_grid_filled.json`
  - `output/freereg_swapview/structural_full_scannet551_rep_point2500_raw.json`
  - `output/freereg_swapview/full_eval_7s_rep3_vs_tfglobal.json`
  - `output/freereg_swapview/full_eval_scannet_rep3_vs_tfglobal.json`

## 完成判据/注意事项
- 全量 manifest 固定分母；候选契约/选择/GT评测/基线协议逐对校验；`evaluation_complete=True` 且 0 eval error 才宣布可报告；若出现 contract failure 保留分母并如实报告。
- 不调参、不挑组合；3 组合全部报告。历史 baseline 是 archive input，新 SP 使用 canonical rebuilt representations；历史 cache 与 canonical rebuild 差异已披露。
- dev56 探索结论不能当独立确认；全量 7Scenes 包含 dev56 审计样本。
