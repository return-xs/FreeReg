# freereg_d6 — RGBDScenesV2 R1 D6 Source-View Visibility-Consistent Structural Likelihood (H-NAT1)

计划：`idea-stage/RGBDV2_R1_D6_PLAN_20261222.md`（设计评审 ACCEPT WITH FIXES 已修入 v2）。
图：`idea-stage/figures/rgbdv2_d6_flow.png`（`draw_rgbdv2_d6_flow.py`）。
R0 结果：`idea-stage/RGBDV2_R0_RESULTS_20261221.md`（R0 default RR 0.6512031509949333）。
该目录包含复制 `pipeline/` 与完整 D6 模型结构代码：
- `d6_sourceview.py`：D6 连续源视角结构似然（固定常数 `D6_CONSTANTS`；8 个预注册方法 `D6_METHODS`）
- `d6_binding.py`：D6 选择/分数/argmax/pose/bank 绑定验证（GT-free）
- `run_d6_rgbdv2.py`：Phase-1 GT-free 在冻结 231 对 + 同一冻结 B14 bank 上计算 primary/消融/对照并保存
- `eval_d6_rgbdv2.py`：Phase-2 绑定校验后读取 GT，统一 AGENTS v2 固定 231 分母，paired vs R0 default
- `test_d6_units.py`：3/3 合成测试（公式/消融/零支持/边界/绑定拒绝/eval helper）

## 约束
training-free；推理/选择无 GT/传感器深度/标注/overlap；不扩池（同一冻结 B14 = anchor + ≤13 交错去重 D4/SP_raw）；无 z-score 手调权重；无硬阈值分类/删样本；不改默认 `config/d1d_default.yaml`；R1 基于 R0 GT 诊断选择方向→探索性验证。

## 运行
```bash
PY=/mnt/nvme0n1/anaconda3/envs/return-freereg/bin/python
$PY experiments/freereg_d6/test_d6_units.py
$PY experiments/freereg_d6/run_d6_rgbdv2.py \
  --anchor output/freereg_coarsepose/rgbdv2/TF_GLOBAL_CONF_ADAP_V2.json \
  --d4 output/freereg_swapview/tf_candidates_rgbdv2.json \
  --sp-raw output/freereg_swapview/structural_full_rgbdv2_rep_dense_grid_raw.json \
  --out output/freereg_d6/rgbdv2_d6_selection_r1.json --jobs 16
# Phase-2 GT only after selection 保存：
$PY experiments/freereg_d6/eval_d6_rgbdv2.py \
  --selection output/freereg_d6/rgbdv2_d6_selection_r1.json \
  --r0-selection output/freereg_rgbdv2/rgbdv2_selection_r0.json \
  --out output/freereg_d6/rgbdv2_d6_eval_r1.json
```
`--limit N --smoke-subset` 仅用于显式非正式 smoke（complete=false，Phase-2 evaluator 拒绝）。
