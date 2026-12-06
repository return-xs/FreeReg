# EXPERIMENT PLAN：跨来源支持显著性置信（2026-12-06）

## Phase 0：缓存与来源清洗（0.5 天）

1. 载入 `three_expert_rows_disp.json`（ScanNet+KITTI）、`three_expert_rows_3d_disp.json`（3DMatch）与对应 `full_cand*.json`。
2. 校验 `cand_ids` 顺序、`ok` 对齐、`src` 标签；把 `fr/fr_tau0.2` 归为 FreeReg 家族，`fuse_*` 按实际 fallback 归组，RoMa/EloFTR 各为独立来源。
3. 复现现状：混合权重选择器 ScanNet 4187/4630、KITTI 338/342、3DMatch 1023/1209。
4. 产出：`output/freereg_poseconsensus/arms.json`（每对候选、来源、分数、ok、场景折号）。

## Phase 1：诊断（已完成，2026-12-06）

- 固定 vs 尺度硬阈值 vs 软核 vs 数据驱动软核：候选级 AUC、正确候选支持覆盖率、选择器成功数。
- 结果：`output/freereg_hybrid_weight/pose_support_diag.json`；软核 AUC 0.828/0.948/0.949，固定 0.578/0.843/0.863；选择器成功数完全不变。
- 判定：支持有信息，但 0.02 加性项无效；换候选/门控也阴性；支持对 top-1 的失败检测 AUC 0.890–0.926，弃最低 20% 后 80% 覆盖率准确率 0.960–0.996。进入置信头实验。

## Phase 2a：删掉支持项的等条件对照（已完成，2026-12-06）

- 脚本：`experiments/freereg_hybrid_weight/ablate_support.py`。
- A `support_w=0.02` vs B `support_w=0.0`，同候选/同分数/同 tie-break；全量分母，缺失按失败。
- 结果：ScanNet 4187/4660、KITTI 338/342、3DMatch 1023/1210、KITTI-Odometry 305/324，A/B 完全相同；KITTI 仅 1 对选择改变，0 成功↔失败。
- 决策：后续混合权重默认不含跨来源支持；历史 0.02 保留复现入口。
- 结果：`refine-logs/EXPERIMENT_RESULTS_20261206_support_ablation.md`。

## Phase 2：置信头实现与折外小试（1–2 天）

- 实现 `experiments/freereg_poseconsensus/`（只复制需要的选择器/诊断，不建完整 `pipeline` 副本；若最终立项再按规约复制）。
- 支持分数：
  - `τ_t = α·s`，`s` = 源深度中位值；`τ_r = 5°`。
  - `A_i = 1 + Σ_g max_j exp(−d_ij²/2)`。
  - 来源置换 B=200，`p_i`；解析 NFA 对照。
- 置信头：排序不变；`c_top` 只用于低置信/弃配/回退，不换 top-1。
- 五臂 A/B/C/D/E（见 `FINAL_PROPOSAL.md`）。
- 指标：置信 AUC、风险-覆盖率曲线、固定 80% 覆盖率准确率、ECE/校准、RR（只要求不降）、单对耗时。
- 预声明门槛：
  - D/E 置信 AUC ≥0.8，80% 覆盖率准确率高于 A；
  - 弃配前的固定 top-1 RR 不降；弃配后按完整分母如实报 RR，RR 下降是预期，不作为停止条件；
  - 折外（场景 5 折）三库方向一致；
  - ≤3× FreeReg。
- 不过门槛：停止，不改默认系统。

## Phase 3：确认集（只在 Phase 2 过门槛后）

- 固定 Phase 2 参数，跑未参与开发的场景/序列确认；只跑一次。
- 报置信 AUC、80% 覆盖率准确率、RR/RRE/RTE、速度；不调参。

## Phase 4：正式实现（只在 Phase 3 通过后）

- 按 AGENTS 规约从 `pipeline/` 复制到 `experiments/freereg_poseconsensus/`，加 smoke：构建→保存→独立加载→评分。
- 全量 3DMatch/KITTI-DC/ScanNet；KITTI-Odometry 回归；六项指标 + 置信/覆盖率。

## 停止条件

- D/E 置信 AUC <0.8 或 80% 覆盖率准确率不高于 A。
- 提升只在全量、折外/确认集不复现。
- 弃配前的固定 top-1 RR 下降。
- 来源相关性导致置换零分布不可信，且按独立来源分组后仍不可信。

## 产物

- `refine-logs/FINAL_PROPOSAL.md`
- `idea-stage/figures/pose_consensus_adaptive_20261206.png`
- `idea-stage/pilots/pose_support_diag.py`
- `output/freereg_hybrid_weight/pose_support_diag.json`
