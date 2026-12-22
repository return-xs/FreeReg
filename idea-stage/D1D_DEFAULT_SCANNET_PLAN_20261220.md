# D1-D 默认配置 + ScanNet 全量评测 + 7Scenes/ScanNet 对比表计划（2026-12-20）

## 1. 研究动机

用户确认将当前满足 7Scenes 目标的 **D1-D 固定预算多通道 proposal 融合 + 连续多证据验证头**作为项目默认配准配置，并在此基础上补齐：
1. **ScanNet full 551 对**的完整统一 AGENTS v2 评测；
2. 7Scenes 与 ScanNet 上本默认方法与 **FreeReg raw、FreeReg DA3（compare JSON 的 `da3_prune`）**的统一指标对比表；指标按 `AGENTS.md`（IR、FMR、RR、RRE mean/median、RTE mean/median、bad_pose 数量/率、FPS；pose-only 方法 IR/FMR 填 N/A，FPS 如实按归档/计时标注，不伪造端到端）。

目标不是为 ScanNet 调参或改方法：**冻结默认配置不变**，只补齐批准输入场景和正式评测，若 ScanNet 上某些指标弱于 FreeReg DA3/raw，如实报告并在表中呈现，不把 7Scenes 结论外推到未验证数据集。

## 2. 默认配置冻结

默认配置文件：`config/d1d_default.yaml`（说明见 `experiments/freereg_d1d/DEFAULT_CONFIG.md`）。

- 方法版本：`d1d_fixedbudget_multievidence_v2_20261220`
- Proposal bank：强制 TF-Global V2 default top1 anchor + TF-Global D4 proposals + Structural-prior `dense_grid+raw` proposals；按 rank 交错流 `D4_0, SP_0, D4_1, SP_1, ...` 保留前 13 个唯一 proposal（`rtol=0, atol=1e-9` 去重；重复不投票；合法 underfill；总 pose budget ≤14；全部生成 23–26 proposals 计成本）。
- 连续验证头五通道：`E_D5`、`E_normal_dot`/`E_edge_cd`（`dense_source_grid+raw_target_field`）、`E_rot`（D1-A 多尺度法向核）、`E_nn_abs`（structural cache 400点 seed0 最近邻绝对法向对齐）；bank 内 population z-score，冻结权重 `3,4,2,2,1`，argmax anchor-first tie，输出原始候选 T 不变。
- 约束：training-free；选择阶段无 GT/人工标签/ROI；无硬阈值分类；无局部精修/refit；无 RoMa/FreeReg 分支；不按数据集调参。

### 2.1 本次新增代码与流程边界

- `experiments/freereg_d1d/eval_full_d1d_scannet.py`：只注册批准场景 `scannet_full`（精确 sha256），随后调用原冻结 `eval_full_d1d.py` 的 `main()`；不修改选择器/评估逻辑，保持原 7Scenes evaluator 字节不变（7Scenes 归档指纹仍有效）。
- ScanNet 批准输入：
  - manifest `output/freereg_coarsepose/manifests/scannet_test_matchable_overlap50.json`（551 对）
  - SP `structural_full_scannet551_rep_dense_grid_raw.json`
  - D4 `tf_candidates_scannet551.json`（13 槽）
  - anchor `output/freereg_coarsepose/scannet_2d3d/TF_GLOBAL_CONF_ADAP_V2.json`
  - baseline compare `output/freereg_coarsepose/scannet_2d3d/compare_scannet_test_overlap50_agreement_v2_conf_adap_v2.json`
  - historical D5-all27 reference `full_eval_anchor_d5_scannet_anchor_d4_sp.json`
  - historical D1-A reference `full_eval_d1a_rotation_scannet.json`
- 方法流程图：`idea-stage/figures/d1d_default_scannet_flow.png`（脚本 `draw_d1d_default_scannet_flow.py`）。
- 评审：提交 Codex `gpt-6-astra` max 评审本计划、默认配置、wrapper 与图表（含上述研究动机）；评审通过后再跑 ScanNet 全量。

## 3. ScanNet 正式评测口径与验收/报告原则

统一 AGENTS v2，固定 manifest 551 分母，GT 仅 offline 评测：

1. 正式运行 `output/freereg_swapview/full_eval_d1d_scannet.json`：检查 `evaluation_complete=True`、0 eval/contract/selection failures、baseline protocol 551/551 passed、historical D5-all27 与 D1-A 旧 bank parity、bank membership、raw/D1-A reference 重算（七个验收指标与 archived 一致，valid-pair 数单独检查）、common-valid sensitivity。
2. `proposal_contribution_pass` 与 `selector_contribution_pass` 仍按冻结 flag 报告；**ScanNet 不参与任何参数/权重/槽位调整**；若 ScanNet 的 vs raw/ vs D1-A 指标检查或 contribution flag 未通过，如实保留在 JSON/文档/表中，绝不删困难 pair 或改判据。
3. 7Scenes 正式结果仍以已归档 `full_eval_d1d_7s.json` 为准（不重跑；evaluator 未变，code fingerprint 保持）。
4. 输出精简摘要 `output/freereg_swapview/d1d_scannet_summary_20261220.json`（无 rows）与文档更新。
5. **退出码与结果解读**：冻结 evaluator 以 exit 3 表示“已完整评测但 acceptance 未通过”，也用于不完整失败；ScanNet 运行后**必须解析保存的 JSON**区分：`evaluation_complete=true` 且 `acceptance.passed=false` 属于已完成的探索性全量结果，保留全部失败 checks、不重试调参；`evaluation_complete=false` 才属于不完整/评测失败。不得把 exit 3 直接当作未完成而丢弃输出。
6. **ScanNet D4 元数据适配**：冻结 `tf_candidates_scannet551.json` 缺少顶层 `n`，wrapper 只对这一个批准 D4 路径在内存中补齐 `meta['n']=len(rows)`（保留 rows、sha256、重复 ID、manifest 成员与候选检查），不修改输入文件、选择器或 evaluator 逻辑。

## 4. 对比表要求

新建 `idea-stage/D1D_VS_FREEREG_COMPARISON_20261220.md`，包含两个数据集（7Scenes test 2629、ScanNet test 551）和至少以下方法：
- FreeReg raw（`compare` JSON `summary.raw`；离线参考基线）
- FreeReg DA3（`compare` JSON `summary.da3_prune`；离线参考基线）
- TF-Global V2 baseline（我们的 anchor/default baseline，按需列）
- 当前冻结 D1-A reference（按需列）
- **D1-D default（本默认配置，`new_multiev`）**

指标列按 AGENTS：
- IR、FMR（pose-only 方法填 N/A；FreeReg raw/DA3 填 compare JSON 中实际值，并注明其对应关系来自 FreeReg/DA3 匹配分支，非本方法输出）；
- RR；
- RRE mean / median（°）；
- RTE mean / median（m）；
- bad_pose 数量（bad_pose_total）与 bad_pose_rate；
- FPS：分别如实标注可用计时；FreeReg raw/DA3 若归档中无推理耗时则填 N/A，不编造；D1-D 给正式 selection timing（明确非端到端，并注明 worker/并行条件），TF-Global V2 可按归档 `time_ours` 注明来源或 N/A。

## 5. 执行顺序

1. 写本计划 + 默认配置 + wrapper + 新流程图 PNG；
2. 提交 Codex 评审（含研究动机）；
3. 单元测试/语法检查，确认 7S 冻结 evaluator hash 未变；
4. 运行 ScanNet full 551 正式评测（48 jobs），检查输出与完整性；
5. 生成对比表文档，更新 `IDEA_REPORT.md`、`EXPERIMENT_TRACKER.md`、`实验树.md`、`D1D_RESULTS`；检查磁盘；如实报告 ScanNet 结果与限制。

## 6. 执行结果摘要（2026-12-20 完成）

- ScanNet full 551 完成：`evaluation_complete=True`，0 eval/contract/selection failures，baseline protocol 551/551 passed，历史 D5-all27/D1-A old parity、bank membership、reference 七指标重算、common-valid 对 raw 全通过；`new_multiev` RR `0.707939`、RRE `4.6781/2.5792°`、RTE `.14223/.10472 m`、bad_rate `.44717`、bad_total `253`。相对 FreeReg raw 与 FreeReg DA3 全部位姿指标改善；相对 D1-A 仅 RRE mean `4.6781 vs 4.6045°` 略差（其余全优），因此 `acceptance_pass=False`（failed: `vs_d1a_reference.RRE_mean_nonweaker`、`selector_contribution_check_not_passed`）；`proposal_contribution_pass=True`。按 exit-3 规则保留为已完成探索性全量结果，不调参/不删 pair。
- 对比表与默认配置：`D1D_VS_FREEREG_COMPARISON_20261220.md`、`config/d1d_default.yaml`、`experiments/freereg_d1d/DEFAULT_CONFIG.md`；结果摘要 `output/freereg_swapview/full_eval_d1d_scannet.json`、`d1d_scannet_summary_20261220.json`。
