# 跨数据集统一架构：密集源场一致候选池 × M_dual（pool_dense × M_dual）计划（2026-12-22）

## 0. 研究动机与目标
用户指出 R1 D6 是针对 RGBD-v2 诊断设计的单数据集方案，不能代表泛化架构；要求在 **同一套 training-free 架构** 下，使 7Scenes test（2629）、ScanNet test（551）、RGBDScenesV2 test（231）三套固定 manifest 同时满足：
- **RR > FreeReg DA3+prune B** 在各数据集契约下（7S/SN 已有冻结参考；RGBD-v2 由 `output/freereg_rgbdv2_da3ref/rgbdv2_da3ref_eval.json` 两个预注册层级变体参考，要求超过两者 RR）；
- **其他指标不劣化**：RRE mean/median、RTE mean/median、bad_pose rate/total、valid 不劣于各数据集冻结 D1-D default（并同时报告相对 FreeReg DA3 差值）；
- 推理/选择无 GT/传感器深度/标注/overlap；无硬阈值分类/删样本/训练/精修；固定 manifest 分母；不改 `config/d1d_default.yaml`；无数据集特异条件分支。

跨数据集冻结证据诊断发现：该候选池的固定选择器 `M_dual` 在 7S/SN 已达标，但 `pool_unique` 混入唯一使用稀疏 `point_cache_2500` 源表示的 `sp_point = point_cache_2500 + raw_target_field` 提案流；anchor、D4、`sp_raw`、`sp_filled` 均共享 `dense_source_grid` 源表示。将候选池统一限定为 **密集源场一致提案流**（anchor + D4 + `sp_raw` + `sp_filled`；数值去重保持首次出现）后，使用同一冻结 `M_dual` 公式（不新增权重/阈值），离线严格检查三数据集全部指标通过。本实验把该架构作为新的跨数据集通用架构进行正式的 Phase-1 GT-free 选择与 Phase-2 统一评测；架构选择过程涉及三套 test 的冻结证据，故明确标为探索性/迁移诊断，不称独立盲确认。

## 1. 架构定义（代号与公式）
- **pool_dense**：在冻结 `pool_unique` 候选序列中，仅保留 source ∈ {anchor, d4, sp_raw, sp_filled} 的候选；继承 `pool_unique` 的 numeric dedup（rtol=0, atol=1e-9，首次出现）与候选顺序；再按原顺序过滤（移除元素不会引入重复）。由于冻结流顺序固定为 anchor → d4 → sp_raw → sp_filled → sp_point（sp_point 总在最后），先 dedup 后过滤与先按 source 过滤再 dedup 等价：被过滤的 sp_point 从不影响 allowed 源中较早出现的保留结果。跨三数据集候选数约 35–40/对。
- **M_dual**（与 D1E 冻结公式完全相同，无改动）：
  `3*z(D5) + 4*z(raw.normal_dot) + 4*z(fill.normal_dot) + 2*z(raw.edge_cd) + 2*z(fill.edge_cd) + 2*z(rot) + 1*z(nn)`
  其中每个通道在当前候选集合内做 population zscore（ddof=0；std≤1e-12 -> 全 0）；`argmax` 取第一个最大（anchor-first tie）；输出原始候选 `T` 不变。
- 跨数据集一致：同一 allowed source 集合、同一 M_dual 权重/顺序/选池规则；不读取 dataset/scene 做分支；不扩新提案，不调用新模型。

## 2. Phase-1（GT-free）选择
- 输入来源（均为已冻结、无 GT 推理侧产物）：
  - 7S：`output/freereg_d1d/multirep_evidence_7s_control.json` 及冻结 proposal 文件；
  - SN：`output/freereg_d1d/multirep_evidence_scannet.json` 及冻结 proposal 文件；
  - RGBD-v2：`output/freereg_rgbdv2/rgbdv2_selection_r0.json` 及冻结 anchor/D4/SP proposal 文件。
- 绑定校验：推理白名单 manifest 的 SHA/ID 集合与证据文档 meta 一致；proposal 文件及来源/rank 顺序与冻结摘要一致；通道向量长度 = 原始候选数；`pool_unique_indices` 合法/唯一；不得读取 GT manifest/pose/sensor depth/overlap；任何缺失/重复/不一致 fail。
- 对每 pair：过滤出 `pool_dense_indices`；切片通道数组；重算 zscore/公式；保存 `pool_dense_indices`、每候选 M_dual score、选中 `pool_index/candidate_id/pose_hash/source/rank/T`、通道矩阵摘要；输出 selection JSON（`complete=true` 仅全 manifest 零错误）。
- 输出：`output/freereg_densepool/{7s,sn,rgbdv2}_selection.json`。

## 3. Phase-2（GT-only）统一评测
- `eval_densepool.py` 先完整验证 selection 绑定（manifest/proposal/evidence SHA、完整性、选中身份与 T 的 pose_hash 一致性），再加载各数据集 GT manifest；对选中原始 T 用统一 `eval_agreement_v2.eval_ours_pair` 指标（pose-only：IR/FMR=N/A；RR 固定分母；RRE/RTE 覆盖所有 pose-valid；bad_pose 规则；scene-macro mean/median）。
- 输出每数据集 summary、per-scene、per-pair；与冻结 default（7S/SN `current_bank14::M_raw5`；RGBD-v2 R0 default）和 FreeReg DA3 参考（RGBD-v2 两个层级变体均报告）计算全部差值；给出 strict checks（RR_gt_DA3_all/7S/SN/RGBD + nonworse default 全部指标 + valid 不减少），同时报告 vs DA3 差值与 paired repairs/regressions vs default（从冻结 default 选择重建并同法评测，仅评测不改选择）。
- 输出：`output/freereg_densepool/{7s,sn,rgbdv2}_eval.json` 及汇总 `output/freereg_densepool/cross_dataset_summary.json`。

## 4. 评审、隔离、合规与限制
- 新目录 `experiments/freereg_densepool/`（复制 `pipeline/`；脚本 `densepool_common.py/run_selection.py/eval_densepool.py/test_units.py`）。
- 设计评审（Codex gpt-6-astra max，含研究动机）→ 修复；代码评审 → 修复；CPU 单测；Phase-1/Phase-2 隔离：选择必须先无 GT 写入并绑定，评测再读 GT。
- 所有产物在 `/home/data/return/paper_exam/FreeReg/output/freereg_densepool/`；无训练/阈值/删样本/精修；默认配置不改。
- 限制声明：架构由三套 test 冻结证据筛查得到，非独立盲确认；逐场景 tradeoff 与多重比较偏差需如实报告；不声称统计显著或任意新数据集泛化证明。

## 5. 流程图
见 `idea-stage/figures/densepool_flow.png`（脚本 `draw_densepool_flow.py`）。
