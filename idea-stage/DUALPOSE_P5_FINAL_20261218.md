# DUALPOSE P5：固定 90 对最终架构对比（2026-12-18）

## 0. 目标与结论先行

**研究目标（重述）**：在 7Scenes / ScanNet 的图像—点云粗配准中，流程不做训练、不用 GT 位姿/GT 深度/标注/ROI，不使用 FreeReg 分支、特征或缓存，不用硬阈值做分类，也不按单个数据集调参。本阶段要在“两侧 D1–D3 结构边缘深度图可由冻结 RoMa 提取跨侧对应”这一方向上，完成一条可复现的端到端实验，**最终确定一个架构方案并给出等预算评测对比**。

**已确定架构（P5 推荐）**：

> **DUALPOSE-Verify = A 候选（已存 TF_GLOBAL 位姿）+ B 候选（RGB↔目标渲染深度图的冻结 RoMa）+ C 候选（源/目标 D1–D3 结构边缘图的冻结 RoMa）；B/C 各取 fit 集上生成的 top3 位姿；所有候选由固定共同的 sealed verification 能量选择，输出最小能量位姿。**

最终架构**不包含**：
- 直接融合 B+C 对应做单次求解的 F 分支（F_top1 / ABCF）；
- 仅用 fit 合并对应继续做**对应重投影**精修的 children（`p5_children`；只有对应项，不是 H4 joint，未实现结构项）；该消融在 7S 下降、SN 仅小幅改善且不一致，暂不纳入最终架构（不是“证明无益”，也不是对 H4 的否定）；
- 任何阈值筛选、GT 参与、候选依赖的验证集删点、或依赖自洽 score 的选择。

**核心结果（固定 90 对，B0/B1 分块，scene 宏平均）**：

| 方法 | 7S28 RR | 7S28 bad | 7S28 RRE mean / med (°) | 7S28 RTE mean (m) | SN62 RR | SN62 bad | SN62 RRE (°) | SN62 RTE (m) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| raw FreeReg（对照） | .3571 | .8214 (23/28) | 13.18 / 5.59 | .3196 | .5161 | .6613 (41/62) | 5.83 | .1998 |
| A_only（TF_GLOBAL saved） | .2500 | .8571 (24/28) | 10.61 / 6.35 | .2873 | .5806 | .5968 (37/62) | 6.01 | .1880 |
| B_top1 | .6071 | .7500 (21/28) | 8.78 / 6.08 | .2392 | .6290 | .5484 (34/62) | 5.86 | .2148 |
| C_top1 | .5000 | .7857 (22/28) | 14.43 / 7.41 | .4283 | .6452 | .5645 (35/62) | 6.62 | .1737 |
| F_top1（B+C fit 合并） | .6071 | .7143 (20/28) | 8.81 / 6.24 | .2128 | .6935 | .5000 (31/62) | 6.16 | .2096 |
| BC_verify_top3 | .6429 | .7500 (21/28) | 9.25 / 6.71 | .2500 | .6935 | .5000 (31/62) | 3.68 | .1352 |
| **ABC_verify_top3（最终）** | **.6429** | **.7500 (21/28)** | **6.89 / 5.98** | **.1845** | **.6935** | **.5000 (31/62)** | **3.60** | **.1315** |
| ABCF_verify_top3 | .6071 | .7143 (20/28) | 9.07 / 6.46 | .2149 | .7097 | .4677 (29/62) | 4.73 | .1795 |
| ABC + corr children | .5714 | .6786 (19/28) | 7.64 / 6.18 | .1929 | .7097 | .4677 (29/62) | 3.34 | .1261 |
| ABCF + corr children | .5714 | .6786 (19/28) | 9.13 / 6.49 | .2171 | .7097 | .4677 (29/62) | 4.75 | .1802 |
| oracle ABC_top3 | .6429 | .7500 | 9.36 / 4.95 | .2381 | .8548 | .4516 (28/62) | 5.05 | .1322 |
| oracle ABCF_top3 | .7143 | .7500 | 9.29 / 4.84 | .2353 | .8710 | .4516 (28/62) | 5.03 | .1314 |
| oracle ABC_children | .7143 | .7500 | 9.28 / 4.80 | .2346 | .8871 | .4516 (28/62) | 4.98 | .1302 |

分块 RR（B0 / B1）：

| 方法 | 7S B0 | 7S B1 | SN B0 | SN B1 |
|---|---:|---:|---:|---:|
| raw | .2857 | .4286 | .4839 | .5484 |
| A_only | .2143 | .2857 | .6452 | .5161 |
| B_top1 | .5000 | .7143 | .6452 | .6129 |
| C_top1 | .3571 | .6429 | .7097 | .5806 |
| F_top1 | .5000 | .7143 | .7097 | .6774 |
| **ABC_verify_top3** | **.5000** | **.7857** | **.7419** | **.6452** |
| ABCF_verify_top3 | .5000 | .7143 | .7742 | .6452 |
| ABC + children | .5000 | .6429 | .7742 | .6452 |

（更完整分支场景宏平均/中位数见 `output/freereg_dualpose/p5_architecture_full.json`；所有 90 对 `error=0`。）

## 1. 实验设置与固定协议

- **固定 90 对**（`output/freereg_dualpose/p5_pairs90.json`）：7Scenes 每 scene 按 pair_id md5 排序取前 4 对交替 B0/B1 各 2（28 对，14+14）；ScanNet 每 scene 取前 2 对各 1（62 对，31+31）；覆盖 38 个 scene。**透明声明**：7S 28 对中 14 对与 P2/P3 pilot（P2 固定 20 对里的 7S hash 14）重合，ScanNet 无重合；不称“全新独立确认集”。
- **统一 v2 评测**：`T_gt = inv(source_pose) @ target_pose`（cloud→image）；方法输出统一 cloud→image。RR 用原目标点云上的 RMSE < 0.1 m；RRE/RTE 对 pose-valid 对（含错误姿态）计算；bad_pose = RRE ≥ 5° 或 RTE ≥ 0.1 m 或 invalid；逐 scene 聚合后跨 scene 等权宏观平均（本次 90 对每 scene 样本数少时宏平均≈逐对平均，表中同时给 RR macro；micro/macro RR 在 90 对上数值相同，因为每 scene 内样本数 1–4 且本表已逐场景汇总）。
- **流程约束**：全部推理无训练、无 GT 位姿/GT 深度用于推理、无标注/ROI；不使用 FreeReg 分支/特征/缓存；流程无阈值分类判断；不按单数据集调参；不测试 RGBDv2/TUM/12Scenes。A 分支读取已存 `TF_GLOBAL_CONF_ADAP_V2` 的 `best_T`（即现有默认方法产物，仅作为候选池基线臂）。B/C 使用冻结 `MatchAnything-RoMa` 权重（`matchanything_roma.ckpt`）；`raw_dense_forward` 直接调用 `roma.forward_symmetric` + upsample，绕过 wrapper 的 `match_threshold`/sampling 阈值/`attenuate_cert`/低分辨率 clamp/越界 certainty 置零/flow clamp；输出 raw flow + raw certainty logits。
- **采样/proposal 契约**：对 raw 输出（864×864 上采样 flow/certainty）固定预算 5000 概率采样（权重 sigmoid(raw certainty logits)，连续权重，无阈值）；target 像素经确定性两遍 z-buffer `render_depth_ids` 绑定**原始 target 点云点 ID**；query 为源图像像素；`valid`/`null_out` 区分支持区外/空洞（不做填充深度反投影/ clamp）。**fit/verification 先分组后提案**：对 B+C 所有 valid 对应的 `(source query grid id, original target point ID)` 建并查集，按 md5(pair_id) 确定性洗牌 + 贪心均衡把整个连通分量分给 fit / verification；不跨组拆分；验证集在提案前固定。
- **位姿生成**：仅用 fit 对应。`robust_pose_solver_multi`：固定 256 个 triplet，`cv2.solveP3P` 生成 proposal（**不**做正深度/cheirality 过滤），固定 768 子集连续 Cauchy（σ=16 px）+负深度 softplus 软惩罚，固定分母（不按候选删点），top8 各 Adam 250 步，去重后返回 top3 候选。
- **最终选择器（sealed verification）**：对每个候选（A0、B0–2、C0–2）在固定共同 verification 对应集上计算 `pose_energy`（与 solver 相同的稳健重投影损失 + 负深度软惩罚，固定分母/权重保持）。B/C 各自贡献固定质量；不因候选改变点集/权重。最终选 verification energy 最小的候选输出；无阈值。验证集从未回流 fit。
- **IR/FMR 分支诊断**（单列，最终架构选择不输出统一对应集，协议上最终架构 IR/FMR=N/A；分支对应按 all sampled valid 保存，分 fits/verification 未泄漏到最终选择）：见 §4。
- **复现命令**（工作目录 `FreeReg/`，产物目录 `output/freereg_dualpose/`）：
  ```bash
  # 1) 90 对固定清单（已存在）
  ls output/freereg_dualpose/p5_pairs90.json
  # 2) 生成 90 对两侧边缘图（169 unique maps）
  python experiments/freereg_dualpose/p5_edge_prep.py
  # 3) 生成 RoMa B/C 对应 + ID 映射 + fit/verification fold（GPU: conda return-unicorrn）
  python experiments/freereg_dualpose/p5_gen_corr.py
  # 4) 生成 A/B/C/F 候选与共同 verification 能量（12 CPU jobs）
  python experiments/freereg_dualpose/p5_run_candidates.py
  # 5) 对应精修 children 消融
  python experiments/freereg_dualpose/p5_refine_children.py
  # 6) 汇总架构对比
  python experiments/freereg_dualpose/p5_eval_arch_full.py
  ```
  实测墙钟（参考）：edge prep 57.0 s；gen corr 90 对约 55 s（单对 forward 约 0.22 s，加读图/采样约 0.5–0.6 s，首对含模型加载）；candidate solver 全 90 对墙钟 34.7 s（12 workers，每 worker 每对约 4 s CPU）；children 5.1 s。

## 2. 最终架构的完整流程（运行时）

```text
输入：源图像 (RGB + 源 DA3 depth) 与目标点云
  ├─ A 分支（现有 TF_GLOBAL 流程，只读已存 best_T）
  │    -> A0 候选 (cloud→image)
  ├─ B 分支（冻结 RoMa）
  │    源 RGB  ─┐
  │              ├─ raw dense forward (forward_symmetric, 无 threshold/clamp)
  │    目标深度渲染图 ─┘  (target cloud z-buffer，保持原始点 ID)
  │    -> raw flow/certainty -> 预算 5000 概率采样 -> fit/verification 并查集分组
  │    -> fit_B 上 P3P 256 + 固定子集 Cauchy top8 + Adam250 -> B0,B1,B2
  ├─ C 分支（冻结 RoMa + 同一 D1–D3 算子）
  │    源/目标 D1–D3 结构边缘图 (stride2 edge_score → 640×480 三通道)
  │    -> 同上的 raw dense forward / 采样 / 同组划分 -> fit_C 上同样 solver -> C0,C1,C2
  └─ 共同 verification（B+C 固定验证对应，各自固定质量）
       对 A0, B0–2, C0–2 计算 pose_energy（Cauchy σ=16px + 负深度 softplus 软惩罚）
       -> 取最小能量候选 -> 输出 T_est (cloud→image)
```

流程图（可选 PNG，按需重生成；本报告是文字/代码为准）：`idea-stage/figures/dualpose_integration_flow.png`（Interface II 接入主数据流）；P5 具体实现即 `p5_common.py` 中 `render_depth_ids`、`raw_dense_forward`、`sample_dense_corr`、`split_folds`、`robust_pose_solver_multi`、`pose_energy` 等。

## 3. 实现/契约审计记录

- **已修复的 P2b/P4 缺陷**：两遍 `np.minimum.at` z-buffer（最小深度 + 同深度最小 ID 平局）；连续损失固定分母 + 负深度 softplus 软惩罚（无候选依赖删点）；P3P 移除 `z≤1e-4`/cheirality 过滤；raw readout 绕过 wrapper 阈值/采样/attenuate/clamp；A 的 image→cloud 位姿在评测中取逆为 cloud→image；目标点 ID 绑定原始 cloud 而非反投影填充深度。
- **P5 自检**：`p5_common.py` `__main__` 自测通过（z-buffer 顺序置换不变、pixel/min-ID tie）；对 2 对 smoke 再跑全 90；`p5_candidates.json` 90/90 `error=None`；`p5_children.json` 90/90；`p5_architecture_full.json` 已生成；`p5_pairs90.json` 与 compare/manifest 对齐。
- **统计口径注意**：90 对是固定子集，不是完整 benchmark 总体；7S 28 对中 14 对与旧 pilot 重合；B0/B1 共享部分 scene/source/target（7S 3张源图/1 target，SN 7张源图，非独立重复实验）；B/C 共享同一冻结 RoMa，两分支误差相关；oracle 只是候选池上界，不是方法指标；A_only 是保存产物的离线臂，未重跑当前 `solve_continuous`，且其输出仅 best_T 不等于完整候选池 oracle。按 `p5_pairs90` 的 qid/target-ID 分组，fit/verification 的精确 qid 和原始 target ID 交集为零（Codex 复核）；但多个 864 grid qid 可落在同一原始 640×480 源像素，跨 fold 同源像素在 7S 24/28 对、SN 61/62 对存在（每对共享像素中位数/最大 7S 18/106、SN 24.5/131），因此应称 **matcher 内部留出评分 / 分组留出**，不是独立观测验证集。A 是预先保存的结构提案，不属于本轮 fit 对应生成的候选。
- **Review 后修复**：按 Codex 评审移除了 `robust_pose_solver_multi` 中平移/旋转差 `<1e-4` 的相似性去重阈值（原实现违反无阈值分类契约），固定预算保留 top3；重跑 candidates/children/eval 后 90 对结果数值在两位小数内不变（`p5_architecture_full.json` 已更新；旧版备份 `*_pre_nodedup.json`）。评测聚合中无效位姿 RRE/RTE 填零/删 error pair 的潜伏 bug 已修复（本 90 对 invalid=0、error=0，不影响当前表）。
- **相机契约（未闭合，P0 保留）**：`get_K` 对 7Scenes 源 RGB/DA3/目标渲染/PnP 统一用 585；但本地数据生成代码区分 depth 585 与 RGB 525 及 depth→RGB 外参，ScanNet manifest 内参也需按真实原图尺寸与 resize 像素中心核验。**因此表中数值仅是“现有坐标约定下”的结果，不能宣称物理相机契约已验证**；后续需分别定义 `Ks`、虚拟目标渲染 `Kt` 与必要外参，不得按 RR 选内参。ScanNet 当前用 manifest intrinsics reshape(3,3)，7S 用固定 585 是沿用现有数据加载约定。
- **未完成/未声称**：全量 2629 对 7S + 551 对 SN 未在 P5 重跑；未把 P5 原型替换默认 `TGT_CONF_ADAP_V2 + base D4/D5`；`raw gm_cls` 多峰读取、Stage3 后置精修、相机链 Ks/Kt 审计、RGBDv2/TUM/12Scenes 均未做/不适用；H4 joint（结构项 + 对应项联合优化）**尚未实现**；children 只是 fit 合并对应上的对应重投影精修消融，不能当 H4 结果；F/children 的完整结果保留，不宣称它们“无益”。

## 4. 分支对应质量（IR/FMR，单列诊断）

最终架构选择不输出一个统一对应集 → 按 v2 协议最终 IR/FMR 为 N/A。分支单独诊断（all valid sampled 对应；逐 scene 宏平均；FMR = 每对 IR≥0.1 记 1 后的 scene 宏平均）：

| 数据集/分支 | IR mean | FMR |
|---|---:|---:|
| 7Scenes B（RGB↔depth render） | .4822 | .9286 |
| 7Scenes C（edge↔edge） | .3682 | .9286 |
| ScanNet B | .5282 | .9032 |
| ScanNet C | .4689 | .9516 |

（n=90；IR 定义按 v2：源像素 GT depth 满足 0<d≤6m 的对应为分母，3D 距离 <0.05 m 比例；B/C 分支的对应确实可作为独立证据/候选来源；C 的 IR 较低但和 B 互补。**若以全部 target-bound sampled valid 对应为分母**，Codex 复算为：7S B .4273/.9286、C .3197/.8929；SN B .5106/.9032、C .4468/.9355。报告主表采用 v2 条件口径并明确标注，避免歧义。）

## 5. 选择器统计与失败模式

- **ABC_verify_top3 选中分支统计**：7Scenes `{B:17, C:10, A:1}`（B0 11 / B2 6 / C0 9 / C2 1 / A0 1）；ScanNet `{B:31, C:30, A:1}`（C0 21 / B0 21 / B1 6 / C1 5 / B2 4 / C2 4 / A0 1）。A 仅各被选 1 次且均失败，基本不影响 RR；BC_verify 与 ABC_verify 在 90 对上同分，但保留 A 作为 fallback/基线候选不伤性能。
- **相对基线的逐对胜负（仅 RR 翻转）**：vs A0：7S 11 胜 / 0 负；SN 14 胜 / 7 负。vs B0：7S 1/0；SN 5/1。vs C0：7S 4/0；SN 6/3。vs raw：7S B0/B1 等分块见上；SN 对 raw 有提升。
- **选择器与 oracle 差距**：oracle ABC top3 在 SN 达 .8548 vs 实际 .6935（约 0.161 绝对差距），7S oracle .6429 = 实际 .6429（候选池上界在该子集没有额外成功，但不能外推到全量）；oracle ABCF/children 更高（SN .871/.887）但简单验证选择无法兑现，按“不靠 oracle 宣称”原则不纳入。SN 的 oracle 与实际差距提示当前 verification energy 未能充分利用候选池，**在固定90对子集上排序是值得优先研究的问题；但不能断言它已是唯一/所有场景的主要瓶颈，也不能把该结论外推到全量或 H4**。
- **失败模式**：① verification energy 仍偏重 reprojection 几何一致性，对物体密集/重复结构 scene 可能给错姿低能（A 被选 1 次即错、SN 7 个对 A 胜选但 ABC 仍错）；② B/C 同一冻结 matcher 的系统性误差相关，共同验证不是独立测试集，存在自洽偏差风险；③ 固定 90 对里 7S B0/B1 每 scene 仅 1–4 对，宏平均方差大，个别 pair 翻转会改变小数点后两位；④ children/refinement 在当前简单目标下不稳定（7S -0.071，SN +0.016），属于未解问题而非“已解决精修”；⑤ **F/children 的取舍**：F_top1 7S RR .6071、SN .6935，ABCF_verify_top3 7S .6071、SN .7097；children 7S .5714、SN .7097 且 SN 改善 bad/RRE/RTE。它们不是“整体更差”，当前仅按“优先保持 7S RR”暂不纳入，保留完整结果；H4 joint 结构+对应目标尚未实现，不能据此排除。
- **A 分支价值**：虽然 A 各被选 1 次且 RR=0，但 7S `pair_f19aa...` 上 A 将 BC 可能选择的约 72° / 1.98 m 错姿降到 6.36° / .150 m（仍 RRE≥5° bad），有尾部误差收益；同时 A 历史求解慢，不能把读取保存位姿当免费。
- **分支覆盖与固定预算**：5000 是有效域过滤前的采样预算；7S B 有效对应最少仅 163 条，最大连通组实际可达 600，因此不能称“固定5000=覆盖充分”。需在同预算下比较 B-only 与 B+C（等总采样/提案/精修预算），当前 90 对直接比较 B_top1 vs ABC 包含额外计算量，不能完全归因于“边缘分支表示互补”。
- **top3 vs top1**：ABC_verify_top1 在 7S RR .6429/bad21/RRE 6.890°/RTE .1844m、SN RR .6935/bad31/RRE 3.633°/RTE .1328m；与 top3 的 RR/bad 完全相同，RRE/RTE 差异 <0.04°/<0.003m。top3 未在这批数据上提高 RR 或改善 bad，保留 top3 只是 solver 固定产出（top1 结果见 `p5_architecture_full.json`），不能宣称 top3 必要。

## 6. 代码与产物索引

- 核心公共库：`experiments/freereg_dualpose/p5_common.py`（`render_depth_ids`、`raw_dense_forward`、`sample_dense_corr`、`split_folds`、`combine_corr`、`robust_pose_solver_multi`、`refine_corr_pose`、`pose_energy`、v2 评测、自检）。
- 数据/对应生成：`p5_edge_prep.py` → `output/freereg_dualpose/p5_edge_maps.npz`（45 MB）+ `p5_edge_maps_meta.json`；`p5_gen_corr.py` → `output/freereg_dualpose/p5_corr/`（90 对 npz + `index.json`，日志 `p5_gen_corr.log`）。
- 候选/消融/汇总：`p5_run_candidates.py` → `p5_candidates.json` + 日志；`p5_refine_children.py` → `p5_children.json` + 日志；`p5_eval_arch_full.py` → `p5_architecture_full.json`（与 `p5_architecture_results.json` 互参）。
- 固定协议：`output/freereg_dualpose/p5_pairs90.json`；原始 compare baseline 来自 `output/freereg_coarsepose/{7scenes,scannet_2d3d}/compare_*_conf_adap_v2.json`（只作 raw 对照）。
- 流程/结果文档：`idea-stage/DUALPOSE_INTEGRATION_20261218.md`（接入审视+评审修改）、`idea-stage/DUALPOSE_P3_EDGE_ROMA_20261218.md`、`idea-stage/DUALPOSE_P1P2_RESULTS_20261218.md`、`idea-stage/DUALPOSE_RESEARCH_PLAN_20261218.md`、`idea-stage/DUALPOSE_P5_FINAL_20261218.md`（本文件）。


## 7. Follow-up（用户反馈）：A+C 与 B-only 对照

用户担心 B 分支（冻结 RoMa RGB↔render depth）被审稿人质疑“为何不直接用 B，又快又好”，建议对比 A+C。新增 `experiments/freereg_dualpose/p5_eval_ac.py` → `output/freereg_dualpose/p5_ac_ablation.json`；详见 `idea-stage/DUALPOSE_P5_AC_ABLATION_20261218.md`。

- **A+C_verify_top3**（C-only verification，不含 B）：7S RR `.5000`/bad22/RRE 14.42°/RTE .4281m；SN `.6452`/bad35/RRE6.62°/RTE .1737m；C-only 验证下 A 被选 0/90（全选 C）。oracle_AC 上界仅 7S `.5714`（低于 B_top1 `.6071`）、SN `.8387`——7S 当前 A+C 候选池连 oracle 都追不上 B。
- **B_only**：B_top1 7S `.6071`/SN `.6290`；B_verify_top3 7S `.6071` (bad20,RRE8.75,RTE.2375)/SN `.6129` (bad34,RRE5.91,RTE.2176)。AB_verify 与 B_verify 完全同值（B-only 验证下 A 0 次入选）。
- **判断（评审 thread `01a2898b...` 修正）**：当前 A+C+C-only selector 不宜主方案，但不淘汰 A+C 方向（交叉证据下 AC__vB SN .7581、AB__vC SN .7419 仅为事后探索；7S 仍 .5357/.5714）。A 实际单独救回 7S 2/28、SN 12/62（oracle 返回 A 19/46 含全失败回退，不等于救回）；AC fold 仍受 B+C 联合图影响，是缓存条件消融；SN AC .6452 比 B_top1 .6290 高 1/62，7S 低 3/28。ABC 暂保留，C 仅作补充结构证据，不能称 C 独立承担主要工作或三分支缺一不可；B-only 更简单成立但速度未测。正式定稿前需清洁分支 fold 重解、真正 H4 joint/同预算 B-only、相机链闭合与独立确认。
