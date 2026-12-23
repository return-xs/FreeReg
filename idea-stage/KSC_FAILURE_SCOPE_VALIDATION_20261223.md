# KSC 失败范围验证（全量 7Scenes 2629 + notebook 全部 6 对，2026-12-23）

## 数据来源
- `output/freereg_coarsepose/7scenes/failure_modes_diag.json`（2629 对，TF-Global V2 与 raw RR，统一指标）
- `output/freereg_coarsepose/7scenes/diag_da3_vs_gtdepth_pairs.json`
- `output/freereg_coarsepose/7scenes/diag_selected_pairs_poses_20261218.json`（notebook 选中 6 对）
- 汇总落盘：`output/freereg_coarsepose/7scenes/failure_scope_validation_20261223.json`
- 口径：只做离线诊断；GT 仅用于已有指标，不进入任何推理/选择/阈值。

## 1. 四象限与 overlap/DA3 关系（2629 对）
| 组 | n | overlap 中位 | ours RRE 中位 | raw RRE 中位 | DA3 mae 中位 | src.w_mean | tgt.w_mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| both RR=1 | 595 | .602 | 3.00 | 2.88 | .053 | .363 | .350 |
| raw-only RR=1（ours 失败） | 712 | .584 | 4.98 | 2.82 | **.143** | .363 | .349 |
| ours-only RR=1 | 356 | .591 | 3.55 | 6.53 | .054 | .358 | .349 |
| neither | 966 | .562 | 6.39 | 7.80 | **.143** | .363 | .351 |

- Ours 失败总数 1678/2629：overlap 均值 .590，中位 .570，与全集(.598/.579)接近；raw-only 失败 overlap 中位 .584 vs both .602，差异很小。
- Ours 失败按 overlap：.5–.55: 622（raw 成功率 .375）；.55–.60: 451（.384）；.60–.65: 289（.436）；.65–.70: 159（.553）；.70–.80: 134（.552）；≥.80: 23（.783）。**64% 失败在 .5–.6 区间，overlap≥.7 仅 9.4%**；overlap 影响 raw 可恢复率，但远不能单独解释 ours 失败。
- `src.w_mean`/`tgt.w_mean`/`src.tr_med`/`tgt.tr_med` 等结构场标量在四组间几乎相同（差别约 0.005–0.015），不能作为失败判别/单一瓶颈证据；这些标量也不等于关键结构数/纯度。
- DA3 mae 在 both / ours-only 中位 .053，在 raw-only 与 neither 均 .143；DA3 深度偏差是与失败强相关的混杂，必须与结构 token/表示因素分开控制。

## 2. Notebook 全部 6 对（不只 pair_6980/cf3b）
| pair | scene | overlap | ours RRE/RTE | raw RRE/RTE | raw IR | 现象 |
|---|---|---:|---:|---:|---:|---|
| c91d | redkitchen | .539 | 165.5°/2.65m | 3.0°/.15m | .08 | 大错姿，raw 共同结构 IR 低 |
| 55d | office | .517 | 118.2°/1.454m | 7.2°/.251m | .40 | 大错姿，raw IR 较高 |
| 6980 | fire | .517 | 58.7°/.658m | 5.6°/.135m | .30 | 共同结构少且 target 模糊 |
| be727 | fire | .526 | 1.2°/.554m | 3.5°/.081m | .32 | **旋转接近正确，平移错** |
| cf3b | chess | .506 | 42.6°/.402m | 3.7°/.041m | .22 | 书架被遮挡/单侧不完整 |
| 0b88 | redkitchen | .686 | 6.6°/.24m | 2.5°/.098m | .27 | **overlap 较高但仍 ours 失败** |

- 六对全部 raw RR=1，overlap 在 .506–.686；并非全是极低 overlap；失败形态包括大错姿、近正确旋转但平移错、高 overlap 下仍失败。
- 这否定了“只看 pair_6980/cf3b 就归纳为共同结构少/遮挡”的做法；KSC 必须按失败表型分层验证，不能宣称一个机制覆盖全部 1678 失败。

## 3. 对 KSC 方案的调整
1. **不把“低 overlap/不纯重叠”预设为全量主瓶颈**；它是若干表型之一。KSC 需先做全量/分层失败表型自动分型（不使用 GT；仅观测支持覆盖、可见 token、源 2D/3D 自一致性、目标支撑、分数裕度等），并按表型报告收益。
2. **增加源侧 DA3 置信/2D 射线约束分支**：在全量上 DA3 误差与失败强相关；KSC 验证必须同时比较“源 2D 投影/射线约束”与“DA3 3D 抬升约束”；若收益主要来自避免 DA3 3D 误差，应在方案中明确，而不是把它归因于 constellation。
3. **感知失败表型**：若 ours 失败但 raw 成功（712 对），优先考虑候选验证/结构解释排序；若 both 失败（966 对），才主要由 KSC 生成新假设与部分观测匹配承担。两对 notebook 案例只是机制示意，不能作为 GO 证明。
4. **分型 KILL/GO**：KSC 必须在预先分层的子集上按固定预算比较（完整 2629 或固定分层抽样，统一协议）；只有其在预注册的可适用表型上改善且成功对不回归才 GO；如果只在 2–6 对案例有效而在全量失败层无效，则调整方案或停止该主张，不靠调权重/阈值/数据集参数。
5. 继续保留：阶段 0 约束追踪、阶段 1 生成器×验证器 2×2、证据质量守恒、无 GT 进入推理；把“失败范围验证”扩展为全量分层评价，而不是手挑案例总结。
