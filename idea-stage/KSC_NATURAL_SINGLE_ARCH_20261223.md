# 从 MVF 拼盘回到自然单一架构（2026-12-23，响应用户故事性质疑）

## 为什么不能拿 MVF-D4D5 讲故事
- D4 候选库 C(D4) 是 anchor + D4 + SP_raw + SP_filled + SP_point 五个来源按固定顺序/配额拼起来再数值去重；不是同一求解器自然解出的候选，像“候选工程拼盘”。
- D5_MVF 是对七个候选池内标准化量做 3/4/2/1 固定权重线性组合（z_D5/G/rot/nn）；属于手动固定权重堆叠；即使 RR .5424 也不符合“不堆参数/讲故事”的要求。
- 因此 MVF-D4D5 **只作为历史强对照，不采用为最终方案**，不把 .5424 冒充本轮自然架构成果。

## 自然架构约束（方案 v7）
1. **单一结构场**：源 DA3 与目标点云各自只有一套固定原始观测 ID/质量/结构约束；源/目标多分辨率不是独立候选来源。目标填充若使用只进属性估计（F1），不造第二候选流；如进证据须 parent-ID 质量守恒（F2）。
2. **单一 D4 自然求解器**：同一个连续全局搜索/约束增长算法在 SE(3) 上自然求解；identity 是同一算法内的固定初始种子，不是单独 anchor 流；同一算法固定采用种子/迭代/精化预算；无 SP_raw/filled/point 多路候选与固定配额。
3. **单一 D5 连续目标**：D4 用于搜索和 D5 用于最终选择的必须是同一个连续结构场能量（robust kernel / uncertainty），无候选池 zscore、无七个通道、无固定 3/4/2/1 权重、无阈值分类、无表型分支。
4. **证据与流程**：所有候选面对固定原始证据分母；缺失/错误保留；GT 仅离线评测；可视化/报告结构场与对齐。

## 诊断证据（全量 2629，GT 仅离线）
- 自然候选池仅 `anchor+d4`（13–14 候选/对，连续搜索候选）：
  - oracle any-RR1 **.529** > .5165，说明自然解候选池本身有达到目标阈值的覆盖空间；
  - 现有 D5_MVF 在这批自然候选上 RR **.4014**，单点结构似然选择 RR **.3436**；
  - 单通道 normal_dot 选择 .382（fill）/ .380（raw）。
- 单来源自然候选（D4 13候选）oracle .514；SP 单路 best ~.53；anchor 单路 .362；多路拼盘全池 oracle .811, MVF .5424，但依赖拼接与固定权重。
- 结论：自然路线的**候选覆盖已接近门槛，真正短板是自然候选上的单连续似然排序**（从 .34–.40 提到 >.5165）及自然 D4 搜索的局部质量；不再是加来源/加权重能解决，也不允许那样做。

## 下一步最小验证（同一架构）
1. 固定自然候选池（单一 D4 连续搜索输出，当前 anchor+d4）先做单连续似然研究：同一个 D4/D5 能量，不加通道；检查候选姿态误差分布/失败模式，解释为什么单点似然排序只 .34。
2. 改进 D4/D5 共用单一能量：连续结构场残差（点-面/法向/可见性/遮挡）以物理尺度统一，不用固定通道；候选精化/搜索共用同一能量；
3. 在固定预算下跑全量 2629，与自然候选 oracle .529 对照，目标 RR > .5165 且 RRE/RTE/bad_pose 不劣；只有单架构结果过关才报告达标；
4. 不引入 SP 候选拼接、不引入候选间 zscore 或固定权重；每次设代码/评审前提交 Codex 复核。

## 2026-12-23 further natural single-energy diagnostics (full 2629 / 50)
- Natural anchor+d4 candidate pool oracle any-RR1 .529; but single existing evidence channels on natural pool: max fill.nd .382, raw.nd .380, d5 .338, rot .293, nn .301, edge/depth .27–.38.
- Single continuous point energy variants on natural pool (100 pairs): welsch_w .349, unw .334, directed .347, noalign .253, fwd .336, rev .342; same family all ~.34, far from oracle.
- Single continuous objective (ContinuousObjective) local refine + same-objective selection on natural pool (50 pairs): RR .199; worse.
- Per-candidate AUC on natural pool: d5 .815, fill.nd .813, raw.nd .791, yet within-pair selection only .34–.40 → discrimination is relative across pair groups; candidate ranking per-pair remains the obstacle.
- Conclusion: natural single architecture currently cannot exceed .5165; no-shortcut/weight-stitching options are exhausted on current structural cache/energy. Need genuinely new single continuous objective/representation or a new natural D4 search/differentiability; not more feature channels/weights/thresholds.
