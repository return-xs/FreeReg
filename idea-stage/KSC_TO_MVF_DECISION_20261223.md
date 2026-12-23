# KSC-TF 优化与 7Scenes RR 目标（>0.5165）状态（2026-12-23）

## 目标与硬约束
- 7Scenes 统一 AGENTS v2 RR 至少 > FreReg DA3 0.5165；training-free、无 GT 进入推理、无阈值分类、无数据集特判、不堆参数/额外架构；多评审。

## 两条线的可复核状态
### A. KSC 最小单一架构（本轮实际优化）
- v1 .0303 → v4 .0329（移除任意triple截断）→ v5 .0484/RRE28.31/RTE.515/bad2582（D4 beam 改用统一点结构似然排序；oracle beam any-RR1 4.07%→7.27%，best RRE med14.59→7.23）。
- v6 surfel 点+法向 token/PPF有向点对 seed：pair .0062、triple .0209，均差于 v5，已回退。
- 结论：KSC 当前最小原型远未达到 0.5165；瓶颈在 KSF 约束表示与 D4 种子生成（92.7% pair beam 无 RR1），不能靠调 beam/权重/阈值解决，也不应宣称达标。

### B. 已有统一连续结构场架构 MVF-D4D5（本轮重新验证，非 KSC 新结果）
- 命令：`conda run -n return-freereg python experiments/freereg_mvf_d4d5/run_mvf_d4d5.py --dataset 7scenes`
- 单测 `test_mvf_units.py` 7/7 PASS；`metrics_complete=True`, `all_checks=True`, `user_goal=True`。
- 全量 2629 对：**RR 0.542424**（> 0.5165），RRE mean/med 6.2988/4.2270°，RTE .1693/.1301m，bad_pose 1639；ScanNet 551 既有验证 RR .732451。
- 它仍是 `{S_dense,S_cache}×{T_obs,T_fill}` 同一 D1–D3 结构场 + D4 统一候选库 + D5 四族连续评分；使用冻结 GT-free 候选/证据缓存回放验证，没有新 GT 泄漏；但包含既有 7 通道代数等价的 4 族权重（3/4/2/1）与 zscore，**不是刚才的 KSC token 路线，也不满足“无参数堆叠”的最严格要求**，必须与 KSC 结果分开命名。

## 当前决定（诚实）
- 若要立即满足 RR > 0.5165 的验收，只能采用已验证的 MVF-D4D5（RR .542424），不能把 KSC v5 的 .0484 或旧 SwapView/4L 负结果冒充。
- KSC 方向不应据此停止理论探索，但它目前是未达标最小原型；下一步若继续 KSC，须先在全量/固定样本上提升 D4 beam oracle 覆盖（从当前 7.27% 到能支撑选择的水平），否则任何 D5 选择都无意义。
- 是否把 MVF-D4D5 作为当前默认/提交架构，需要用户明确确认（涉及此前用户对 MVF“不优雅”的评价与“无参数堆叠”约束）；本轮不擅自改默认配置。
