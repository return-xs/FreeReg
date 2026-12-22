# SwapView-TF 候选择优规则：第二固定样本确认（2026-12-19，运行前预注册）

## 背景
- 第一固定56对（`independent_pairs.json`）：source-only 连续信号显著；D5 归档配置重解候选池13个/对，共728候选（143 RR=1，29/56 对至少有一个成功候选，oracle pool RR .518）。
- 在第一56对上，D5 top1 RR .321（18/56）；全池按 source/sym 重排不优于D5；仅将 D5 排序 topK 固定预算与连续源向分数组合发现小样本收益：
  - `source top2`：RR .339，3 wins/2 losses vs D5；
  - `source − target-support top2`（连续 support 基线扣除）：RR .375，3 wins/0 losses，RRE 5.40 vs 5.77，RTE .201 vs .216，bad 46 vs46；
  - `sym − support top3`：RR .375，4 wins/1 loss，bad44。
  （均为第一56对的探索性结果，未作确认。）
- 源向连续局部 pattern search（D5 top1 起点，固定3级步长 2°/0.05m→1°/0.025→0.5°/0.0125，37 evals/pair）：53/56 分数提高，但 RR 不变（4 wins/4 losses），bad 46→49；不纳入本确认。

## 第二固定样本（运行前冻结）
`output/freereg_swapview/confirm_pairs.json`: 7Scenes manifest 排除第一56对全部 pair_id 及 source 图像，再排除 named6/pilot pairs/sources；每 scene 按 md5(pair_id) 排序取前8：**7 scenes×8=56 对**。Source 与第一样本不重叠（目标/场景仍可能复用；非全量确认）。

## 预注册选择规则（固定，不按结果改）
候选由归档配置 `seeds=(0,1), stage2_top=4, n_cand_top=20` 重解（当前代码，官方 env `return-freereg`），每对 13 候选；D5 排序按候选 score。
- **R0 baseline**: D5 top1。
- **R1 primary（仅源向）**: 候选池限定 D5 top2，选 `source centered Dice` 最大者。
- **R2 primary（源向 specificity）**: 候选池限定 D5 top2，选 `source centered Dice − target_support centered Dice` 最大者（两项均在相同 σ=2、stride4、centered Dice 定义；target_support 已在候选 JSON 存为 `support_target.centered_dice`）。
- **R3 exploratory**: sym top3（`sym_cd` 最大，候选池 top3）。
全部为连续实值评分 + 固定候选预算；无阈值/分类/GT；GT 仅用于离线 v2 指标。

## 指标/决策
- 主：RR macro（56对及分scene宏平均）、RRE/RTE/bad、相对 R0 的逐对 wins/losses、paired RMSE Wilcoxon；同时报告 scene 级符号置换（若实现）。
- 通过：R1 或 R2 在 RR 上 wins>losses 且 bad 不恶化，并方向与第一样本一致；不能只追求单对 gains。否则记录当前选择层无可确认增益，转回信号/提案用途。
- 环境锁定 return-freereg；不调 σ/权重/候选预算；不宣称全量确认。
