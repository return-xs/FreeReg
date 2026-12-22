# SwapView-TF 选择融合：第三固定样本确认（2026-12-19，运行前预注册）

## 目标
在未见 pair/source 的第三固定56对（7 scenes×8，排除前两个样本 pair/source 及 dev/pilot 源）上，预先冻结检验一个连续、无阈值候选选择融合是否优于 D5 top1：
- **F1 primary（source-only）**: 同对候选池内，对每个候选计算 `z(source centered Dice) + 3*z(D5 score)`，取最大者；z 为候选池内标准化（连续），权重 λ=3 固定（由前两样本探索得到，本样本为确认）。
- **F2 secondary（source-support specificity）**: `z(source - support_cd) + 2*z(D5)`，取最大。
- baseline D5 top1。
候选由归档配置 `seeds=(0,1), stage2_top=4, n_cand_top=20` 重解（官方 return-freereg env）；13候选/对；无阈值分类、无GT推理、无RoMa/FreeReg分支。GT仅离线评测 RR/RRE/RTE/bad。
- 通过条件：primary F1 相对 D5 的 RR net wins>losses 且 bad 不恶化；否则记录当前选择层未确认增益，停止调参。
