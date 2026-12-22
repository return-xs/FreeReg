# SwapView-TF ScanNet 冻结迁移验证（2026-12-19，执行前预注册）

## 目标
在开始任何全局提案/新方法前，先检验已有源向连续 swap 一致性与 F1 融合是否迁移到 ScanNet；不调任何超参数（σ=2, λ=3, stride4, centered soft Dice；D5 归档 seeds=(0,1), stage2_top=4, n_cand_top=20）。

## 固定数据
- ScanNet manifest 521? 实际 551 对全部 test matchable overlap50。Signal validation 已对全部 551 跑（`scannet_scores.json`）；候选导出/评分同一 551 对，按 scene 31 个场景等权 macro（scene 内 pair 数不等）。
- 官方 env `return-freereg`；GT 仅离线评测，无 GT 推理/无训练/无阈值分类/无 RoMa/FreeReg 分支缓存。
- 不是独立新数据集（既往 ScanNet 已用），仅作跨数据集迁移验证；P13 在 ScanNet 有负结果先例，不得预设正向。

## 读法与判定
- Signal：统计 `S_source(GT)>S_source(ours)` win rate/mean gap/二项/Wilcoxon/scene宏；对照 source shuffle/shift/support/target/sym。
- 候选：D5 top1 vs F1=`argmax z(source)+3z(D5)`（候选内 z 标准化）；report scene宏 RR/bad/RRE/RTE，W/L，McNemar；并报告 source置换对照。
- 通过/停止：若源向信号在 ScanNet 减弱但方向一致、F1未改善，则不作为跨数据集主结果；只保留为7S局部小信号，下一步需重新审视方向，不调σ/λ。若F1改善一致，可保留为候选验证模块继续。
