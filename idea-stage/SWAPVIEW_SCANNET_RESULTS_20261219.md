# SwapView-TF ScanNet 冻结迁移验证结果（2026-12-19）

## 0. 目标与结论

**目标**：在考虑 D4 无关的全局提案前，先在 ScanNet 上冻结验证已有源向连续 swap 信号与 F1（`z(source centered Dice σ=2) + 3 z(D5)`，连续、无阈值）是否迁移。全部 551 对 ScanNet manifest，官方 env `return-freereg`，GT 仅离线评测。

**结论**：
1. **源向连续信号在 ScanNet 也成立但明显弱于 7Scenes**：σ=2 source-only `GT>ours` **343/551 = 62.3%**，平均差 **+0.0148**（7S 为 71.4%/+0.0498）；精确二项 p=9.7e-9，Wilcoxon p=3.1e-10；scene 宏平均胜率 .6045、宏平均分差 .0136。σ=0/1/2/4 胜率 .690/.673/.623/.577（均值差 +.0181/+.0189/+.0148/+.0090）。
2. **F1 在 ScanNet 迁移出现正向候选收益**：同 551 对归档配置重解 13 候选/对（7163 候选），D5 top1 宏 RR `.6145` / bad `.585` → F1 `.6437` / `.5436`（**宏 RR +2.9pp，bad -4.2pp**）；逐对 RR .6298→.6515；W/L **29/17**（net +12；McNemar 精确双侧 p=.1038），ΔRMSE Wilcoxon p=.095；宏 RRE 4.733→4.771（略差），宏 RTE .1593→.1585。source 置换负对照 5 seeds 宏 RR .573–.602，W/L 多数为负（17/34、14/21、13/27、21/29、15/24），未复现 F1 增益。
3. **仍保持必要限制**：F1 在 7S+ScanNet 都出现约 +2–3pp 宏 RR，但单独每数据集 McNemar 均未达到 p<.05（7S confirm2 p=.5；ScanNet p=.104）；不是独立新确认集；D4/D5 候选池仍有 106/551（19.2%）对无任何 RR=1 候选，极端失败 pair 仍无法由候选选择救回；因此下一步“D4 无关全局提案”仍有明确动机，但 F1 可作为跨数据集候选验证模块保留。

## 1. 信号验证（551 对，σ=2 source-only）

主评分沿用同一冻结定义：源 D1–D3 原生 edge map 对目标云以候选 T^-1 渲染到源相机（原始 z-buffer 不填洞）+ D1–D3 重提取，centered soft Dice σ=2、stride4、无阈值；`ours` 为保存的 `TF_GLOBAL_CONF_ADAP_V2` 位姿（GT 仅离线判断）。

| 指标 | 值 |
|---|---:|
| wins GT>ours | **343/551 (62.3%)** |
| mean gap | **+0.0148** |
| median gap | +0.0113 |
| 精确二项双侧 p | 9.7e-9 |
| Wilcoxon p | 3.1e-10 |
| scene 宏平均胜率 / 宏平均 gap | .6045 / .0136 |

σ 敏感性（source）：σ=0 380/551 (.690, +.0181)；σ=1 371/551 (.673, +.0189)；**σ=2 343/551 (.623, +.0148)**；σ=4 318/551 (.577, +.0090)。

对照（σ=2）：sym 327/551 (.593, +.0112)；target 309 (.561, +.0077)；support 212 (.385, **-.0063**)；source shuffle 268 (.486, -.0002)；source shift 287 (.521, +.0025)；source support-preserving shuffle 253 (.459, -.0020)。source 仍显著区别于支持/置乱/平移；但 target/双向平均不优于 source。

按当前 D4 RR 分层（551 对）：ours RR0 n=209 source win `144/209 (68.9%)` mean +.0291；ours RR1 n=342 win `199/342 (58.2%)` mean +.0061。gap 与 errors 相关较弱于 7S：RRE Spearman `.127` (p=.0028)、RTE `.163` (p=1.2e-4)、RMSE `.211` (p=5.5e-7)。31 个 scene 中 source gap 为正的场景多（scene 宏 gap .0136），但并非所有场景为正（负向含 scene0197、0229、0262、0474、0477、0642、0661 等）。

## 2. 候选融合 F1 vs D5（551 对，13 候选/对=7163 候选）

导出归档配置 `seeds=(0,1), stage2_top=4, n_cand_top=20`（`tf_candidates_scannet551.json`）；候选池共 7163，2935 个 RR1；**445/551 对至少含一个 RR1 候选**，106/551 对无任何 RR1。F1 定义与 7S 相同：`argmax[z(source centered Dice)+3 z(D5 score)]`，pair 内候选 z 标准化，连续无阈值。

| 方法（scene 宏） | RR | bad | RRE (°) | RTE (m) | W/L vs D5 |
|---|---:|---:|---:|---:|---:|
| D5 top1 | .6145 | .5851 | 4.733 | .1593 | — |
| **F1** | **.6437** | **.5436** | 4.771 | .1585 | **29/17** |

- 逐对（pair-weighted）D5 RR `.6298` → F1 `.6515`；D5 bad 327/551 → F1 311/551（少 16 bad）。
- F1−D5 ΔRMSE 均值 +0.00136（Wilcoxon p=.0949，略差）；宏 RRE 略差 `.038`，宏 RTE 略好 `.00085`。
- 场景级变化：宏 RR scene diffs 13 正 / 7 负 / 11 平；宏 bad 改善 15 scene / 变差 6 / 平 10。
- 源分置换负对照（候选内置换源分，5 固定 seeds）：宏 RR `.5733/.5999/.5836/.5919/.6019`，W/L 17/34、14/21、13/27、21/29、15/24；全部低于 F1 `.6437` 且多数净负，支持源向排序信息而非随机重加权。
- 精确检验：W29/L17 二项双侧 p=.1038；需注意这是同数据单次测试且 F1 权重来自 7S 开发样本，不是独立确认；但与 7S 的 +2–3pp 方向一致。

## 3. 与 7Scenes 的差异与含义

- ScanNet 源向信号更弱（GT>ours 62.3% vs 71.4%，mean gap .0148 vs .0498；误差连续相关 .13–.21 vs .33–.50），与 ScanNet 视角变化较小（水平方位差中位 6.55° vs 7S 12.31°）的观察一致；但同视角 fine alignment 仍有可测信号。
- F1 在 ScanNet 的宏 RR 提升 +2.9pp 与 7S 第三样本 +2pp 相近；且 bad 明显改善（-4.2pp）。这支持 **F1 作为跨数据集连续候选验证融合** 的合理性，但仍只是很小的工程增益，不能单独构成论文主贡献，也不能救无正确候选的 106/551 对（约 19%）。
- 相机链 P0（7S K=585 vs RGB525）不适用于本 ScanNet 验证（使用 manifest 实际 intrinsics）；但跨数据集 general caveat、非全量新确认集、未测端到端 FPS 仍在。

## 4. 下一步判断

**按用户顺序：先 ScanNet 验证 → 已做。** 结果支持：
1. 冻结保留 **F1**（σ=2、λ=3、候选内 z 标准化、无阈值）为“跨数据集候选验证模块”；不再调 λ/σ。
2. 下一步考虑 **D4 无关全局提案**仍然值得：551 对中 106 对无 RR1 候选（19.2%），加上 7S 极端失败 named6 全 13 候选 RR0；候选选择无法解决。但全局提案需要独立设计/评审（固定源结构场快速全局搜索或等价提案机制），不能用 D4 错姿当唯一初始化。
3. 暂不将本体作为主方法定稿：F1 多数据集增益均约 +2–3pp 宏 RR，单独 McNemar 不显著；若继续当前方向，应做冻结 F1 的新独立确认（或新 source/多数据集）、并推进全局提案；否则仍可把 F1/源向信号作为负/小正结果报告。

## 5. 产物与复现

- 计划：`idea-stage/SWAPVIEW_SCANNET_VALIDATION_PLAN_20261219.md`
- 信号：`output/freereg_swapview/scannet_scores.json`、`scannet_validation.log`；脚本 `validate_swapview_independent.py --dataset scannet --pairs scannet_pairs551.json`
- 候选与 rerank：`scannet_pairs551.json`、`tf_candidates_scannet551.json`（export 239s，32 jobs）、`swapview_rerank_scannet551.json`（20MB，rerank 547s，36 jobs，0 error）
- 脚本：`export_tf_candidates.py --dataset scannet`、`rerank_swapview.py --dataset scannet`、`validate_swapview_independent.py --dataset scannet`
- 环境：官方 `return-freereg`（Python 3.8.5 / NumPy 1.23.1 / SciPy 1.9.1 / OpenCV 4.3.0）
- 注意：D5 baseline 为同一重解候选池 top1（宏 .6145），与历史 saved TF_GLOBAL 非逐对一致；不混用。
