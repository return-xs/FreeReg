# SwapView-TF 持续验证第二轮：真实候选重排、连续融合与局部精化（2026-12-19）

## 0. 目标与结论

**用户指令**：`/experiment-bridge 持续验证。直到该方向不可优化。`  
**研究动机**：源视角互换结构一致性已有连续判别信号（GT vs ours 40/56，mean +.0498，见 `SWAPVIEW_VALIDATION_RESULTS_20261219.md`）；本轮检验它能否转化为**无 GT 候选排序的实际 RR 收益**，并穷尽当前可行的优化：真实 D5 候选重排、连续评分融合、局部精化、score 变体。

**当前结论（已吸收结果评审 thread `01a28c13-a94b-72f1-b336-09d2ead2b41c` 修正）**：
1. **已验证一个小的、方向一致的选择融合增益**：在候选池内用源向 centered soft Dice 与 D5 score 的候选内标准化连续融合 `F1 = z(src) + 3 z(d5)`，三个固定样本均为 **+2 对成功、0 对丢失**（dev56 / confirm56 / confirm2_50；合计 6 W / 0 L）；bad 合计 124 vs D5 125；RRE 7.331 vs 7.396；RTE .2007 vs .2067；总 RR **.4568 vs .4198**（+3.7 pp），探索+确认混合 McNemar 双侧 p=.03125。**但增益很小，单样本不显著，且前两样本参与过 λ 选择；不能写成显著/最终方法确认。**
2. **直接只用源向分数重排整个 13 候选池不优于 D5**（dev56 RR .304 vs D5 .321；confirm56 /.5?? — 见 §2），必须与 D5 发生连续融合才出现小增益；target/sym 单独不更好。
3. **局部 pattern search 精化无效**：56 对 D5 top1 起点，固定 3 级 37 evaluations/pair，53/56 source score 提高，但 RR 不变（4 wins/4 losses），bad 46→49，RRE略升、RTE略降；不纳入。
4. **score 变体无更高候选级判别力**：跨三样本 2106 候选，source centered Dice 的候选级 RR AUC `.697`、RRE Spearman `.517` 最好；uncentered Dice `.532`、cosine `.607`、target `.655`、sym `.687`、energy ratio `.484`；继续换融合公式能得到的提升有限且多为事后选择，当前判断**候选排序层基本饱和**，方向若要再进一步需转向更好的候选生成/提案；本轮不调阈值、不继续搜 λ 网格。

## 1. 实现与修复

- 修复稀疏输入 D3/plane-mixture 边界 bug（`experiments/freereg_coarsepose/thresholdfree_features.py`）：
  - `continuous_edge_field` 中 `f_post` 使用 `zeros_like(f_norm)`，避免 K=0 时 `Dc` 与 `f_norm` 尺寸不一致；
  - `plane_mixture` 的 `n_all<10` 退化分支补齐 `maps_resp`、`ent_map`、`pi`、`hard`、`post_boundary` 等字段。
  - 用 4 个相邻 coarse 有效点验证可运行并返回有限 edge；不影响已有正常 K>0 样本结果。
- 官方环境固定 `conda run -n return-freereg`（Python 3.8.5, NumPy 1.23.1, SciPy 1.9.1, OpenCV 4.3.0）；此前环境差异（base 3.13/numpy2.13）已记录；本轮所有 D4 候选、swap score、评测均在此 env 完成。
- 候选导出：`export_tf_candidates.py`（归档 D5 配置 `seeds=(0,1), stage2_top=4, n_cand_top=20`），当前代码重解每对 13 候选，保留 rank/score/T；**注**：该重解 D5 top1 与历史保存 `TF_GLOBAL_CONF_ADAP_V2` 并非逐对完全一致（环境/代码版本差异），所以下表基线统一用**同一重解候选池的 D5 top1**，不混用历史值。
- 重排：`rerank_swapview.py` 对每个候选计算同一冻结的 source/ target / sym centered soft Dice（σ=2 coarse cells, stride=4），保存逐候选 JSON；无 GT 推理；GT 仅离线评测。

## 2. 三个固定诊断样本与结果

样本定义（运行前分别写文件冻结）：
- **dev56**：`output/freereg_swapview/independent_pairs.json`，排除 named6 + DUALPOSE p2b/p3/p4/p5 后每 scene md5 前8；56 对（47 unique source/53 target；仍有帧复用）。前轮用于信号验证。
- **confirm56**：`output/freereg_swapview/confirm_pairs.json`，排除 dev56 的 pair/source + 旧 dev 后每 scene md5 前8；56 对。
- **confirm2_50**：`output/freereg_swapview/confirm2_pairs.json`，排除前两样本 pair/source 后，因 heads/stairs 可用 source 不足（heads 6、stairs 4）实际选出 **50 对**（7 scenes；`SWAPVIEW_SELECTOR_CONFIRM2_PLAN_20261219.md` 预写56，实际50需在后续修订中注明）。

每个样本的候选池（728/728/650 候选）与 D5/选择结果（scene 宏平均，评审修正后）：
| 样本 | n | 候选 RR1 / 有RR1 pair | D5 宏RR / bad | F1 宏RR / bad | W/L vs D5 | 宏 RRE mean / RTE mean | 宏 RRE 中位 |
|---|---:|---:|---:|---:|---:|---:|---:|
| dev56 | 56 | 143 / 29 | .3214 / 46 | **.3571 / 45** | 2/0 | 5.770→5.776 / .2157→.2042 | 5.435→5.367 |
| confirm56 | 56 | — | .4643 / 39 | **.5000 / 39** | 2/0 | 7.840→7.655 / .1885→.1853 | 4.748→4.323 |
| confirm2_50 | 50 | — | .4583 / 40 | **.5000 / 40** | 2/0 | 8.539→8.457 / .2182→.2148 | 5.367→**5.580（变差）** |
| **合计** | **162** | — | **.4121 / 125** | **.4508 / 124** | **6/0** | **7.362→7.294 / .2070→.2009** | 5.189→5.091 |

- F1: `argmax_c [ z(src_centered_dice) + 3*z(d5_score) ]`，z 在同一 pair 候选池内中心/尺度标准化（连续、无阈值；std→0 用 1e-12 保护）；λ=3 固定；`src` 为源视角交换 centered Dice σ=2。脚本 `summarize_selector_macro_controls.py`。
- D5 基线使用同候选池 top1；合并 W6/L0 McNemar p=.03125。**但只有 confirm2_50 F1 是真正预注册确认（W2/L0, p=.5），前两样本是探索；合并 scene 整块符号置换敏感性 p=.125（评审重算）。**
- 同轮预注册文件里必须同时报告其他规则结果，不能只报 F1：confirm56 R1（source top2）W1/L1 RR `.4643`；R2（src−tsup top2）W3/L2 RR `.4821` 但 bad 39→40；confirm2 F2（src−support top2）W4/L2 RR `.52` bad 40→40。
- 候选内 source score 置换负对照（`summarize_selector_macro_controls.py`，8 固定 seeds）：F1 真实 W6/L0 vs 置换 W/L 分别为 4/5、3/9、7/6、4/6、3/6、4/7、7/4、4/6（pair RR .383–.438），未复现一致增益。
- 环境说明：base Python 3.13 环境能精确复现历史保存 `TF_GLOBAL_CONF_ADAP_V2` 位姿；官方 `return-freereg` 环境能精确复现本轮重解候选（评审重放抽查，float32/float64 输入相同）。因此表中 D5 是“官方 env 当前代码重解 D5”，不等于历史 saved；不能混用二者解释增益。
- **lambda 敏感性（事后，非当前默认）**：三样本合并 λ=1.5/2.0/2.5/3.0/4.0 分别 RR .444/.463/.463/.457/.438；W/L 8/1,7/0,7/0,6/0,3/0；λ∈[2,3] 较稳，λ<1.5 或 >4 变差。预注册主为 λ=3，不按 sensitivity 选 λ。

**直接全池源向/其他重排（dev56，供对照）**：
- source 全池 `.304` vs D5 `.321`（bad48 vs46）；sym `.321`（bad46）；target `.286`；support `.143`；shuffle `.214`；shift `.232`。
- 候选级跨三样本（2106）source centered Dice RR AUC `.697`、RRE Spearman `-.517`；sym `.687`；target `.655`；uncentered dice `.532`；energy ratio `.484`。说明源向信号真实但绝对分数受 pair 难度/支持影响，必须与 D5 相对标准化融合；全池直接 argmax 受候选级 outlier 影响。

## 3. 局部精化负结果（`local_refine_ind56.json`）

- 设置：dev56 每对从 D5 top1 出发，源向 centered Dice 作为目标；3 级固定坐标模式搜索：步长 (2°, .05m) → (1°, .025m) → (.5°, .0125m)，每级 6 轴 ±（12 evals + 初值 = 37 evals/pair；步骤/预算全对固定）。官方 env、28 workers，墙钟 46.8 s。
- 结果：53/56 对 source score 提高；但 before/after：
  - RR `.3214 → .3214`（4 wins / 4 losses；18/56）
  - RRE `5.770 → 5.821°`（略差）
  - RTE `.2157 → .2081 m`（略好）
  - bad `46 → 49`（变差）
  - mean ΔRMSE `-0.0089`（略好）
- 结论：源向分数不是平滑局部吸引目标（与前轮路径非单调一致）；局部精化不产生 RR 净增益且增 bad，不纳入；停止该局部优化路线。
- 追加更大步长敏感性（`local_refine_large_ind56.json`，6°/0.15m→3°/0.08→1.5°/0.04，37 evals，45.7s）：RR `.3214 → .2857`，8 wins / 10 losses，bad 46→49，RRE 5.77→6.17；更差，确认当前 source-score 直接局部精化不可用。

## 4. 未做/限制/下一步

- 未做第四样本/层次 bootstrap；样本间仍有 target/帧复用；confirm2 因 source 耗尽只有 50 对；三个样本每 scene 8 对（confirm2部分较少）。
- 候选重解 D5 top1 与历史保存 `TF_GLOBAL_CONF_ADAP_V2` 不一致（环境/代码迭代）已披露；不能混用；全量 2629/SN 未跑。
- 本轮没有新训练/阈值分类/GT 推理、无 RoMa/FreeReg 分支缓存；相机链 K585 vs RGB525 P0 仍开放；稀疏 bug 已修。
- 当前选择层增益很小：宏 RR +3.87pp、每样本 +2 对、W6/L0 合并；独立确认证据弱（第三样本 p=.5；合并置换 p=.125）；需新 source/全量/ScanNet 确认；若复现率仍如此，定位为“小但重复的候选验证收益”，而非主要贡献。**不写“三样本独立确认”“已排除噪声”“方向不可优化”**。
- 速度：本轮新增 `source_view_score`（F1 推理仅需源向渲染+比较，不渲染目标向/不做对照），单候选 0.432s vs 完整 `swapview_scores` 0.901s（2.09×；单线程官方 env，5候选对，max diff=0；`bench_fast_source.json`）。12.5s/47s 等仍是离线并行诊断耗时，不是端到端 FPS；完整 FPS 仍待测。
- 剩余高杠杆（评审建议）已尝试一次：等预算多起点源向提案（§5）在 dev 上 +3 对，但在 confirm 上 3W/7L 反向失败；当前**固定候选池融合、局部精化与多起点源向提案的已验证族已收敛**，不再调 λ/σ/权重/阈值。若未来继续，需引入全新提案表示/求解器（不同问题设定），不是当前方向的低风险迭代。
- 代码/产物：`experiments/freereg_swapview/{export_tf_candidates,rerank_swapview,local_refine_source,summarize_selector_round}.py`；`output/freereg_swapview/{tf_candidates_ind56,tf_candidates_confirm56,tf_candidates_confirm2_56,swapview_rerank_ind56,swapview_rerank_confirm56,swapview_rerank_confirm2,local_refine_ind56,selector_fusion_summary}.json`；计划 `idea-stage/SWAPVIEW_SELECTOR_CONFIRM_PLAN_20261219.md`、`SWAPVIEW_SELECTOR_CONFIRM2_PLAN_20261219.md`。
- Codex 评审（本轮）：待 thread 返回后补记。


## 5. 等预算源向提案 pilot（回应评审：不要只做候选层）

**设计**（`proposal_multistart_source.py`，非阈值/仅连续源向分数）：对每对取 D5 top3 候选；每个起点用源向 centered Dice 评估中心 + 12 个固定坐标扰动（源相机系旋转 ±2°、平移 ±0.05m），组成 13 个；3×13=**39 次源向评分/对**（与单起点局部精化 37/38 次同预算级别）；先每个起点选最佳扰动，再在 3 个最佳中选源向分数最高者作为提案输出。GT 仅离线评测。脚本无 GT 搜索，官方 `return-freereg` env，候选与评分均同前。
- **dev56（探索）**：D5 base macro RR `.3214` / bad `.8214` → proposal `.3750` / `.8036`；RRE 5.770→5.649，RTE .2157→.1886；4 wins / 1 loss（净 +3 对，pair RR .321→.375）。看起来有希望。
- **confirm56（预注册复制，同超参）**：D5 base RR `.4643` / bad `.6964` → proposal `.3929` / `.6786`；RRE 7.840→8.187，RTE .1885→.1968；**3 wins / 7 losses**（RR 明显下降，bad 稍好）。**未复现 dev 增益，反向变差。**
- 与单起点局部精化一致（source score 非平滑吸引、提案跨样本不稳定），当前多起点源向提案不纳入。
- 结论：**在固定 D4/D5 预算与上述源向提案/局部精化/候选融合族内，已无可复现增益的进一步优化**；F1 融合仅留作小而重复的候选验证收益（独立确认弱）；source score 仍是有判别力的连续验证信号，但无法在当前梯度-free局部提案中稳定转成 RR。后续若要突破需改变问题的提案表示/求解器，不属于当前实验的可继续调参项。
