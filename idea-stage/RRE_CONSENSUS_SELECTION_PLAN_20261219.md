# RRE-only 粗位姿选择：旋转候选共识（consensus）试验计划（2026-12-19，第三轮）

## 研究动机

用户再次明确：**TF-Global 粗位姿阶段只做 RRE**——把现有 RRE 偏大的 pair 尽量压下来；平移偏差留给后续精位姿，不做平移精化、不按 RR/RTE 反调旋转选择。冻结 dev56 诊断（`diag_rre_candidates_ind56.json`）显示：
- plus 26 槽池的 oracle min RRE<5° 覆盖 **51/56**（mean min 3.24°，median 2.62°），RRE<10° 55/56；但冻结基线 `plus_f1` 仅选中 29/56 RRE<5°，mean 5.68°/median 5.20°，27/56 对 RRE≥5°，其中 22/27 对池内已有 RRE<5° 候选。
- 上一轮两个纯旋转/结构选择器 (`rot_nn_normal`, `rot_corr_max`) 与代理分量都未能稳定把高 RRE 集合大幅压下来（见 `RRE_SELECTION_PLAN_20261219.md` 与 `rre_selection_ind56_v1.json`；这两项不作为本轮方法）。
- 关键观察：候选来自 D4 与 Structural 两种独立来源；若某个旋转进入正确盆地，多个候选的旋转矩阵应当相互靠近，而错误旋转假设通常分散。用旋转候选之间的**连续核密度共识**可仅依赖旋转、不看平移、不看 GT。

## 预注册方法（冻结，dev56，不改候选池）

候选池：冻结 `plus` = D4(13) + Structural v2(13) = 26 个候选（与之前相同，不重新提案、不改变候选槽位/平移）。

选择分数（纯旋转、连续、无训练、无 GT、无阈值分类）：

\[
S_{\mathrm{cons}}(R_i)=\sum_{j=1}^{26}\exp\!\left(-\frac{1}{2}\left(\frac{\theta(R_i,R_j)}{\sigma}\right)^2\right),
\quad
\theta(R_i,R_j)=\arccos\!\left(\mathrm{clip}\left(\frac{\mathrm{tr}(R_i^\top R_j)-1}{2},-1,1\right)\right)
\]

- 固定带宽 `σ=10°`（与结构先验粗旋转步长 0.15 rad≈8.6° 同量级；只作为连续核尺度，不是分类阈值）。
- 只取候选旋转 `R=T_s2t[:3,:3]`，不读取候选平移；取 `argmax_i S_cons(R_i)` top-1 作为粗位姿。
- 无 GT token、无图像/深度评分参与选择；无平移精化步骤；不按 dev56 结果调 σ 或加权重。

对照：冻结 `plus_d5`、`plus_f1`（从 `eval_structural_ind56_v2.json` 重建并校验一致）；上一轮参考选择器 `plus:rot_edge_normal`、`d4:rot_dist_J` 从 `rre_coarse_fine_ind56_v2.json` 只读对照。不新跑 fine。

## 指标与判据（只围绕 RRE）

- 固定 dev56 56 对（7 scene×8），不删样本；输入断言：唯一 ID、每 pair 13 槽、index/group/src_rank 合法、T 合法、基线重建指标与旧 selection 一致。
- 主报告：scene 宏 `RRE<5°` 率、`RRE<10°` 率，连续 RRE mean/median（连续误差只用 pose_valid，无效姿态计入命中失败/bad 不进连续均值）；RTE/RR/bad 仅伴随披露。
- 固定高 RRE 集合：以 `plus_f1` 选中 RRE≥5° 的 27 对固定；报告 (a) 其中 RRE 低于 plus_f1 的对数（配对改善）；(b) 降到 RRE<5° 与 RRE<10° 的对数；(c) 高集合 RRE mean/median 前后；(d) 全 56 对 RRE<5/<10 宏率、mean/median 与配对 W/L（p 探索性、未校正）。
- 成功判据（对齐“大部分 RRE 偏差过大的 pair 优化”）：固定 high27（plus_f1 RRE≥5，运行前锁定并断言恰好 27 对）中多数（≥14/27）RRE 低于 plus_f1，且高集合 **scene-macro** RRE mean 与 median 均下降（pooled 仅描述性）；同时全 56 对 RRE<5° 宏率**严格高于** `plus_f1`/`plus_d5`（两基线均 29/56 → 要求至少 30/56）、RRE<10° 宏率不低于二者（均 52/56 → 至少 52/56）、连续 mean/median 均不差于二者。更强目标（若达到则报告，不作伪二分）：高集合 >half（≥14/27）降到 RRE<5°。所有阈值仅作离线指标，不进入选择。
- 评测完整性：基础设施或 GT 评测异常（eval 异常/非有限指标/缺槽）时 `evaluation_complete=false`，不能宣告成功；算法正常返回的无效姿态仍按冻结协议计失败。
- 候选级记录：保存全部 26 槽分数、有限性、来源/rank、非有限错误槽；非有限分数不可选。
- 方法超参数说明：σ=10° 是固定连续核带宽（不是无参数、也不是分类阈值）；自项为 1 不改变排序，并列由 argmax 选靠前槽；输出保留所选候选原始 T（含原平移），不能把脚本描述为完全不接触平移。
- 重复计票披露：同一候选来源内存在重复旋转（D4 每对 13 槽仅 9 个不同旋转；Structural 53/56 对有重复）；因此这是**候选槽位共识**，两类生成机制不等同统计独立证据；不去重、不改冻结设计，只在输出中记录统计。
- 限制：dev56 已多轮开发、pair 非独立；p 仅探索性未校正；`score_s` 仅选择增量耗时，非端到端 FPS。

## 代码/图/预算

- 代码：`experiments/freereg_swapview/eval_rre_cluster_selection.py`；图：`idea-stage/figures/rre_consensus_flow.png`（脚本 `draw_rre_consensus_flow.py`）。
- 每 pair 仅计算 26×26 旋转角矩阵 + top-1 + 离线指标；纯 CPU，多进程，输出 JSON；不写系统盘；无候选生成/无 FFT/无 refine 预算。
- 评审：运行前提交 Codex `gpt-6-astra` max；修正后按冻结配置跑 dev56（named6 可选 sanity）；不跑 confirm/test，不调参。结果写入 `RRE_CONSENSUS_SELECTION_RESULTS_20261219.md`、`IDEA_REPORT.md`、`EXPERIMENT_TRACKER.md`、`实验树.md`。
