# SwapView 结构先验多起点提案：实现与评测审计（2026-12-19）

评审线程：`01a28c8a-6be7-7e10-b84c-c602cea94165`（Codex `gpt-6-astra`, max）。按评审意见完成修订后冻结 `structural_prior_v2_fixed_20261219`，再跑 named6 sanity 与固定 dev56；未按 dev56 调参。

## 已落实的评审修复（v2）

1. **源空洞法向支持**：`fixed_field_proposal.build_fixed_source_data` 中 `vsrc = feat_s['vc'] * conf_s` 同时传入 `FixedSourceViewObjective` 与 `data['vc_s']`；空洞/无效像素法向支持严格为 0。`test_global_proposal_correctness.py` 新增 `hole_normal_validity` 断言（`vn_s==0`）并通过。
2. **旋转先验采样**：`structural_prior_proposal._sample_normal_units` 改为对有限非零法向均匀采样（`rng.choice(..., replace=False)`，`p=None`），不再按范数加权；合成统计 102/200。
3. **FFT 零延拓与 padding**：显式按 `pad_vox = max(4, ceil(3*sigma))` 外扩并集包围盒，`gaussian_filter(..., mode='constant', cval=0.0)`，零边界语义明确；合成平移 top-1 误差 `.0707 m`（h=.10）。
4. **平移搜索域**：`correlation_peaks` 在选峰前用 `valid` mask 限制 FFT lag 到 `t∈[-2,2]^3`；越界平移合成测试所有峰均在盒内；局部 `pattern_refine` 平移裁剪同一盒（D4 ICP 无界 caveat 已在计划/结果披露；dev56/named6 GT 平移 0 越界）。
5. **硬 NMS → 连续软多样性**：移除 `.20m` 硬间距拒绝，改为固定 `CORR_DIVERSITY_SCALE=0.10 m` 的迭代连续降权 `adj=C/(1+Σ exp(-d²/2σ_d²))`（`C<0` 时乘惩罚），选 top-8；无硬阈值分类。单元测试验证近峰不被硬拒绝且被降权。
6. **规范位姿去重与 refine 起点**：`pose_key` 用 sign-canonical 四元数 + 平移、固定 12 位小数表示；refine 起点对 proxy top-16 ∪ corr top-8 按 `pose_key` 精确去重（不再仅按索引），实测 dev56 starts 16–24（mean 18.64）。
7. **候选池配额实现**：`pool_counts` 真实配额填充，逐完整排序扫描直到唯一加入数满足 5/4/4；不再有重复/错误 fill 分支；dev56 56/56 为 5/4/4、13 unique；合成重复 pose 测试通过。
8. **轨迹与归因**：
   - runner 保存 `init_x/init_proxy/init_corr/init_rot/init_peak/refine_start_indices/ref_k_x/ref_k_s/n_eval_total`，写入前断言 `len(init)+Σlen(ref_k) == n_eval.total` 且 refine 轨迹数==起点数；dev56/named6 全部通过。
   - `analyze_structural_trajectory.py` 强制 schema 必需键、断言轨迹计数==NPZ/JSON 的 `n_eval.total`；未知 schema 报错。旧 `analyze_global_trajectory.py` 遇到结构 schema/无 `x_seed` 显式报错。
   - 归因拆分 structural-only D5/F1/fixed_field 与 combined 池实际选中 group（structural vs D4），不再把 D4 成功算作结构提案成功。
9. **evaluator 异常隔离**：`evaluate_global_proposal.py` 中 no-GT D5/source 分数与 GT `eval_ours_pair` 分开 try；GT 异常置 metrics RR0/bad/pose_valid=False 但保留已算出的选择分数；记录 `metric_errors/score_error_pairs`；错误 pair 保留在固定分母。
10. **成本与分阶段计时**：模块返回 normal prior / FFT / initial proxy / refine 分阶段计时、实际评估计数、`pool_counts`；runner 写入 JSON 与 meta；`META_VERSION` 记录冻结版本。
11. **测试扩展**：`test_structural_prior_correctness.py` 覆盖 FFT 平移/盒约束、旋转先验 64 starts、`optimize=False` 同批初始旋转、均匀采样、规范位姿键、软多样性、pattern refine 盒与轨迹数、池配额/去重/轨迹总数、空洞排除、GT 元数据隔离、GT token 隔离；全部断言通过。

## 契约/诚实性检查

- 提案/refine/选择路径无 GT 读取（`T_gt/source_pose/target_pose/eval_ours_pair` token 静态扫描为空；GT 元数据注入不改变提案结果）；GT 仅在离线 evaluator/analyzer 中使用。
- 无训练；无 RoMa；未引用 FreeReg 分支/缓存；无按数据集/按 pair 调的阈值判断；固定配额和连续软化公式披露。
- 评测统一 v2：全 manifest 固定分母，错误/缺候选计 RR=0/bad=True；`f1_fixed` 参照原始 D4 池 13 候选均值/方差；旧候选顺序 invariance maxdiff=0.0。
- 成本诚实：结构先验 + FFT + proxy eval 全部计入 wall；Structural 记录 32.74s/pair vs D4 block2 归档 12.05s/pair（约 2.7×），但两者计时边界不同、并发不同，不称受控算力倍率/成本匹配；D4 `n_scored=13` 是输出候选槽数不是搜索调用数；计时不含 DA3/下游，0.37 pair/s 为线性推算非实测吞吐。
- 仍开放的限制：相机链 P0（K585 仅验证 depth→cloud，RGB/DA3 未闭合）；固定 proxy≠D3(render(TQ))；dev56 非独立确认（7 scene×8 对）；D4 ICP 局部无界 vs 本方法 clip；weight_perm 是有效置换干预（保留坐标/法向/源结构），未支持目标边权-位置关联的特异收益，不否定其余几何结构作用。

## 最终复核与报告更正

同一评审线程完成最终复核：正确性修复与原始结果（dev56 共 147,160 次评估；配额 5/4/4、13 唯一候选、轨迹/归因计数；空洞法向支持；点云矩公式与直接 RMSE 误差约 1e-15）核对通过，无 CRITICAL 算法错误、无需重跑/扩展。复核指出的报告更正已全部落实：配对方向改为 D4+Structural vs merged D5 W3/L2、F1 W4/L2（7 scene×8 对，宏 RR=总体 RR，不存在 scene 权重解释）；撤回“成本匹配”表述并限定为固定槽位记录成本对照（D4 n_scored=13 是输出槽数非搜索调用数，无端到端 FPS，0.37 pair/s 为推算）；区分 refine 轨迹访问 38/56 与最终 refined 26/56、initial∪refined 29/56、pool 28/56（10 个 visited_but_not_pooled 中 9 个终点已无、仅1个池压缩丢失）；no-refine 改变保留策略非纯关闭 refine；weight_perm 作为有效置换干预解释；fixed_field RR .3929/RRE 20.22°/bad45 披露 22 RR1 中 11 也 bad、最大 RRE 176.24°。报告已按复核建议冻结为“覆盖恢复、数值增益小且证据不足、记录耗时较高；停止冻结版本、不替换默认；不证明方法无效、非成本匹配否定”。

## 最终结果摘要（详见结果文档）

- dev56（7 scene×8 对）：Structural-only D5 .3214/F1 .3393 vs D4 .3214/.3571；D4+Structural D5 .3214/F1 .3929 vs D4 .3571（F1 W2/L0 p=.5；D5 0/0）；vs D4 merged（D5 .3036/F1 .3571）：D5 W3/L2 p=1.0、F1 W4/L2 p=.6875（数值小幅正增益、证据不足）；pool RR1 28/56（Structural）、38/56（联合）vs D4 29/56、merged 33/56。
- 轨迹：初始候选 RR1 14/56、refine 轨迹访问 38/56、最终 refined 26/56、initial∪refined 29/56、最终池 28/56；10 个 visited_but_not_pooled 中 9 个在 initial∪refined 终点已不存在、仅 1 个在最终池压缩丢失，不能全归因配额。
- fixed_field RR .3929/RRE 20.22°/bad45：22 个 RR1 中 11 个也满足 bad，最大 RRE 176.24°；RR 与 bad 判据独立，须同时披露。
- 结论：结构先验恢复候选覆盖；固定选择器数值增益较小、证据不足，记录耗时较高（32.74s vs 12.05s/pair 归档记录，约 2.7×，计时边界不同非成本匹配；未测端到端 FPS）。停止冻结版本、不替换默认；结果不证明方法无效，也非同成本对照否定。
