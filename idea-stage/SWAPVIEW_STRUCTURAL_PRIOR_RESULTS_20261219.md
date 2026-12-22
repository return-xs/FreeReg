# SwapView 结构先验多起点提案：冻结版结果（2026-12-19，v2）

## 研究动机

上一轮固定源视角修正 proxy + 盲 SO(3)×R³ DE 多起点在 dev56 645,120 个评估 pose、named6 69,120 个评估 pose 中均未访问任何 RR=1 盆地（56/56、6/6 unvisited）。本方向不再调盲搜索参数，转而用输入结构场提供旋转假设（软法向分布对齐）与平移假设（法向条件化 3D 密度互相关 FFT 多峰），仅用固定源视角 proxy 做初筛/连续局部 refine，在固定选择器与固定预算下检验能否补回 RR1 并产生选择收益。不训练、不用 GT 推理、无 RoMa/FreeReg 分支缓存；GT 只用于离线 v2 评测和轨迹归因。

## 冻结实现（v2，`structural_prior_v2_fixed_20261219`）

代码：`experiments/freereg_swapview/structural_prior_proposal.py`、`run_structural_prior.py`、`evaluate_global_proposal.py`、`analyze_structural_trajectory.py`；计划/图：`idea-stage/SWAPVIEW_STRUCTURAL_PRIOR_PLAN_20261219.md`、`idea-stage/figures/structural_prior_flow.png`。

- 旋转先验：有效粗法向均匀采样 200/侧（`p=None`，seed 0），SO(3) 梯度上升最大化 `J(R)=Σ exp(κ((R n_s·n_t)^2−1))`，κ=10，64 个固定随机初始旋转，最多 60 步，保留全部 64 个旋转（无阈值筛选/去重）。合成旋转检查 min RRE `<0.001°`（64 starts）。
- 平移先验：每旋转在显式零延拓（padding≥3σ=max(4,ceil(3σ)) 体素、`mode='constant', cval=0`）的 3D splat/Gaussian（h=0.10m，σ=0.8 体素）上计算 `C(t)=corr(ρ_s,ρ_t)+2Σ_k corr(ρ_s n_s,k, ρ_t n_t,k)`；FFT 选峰前将 lag 限制在 `t∈[-2,2]^3`；连续软多样性选 top-8 峰（固定 σ_d=0.10m，`adj=C/(1+Σexp(-d²/2σ_d²))`，无硬 NMS 距离阈值）→ 512 个初姿。
- 固定源视角 proxy 分块评 512；refine 起点为 proxy top-16 ∪ corr top-8，按规范位姿键（符号规范四元数 + 平移，12 位小数表示）去重（≤24）；固定 pattern search（rot `[.15,.075,.0375,.01875,.009]` rad，trans `[.20,.10,.05,.025,.0125]` m，≤2 moves/level），局部平移裁剪 `[-2,2]^3`（D4 ICP 局部无界，此差异已披露）；记录轨迹与分阶段计时。
- 候选池 13 槽固定配额：5 refined → 4 init proxy → 4 init corr；每类遍历完整排序直到唯一加入数满足配额，规范位姿去重，记录实际 `pool_counts`（dev56 全部 56/56 为 5/4/4，13 unique）。
- 评测/归因：no-GT 选择分数与 GT `eval_ours_pair` 分开 try，GT 异常不清空选择分数；轨迹 NPZ 断言总评估数 == `n_eval.total`、未知 schema 报错；归因拆分 structural-only 与 combined 中实际选中的 Structural/D4，不把 D4 成功计入结构提案。
- 源空洞修复：`fixed_field_proposal.build_fixed_source_data` 使用 `vsrc=feat_s['vc']*conf_s` 传入 objective 与 data；空洞法向支持严格为 0（断言通过）。

正确性回归（`correctness_structural_prior.json` / `correctness_global_proposal.json`）全部 assert 通过：FFT 合成平移 top-1 误差 `.0707 m`（h=.10）、lag 盒约束、法向先验合成旋转 `<0.001°`、`optimize=False` 复用同批初始旋转、均匀法向采样统计（102/200）、规范位姿去重、软多样性（0.05m 近峰连续降权且不硬拒绝）、pattern refine 轨迹数=评估数、池配额 5/4/4、轨迹总数一致、源空洞支持 0、GT 元数据不影响提案、GT token 隔离、proxy scalar=batch。

## 1. named6 sanity（仅正确性检查，6 对，0 error）

| 池/选择 | D5 RR / bad | fixed-ref F1 RR / bad | source RR / bad | fixed_field RR / bad | pool has RR1 / near |
|---|---|---|---|---|---|
| Structural-only (`global`) | .125 / 6 | .125 / 6 | .375 / 5 | .375 / 5 | 3/6 / 3/6 |
| D4 orig | .0 / 6 | .0 / 6 | .0 / 6 | — | 0/6 / 1/6 |
| D4 blocks merged | .0 / 6 | .0 / 6 | .25 / 6 | — | 1/6 / 1/6 |
| D4+Structural | .125 / 6 | .125 / 6 | .375 / 5 | — | 3/6 / 4/6 |

轨迹：init RR1 0/6，refine 5/6，pool 3/6；categories unvisited 1、visited_but_not_pooled 2、pooled_but_not_selected 2、structural_selected 1；combined F1 选中 Structural 2 对（RR1 1 对）/ D4 4 对（RR1 0 对）。named6 仅作 sanity，不作为 dev56 停止或调参依据。

## 2. 固定 dev56 主实验（56 对 = 7 scene × 8 对，scene 宏平均，0 infra / 0 metric / 0 score error）

| 池 | 选择器 | macro RR | bad_total | RRE mean° | RTE mean m | pool RR1 / near |
|---|---|---|---|---|---|---|
| D4 orig (13) | D5 | .3214 | 46 | 5.77 | .216 | 29/56 / 46/56 |
| D4 orig | F1 fixed-ref | .3571 | 45 | 5.78 | .204 | |
| D4 orig | source | .3036 | 48 | 6.51 | .202 | |
| Structural-only (13) | D5 | .3214 | 48 | 7.77 | .264 | 28/56 / 42/56 |
| Structural-only | F1 fixed-ref | .3393 | 47 | 10.24 | .284 | |
| Structural-only | source | .3571 | 46 | 14.46 | .320 | |
| Structural-only | fixed_field | .3929 | 45 | 20.22 | .394 | |
| D4 blocks merged (26) | D5 | .3036 | 44 | 5.78 | .214 | 33/56 / 48/56 |
| D4 blocks merged | F1 fixed-ref | .3571 | 44 | 5.76 | .200 | |
| D4+Structural (26) | D5 | .3214 | 45 | 5.72 | .213 | 38/56 / 54/56 |
| D4+Structural | F1 fixed-ref | .3929 | 43 | 5.68 | .198 | |
| D4+Structural | source | .3750 | 44 | 12.94 | .252 | |

配对比较（固定分母，错误计 RR0/bad）：

| 比较 | D5 W/L, McNemar p | F1 W/L, McNemar p |
|---|---|---|
| D4+Structural vs D4 | 0/0, p=1.0 | 2/0, p=.5 |
| D4+Structural vs D4 merged | 3/2, p=1.0 | 4/2, p=.6875 |
| Structural-only vs D4 | 7/7, p=1.0 | 8/9, p=1.0 |

- F1 旧候选参照顺序 invariance maxdiff=0.0；全样本固定分母。
- 池覆盖：Structural 28/56（与 D4 29/56 相当），D4+Structural 38/56（高于 D4 29 与 D4_merged 33）；但联合池选择阶段仅 3 对实际选中 Structural（F1；D5 仅 1 对），其余选中 D4。D4+Structural 相对 D4：F1 W2/L0（p=.5）、D5 W0/L0；相对 D4 merged：D5 W3/L2（p=1.0）、F1 W4/L2（p=.6875）——即相对两块合并 D4 有数值上小幅正增益，但证据不足（不显著）；相对单块 D4 F1 也仅 2/0（p=.5）。dev56 实际为 7 scene×8 对，宏 RR 与总体 RR 相等，不存在 scene 权重导致方向不一致。Structural-only 的 D5 与 D4 相同（W7/L7），F1 略低（W8/L9）。
- fixed_field 披露：RR .3929（22/56）但 RRE 20.22°、bad45 并不矛盾；22 个 RR1 中有 11 个同时满足 bad 条件，最大 RRE 约 176.24°——RR 按目标点云 RMSE<0.1m，bad 含 RRE≥5°/RTE≥0.1m 等独立判据；不能只报较高 RR。
- 轨迹归因（56 对）：初始候选 RR1 14/56；**refine 轨迹访问** RR1 38/56（不等于 refine 最终输出命中）；最终 `refined_candidates` RR1 26/56；initial ∪ 最终 refined 29/56；最终 13 槽 pool 28/56；structural-only F1 选中 19/56。categories：unvisited 18、visited_but_not_pooled 10、pooled_but_not_selected 9、structural_selected 19（structural-only F1）。10 个 visited_but_not_pooled 中，9 个在 initial ∪ refined 终点集合中已不存在，只有 1 个是在最终 13 槽压缩时丢失；不能把这 10 个全部归因于 13 槽配额。combined F1 选中 Structural 3 对（RR1 3）/ D4 53 对（RR1 19）；combined D5 选中 Structural 1 对（RR1 1）/ D4 55 对（RR1 17）。

### 成本（记录值，非受控算力对照）
- Structural 每对 wall（jobs=12，单进程单线程）：mean 32.74s、median 32.25s、max 77.95s；其中 prep 1.05s、normal prior .29s、FFT 16.21s、initial proxy 3.09s、refine 12.07s；初始+refine proxy 评估 mean 2627.9（2256–3368），refine 起点 mean 18.64（16–24）。不报告端到端 FPS：以上计时不含 DA3 推理和完整下游选择；若按单对记录均值折算约 0.031 pair/s/worker，12 workers 的 0.37 pair/s 只是线性推算而非实测吞吐。
- D4 block2（13 槽）记录 per-pair mean 12.05s（median 11.90s；数据来自已有归档 `tf_candidates_ind56_block2.json`）；D4 orig 11.94s。2.7× 是两个归档计时记录的比值，**两者计时边界不同，不能称受控算力倍率/成本匹配**。D4 文件 `n_scored=13` 是输出候选槽数（`len(uniq)`），不是搜索调用数，不能用它比较 proxy 评估数。
- 预算口径修正：64 次旋转假设对应 64 次**四通道相关**（每次 4 个 `fftconvolve`：1 个密度通道 + 3 个法向通道）；法向核涉及最多 200×200 配对；先验/FFT 开销计入 wall。
- 相机/几何 caveat：K585 仅验证 GT depth→target cloud 链，RGB/DA3 P0 仍开放；固定 proxy 不等价 D3(render(TQ))；dev56 56 对共享 target/跨角色帧，非独立确认；dev56/named6 GT 平移均在 `[-2,2]^3` 内（0/56、0/6 越界），但 D4 ICP 局部无界 vs 本方法 clip 已披露。

## 3. 固定候选槽位、记录成本的对照与机制消融（dev56，冻结代码；非受控同成本）

| 配置 | Structural-only D5 / F1 RR | fixed_field / source RR | bad (D5/F1) | pool RR1 | D4+该池 F1 RR | 备注 |
|---|---|---|---|---|---|---|
| 主 Structural (13 槽) | .3214 / .3393 | .3929 / .3571 | 48/47 | 28/56 | .3929 | mean wall 32.74s/pair |
| D4 block2 (13 槽) 单独 | — | — | — | 29/56 | 与 D4 merged 同（F1 .3571） | mean wall 12.05s/pair；D4 merged pool 33/56 |
| no-rotation-opt | .0536 / .0536 | .0714 / .0714 | 56/56 | 4/56 | .3571 | 同批 64 初始旋转；D5/F1 与 D4 无增益 |
| no-translation-prior | .0714 / .0714 | .0714 / .0536 | 54/54 | 4/56 | .3571 | 每旋转 8 个固定随机平移；同上 |
| no-refine（复用512初候选 top13 proxy） | .1964 / .1964 | .1964 / .1607 | 49/49 | 12/56 | .3571 | 零额外搜索；refine 贡献明显 |
| weight_perm 置换干预 | .2857 / .3929 | .3036 / .3393 | 46/44 | 28/56 | .3929 | 保留坐标/法向/源结构，仅打乱目标边权-位置关联；F1 相对主版 W7/L4、D5 W4/L6 |

- 消融结果：移除旋转先验优化、移除平移结构先验、或直接使用初始候选 top13 池，**这些冻结消融配置的候选覆盖明显下降**（pool RR1 从 28/56 降至 4/56、4/56、12/56）；覆盖提升并未转化为稳定选择收益。注意 `no-refine` 使用全部初始候选的 proxy top13，改变了输出保留策略，不是仅关闭 refine 的完全隔离消融。
- `weight_perm` 是有效干预（确实把置换后的目标权重用于 FFT 与 proxy，保留坐标、法向和源结构，只破坏目标边权与位置关联）：pool RR1 仍 28/56；相对主版 F1 .3929 vs .3393（逐对 W7/L4），D5 .2857 vs .3214（W4/L6）。本次干预未支持目标边权与位置关联对覆盖及 F1 的特异收益；不否定其余几何结构的作用，也不因“未按预期退化”而丢弃该结果。
- 消融/干预的运行并发与阶段壁钟有波动（部分用 jobs=24），wall 仅作记录，不用于宣称等算力；proxy eval 数/n_starts 为实际计数。

## 结论（停止该冻结版本，不替换默认；数值小幅增益但证据不足）

**冻结表述**：结构先验在开发集上恢复了候选覆盖；固定选择器的数值增益较小，尚不足以支持可靠改进，记录耗时也较高。因此停止该冻结版本，不替换默认流程。该结果不证明方法无效，也不是同成本对照下的否定结论。

1. 候选覆盖：dev56 上初始候选 RR1 14/56、refine 轨迹访问 38/56、最终 refined 候选 26/56、initial ∪ refined 29/56、最终 13 槽 pool 28/56；named6 从 D4 的 0/6 提升到 pool 3/6、structural-only 选择 1/6。消融配置显示结构先验与 refine 对覆盖重要，但 `no-refine` 改变保留策略，不能据此称模块完全隔离的“均必要”。
2. 选择表现：Structural-only D5 .3214 与 D4 持平、F1 .3393 低于 D4 .3571；D4+Structural 相对 D4 F1 .3929 vs .3571（W2/L0，p=.5）、D5 0/0；相对 D4 blocks merged D5 .3214 vs .3036（W3/L2，p=1.0）、F1 .3929 vs .3571（W4/L2，p=.6875）——有数值上小幅正增益，但配对检验均不显著、证据不足。覆盖提升主要发生在 D4 未选中或选择器仍选 D4 的 pair。
3. 成本：Structural 记录 mean 32.74s/pair vs D4 block2 归档记录 12.05s/pair（约 2.7×，计时边界不同，非受控算力对照）；不含 DA3/下游，未测端到端 FPS。fixed_field 选择 RR .3929 但 RRE 20.22°/bad45（22 个 RR1 中 11 个也 bad，最大 RRE 176.24°），须同时披露，不能只报较高 RR。
4. 按预注册不调参、不按 dev56 改配额/σ/盒/特征；本冻结版本停止、不替换默认 D4/D5，不宣称可靠改进/相机链闭合/独立确认。若继续该方向需要新的机制级假设（而非本版参数调优）。

## 产物索引
- 主实验：`output/freereg_swapview/structural_ind56_v2.json`、`eval_structural_ind56_v2.json`、`summary_structural_ind56_v2.json`、`trajectory_structural_ind56_v2.json`、`trajectories/structural_ind56_v2/`
- named6：`structural_named6_v2.json`、`eval_structural_named6_v2.json`、`trajectory_structural_named6_v2.json`
- 消融/对照：`eval_structural_ind56_v2_{no_rot_opt,no_trans_prior,no_refine,weight_perm}.json` 及对应候选/日志
- 测试：`output/freereg_swapview/correctness_structural_prior.json`、`correctness_global_proposal.json`
- 计划/图/实现审计：`idea-stage/SWAPVIEW_STRUCTURAL_PRIOR_PLAN_20261219.md`、`idea-stage/figures/structural_prior_flow.png`、`idea-stage/SWAPVIEW_STRUCTURAL_PRIOR_AUDIT_20261219.md`
