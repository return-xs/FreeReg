# SwapView 结构先验多起点提案计划（2026-12-19，v2 冻结版）

## 研究动机

上一轮固定源视角 proxy 的盲 DE 多起点在 dev56 上 645,120 个已评估 pose 中未访问任何 RR=1 候选（56/56 unvisited），named6 同样 0/6；SO(3)×R³ 均匀盲覆盖对窄盆地的命中概率极低。评审结论：不再调盲 DE 参数，转向**利用输入结构减少无信息联合搜索、同时保留多假设**的提案生成：

1. 用源/目标结构场的**软法向分布对齐**生成多个旋转假设（无训练、无 GT、无硬阈值）；
2. 对每个旋转假设用**法向条件化 3D 结构密度互相关**生成多个平移峰假设（FFT，多峰、连续软多样性）；
3. 统一用上一轮修正后的固定源视角连续 proxy 做初筛和连续局部 refine；候选池按固定配额保留；交给冻结 D5 / 固定参照 F1 选择。

仍然沿用既有 K=585 几何约定（RGB/DA3 P0 仍开放，不宣称全链闭合），无 RoMa/FreeReg 分支缓存，不训练，不用 GT 推理；GT 只用于离线 v2 评测和轨迹归因。目标不是调参提分，而是检验“结构先验多起点 + 固定 proxy refine”能否比 D4 独立提案补回 RR1 并在固定选择器下带来收益。

## 方法设计（v2 冻结：`structural_prior_v2_fixed_20261219`）

### 输入结构表示
沿用 `fixed_field_proposal.build_fixed_source_data`：
- 源结构点 `X_s`、法向 `N_s`、边权 `w_s`（源 DA3 D1–D3 有效 coarse 网格，不填洞）；源空洞法向/深度支持严格为 `vsrc = vc * conf_s`，空洞不泄露法向支持。
- 目标结构点 `X_t=Q[pid_t]`、法向 `N_t`、边权 `w_t`（目标相机 raw z-buffer，保留原始点 ID）。

### 旋转假设：软法向分布连续对齐（无阈值）
- 从源/目标有限且非零的粗法向中**均匀采样**（`p=None`，不按范数加权；各 200，固定 seed=0），单位化。
- 目标函数（无向/平面兼容，平方点积核）：
  \[
  J(R)=\sum_{i,j}\exp\left(\kappa\left((R n_{s,i}\cdot n_{t,j})^2-1\right)\right),\quad \kappa=10
  \]
- 在 SO(3) 上解析梯度更新：`g = Σ 2κ K_ij (a_i·b_j)(a_i × b_j)`，`R ← exp([g/|g|·step]) R`；固定 64 个均匀随机初始旋转，最多 60 步，步长自适应 0.1→0.5 / 失败减半至 1e-4；**全部 64 个收敛旋转均保留**（不按 J 阈值筛选、不去重阈值）。
- 旋转先验只提供旋转，不提供平移。

### 平移假设：法向条件化 3D 结构密度互相关（FFT，零延拓 + 连续软多样性）
- 对每个旋转 R，将源结构点旋转到目标坐标 `Y=R X_s`、法向 `R N_s`；固定体素 `h=0.10 m`，在 `Y` 与 `X_t` 并集包围盒外扩 `max(4, ceil(3σ))` 体素后三线性 splat；固定 σ=0.8 体素高斯平滑，**显式零边界**（`mode='constant', cval=0` + padding ≥3σ），零延拓语义明确。
- 相关场：
  \[
  C(t)=\operatorname{corr}(\rho_s,\rho_t)+2\sum_{k=1}^3\operatorname{corr}(\rho_s n_{s,k},\rho_t n_{t,k})
  \]
  用 FFT 全平移求值；**选峰前把 lag 限制为 `t∈[-2,2]^3`**（与既有 D4 全局搜索盒一致）。
- 峰选择用**连续软多样性**（无硬 NMS 距离阈值）：从有效盒内 top-6000 网格候选开始，固定选 8 峰：
  \[
  \mathrm{adj}_i = \begin{cases}
  C_i/(1+\sum_{j\in S}\exp(-\|t_i-t_j\|^2/(2\sigma_d^2))), & C_i\ge 0\\
  C_i(1+\sum_{j\in S}\exp(-\|t_i-t_j\|^2/(2\sigma_d^2))), & C_i<0
  \end{cases}
  \]
  其中固定 `σ_d=0.10 m`（1 voxel）；逐个选 argmax，近峰连续降权但不禁止。`σ_d` 是冻结尺度，不是分类阈值。
- 这样得到 `64×8=512` 个初始位姿假设（R,t）；不依赖 D4/D5，不使用 GT。

### 连续 refine 与候选池（固定预算）
- 用修正后的固定场 proxy（`FixedSourceViewObjective`, mode=full）分块评 512 个初始位姿。
- 选 refine 起点：固定取 `proxy top-16` 与 `correlation top-8` 的并集；按**规范位姿键**去重（sign-canonical 四元数 + 平移，固定 12 位小数表示），最多 24 个；无距离阈值去重。
- 每个起点做固定坐标 pattern search：旋转步长 `[0.15, 0.075, 0.0375, 0.01875, 0.009] rad`，平移步长 `[0.20, 0.10, 0.05, 0.025, 0.0125] m`，每级最多 2 次移动；**局部 refine 平移裁剪到 `[-2,2]^3`**（与初始搜索同盒；D4 的 ICP 局部更新无界，此差异披露）。记录全部评估轨迹与每阶段计时、实际 proxy 评估数。
- 候选池 13 槽（固定配额 + 规范位姿精确去重；遍历完整排序直到成功加入唯一数满足配额，记录实际组数）：
  - 5 个 refined top proxy（按 proxy 分数排序扫描）
  - 4 个 initial top proxy（在余下位置，扫描完整 proxy 排名）
  - 4 个 initial top correlation（扫描完整 correlation 排名）
  - 记录 `pool_counts`；不足时如实少槽，不越配额补。
- 下游冻结选择器：D5 top1 / F1（固定参照原始 D4 13 候选的均值/方差）；与 D4 原池、D4 两块合并、D4+结构池做离线 v2 比较；`pool_has_RR1` 仅作机制诊断。

### 评测/归因实现约定
- `evaluate_global_proposal.py` 中 no-GT 选择器分数（D5/source）与 GT 指标 `eval_ours_pair` 分开 try：GT 指标异常置 RR=0/bad=True 但不清空已算出的选择分数；记录 `metric_errors/score_error_pairs`；所有 manifest pair 保留在固定分母，错误行计 RR=0/bad=True。
- 轨迹 NPZ 保存 `init_x/init_proxy/init_corr/init_rot/init_peak/refine_start_indices/ref_k_x/ref_k_s/n_eval_total`；runner 与 analyzer 断言轨迹总评估数 == `n_eval.total`，未知/旧 schema 直接报错；归因拆分 structural-only D5/F1/fixed、combined 中实际选中 Structural 与 D4 的成功（不能把 D4 成功算作结构提案成功）。

### 预算与成本
- 旋转先验：64 starts × ≤60 iter × 2×200 法向矩阵点积；纯 CPU 线性代数。
- 相关性：64 次四通道相关（每次 4 个 `fftconvolve`：1 个密度通道 + 3 个法向通道；h=0.10、σ=0.8、显式零 padding≥3σ + 选峰前盒约束）；法向核每次最多 200×200 配对。
- proxy：512 初始；每个 refine ≤ 5 级×2 iter×12 邻居 + 1 = 121 次（最多 24 起点 → ≤2904）；总计最多 3416 次，实际按轨迹计数。
- 参数全部为固定物理/分辨率/数值常数：64/200/κ10/60 iter/h0.10/σ0.8/nw2/σ_d0.10/M8/盒[-2,2]³/配额5-4-4/key12dec；未在 dev56 上按 RR 调参。

## 质量控制与实验设计（已执行冻结版）

1. 断言正确性回归（`test_structural_prior_correctness.py` + `test_global_proposal_correctness.py`）：FFT 合成平移 top-1 误差 `.071 m`、lag 盒约束、法向先验合成旋转 min RRE `<0.001°`、`optimize=False` 同一批初始旋转、均匀法向采样（无范数加权）、规范位姿键/去重、连续软多样性无硬拒绝、pattern search 轨迹计数与平移盒、池配额/扫描去重（合成 5/4/4）、轨迹总数一致、源空洞法向支持为 0、GT 元数据改变不影响提案/选择、GT token 隔离、proxy scalar=batch。
2. named6（极端失败 case；仅作正确性 sanity，不作为调参/停止依据）→ 固定 dev56（56 对 = 7 scene×8 对，scene 宏平均）主实验：四池 × D5 / fixed-ref F1 / source / fixed_field；paired W/L + 双侧 McNemar；报告 macro RR/bad/RRE/RTE、pool RR1/near、wall、proxy eval。
3. 固定候选槽位、记录成本的对照（**非受控同成本/非等算力**）：D4 block2（seeds=(2,3) 独立 13 槽）vs Structural（13 槽），比较单独池 RR1、追加到 D4 后的联合池、选择器增益、归档 wall 记录与 proxy eval 计数；两者计时边界不同，2.7× 仅作记录比值，不称成本匹配；D4 原池/两块合并表保留为固定配置参照。
4. 最小机制消融（dev56，同冻结代码，仅切换预注册开关）：
   - `no-rotation-opt`：使用同一批 64 个初始随机旋转，不做法向梯度上升；
   - `no-translation-prior`：保留优化后旋转，但每旋转用固定随机 8 个平移（seed=101，均匀 [-2,2]³）替代 FFT 峰；
   - `no-refine`：复用已保存的 512 初始候选，按同一 fixed-field proxy 取 top-13 组成池；该配置同时改变输出保留策略，不是仅关闭 refine 的完全隔离消融；
   - 置换干预：`weight_perm`（目标边权按固定 per-pair permutation 打乱，选峰与 proxy 均使用置换后权重；保留坐标、法向和源结构，只破坏目标边权-位置关联）。
5. 披露：相机链 P0 开放（K585 仅验证 depth→cloud）；固定 proxy 不等价 D3(render(TQ))；dev56 样本共享 target/跨角色帧、非独立确认；D4 ICP 局部无界 vs 本方法局部 clip；不进行 confirm/test 调参。

## 结果索引
- `output/freereg_swapview/structural_named6_v2.json`、`eval_structural_named6_v2.json`、`trajectory_structural_named6_v2.json`
- `output/freereg_swapview/structural_ind56_v2.json`、`eval_structural_ind56_v2.json`、`summary_structural_ind56_v2.json`、`trajectory_structural_ind56_v2.json`
- 消融/对照：`eval_structural_ind56_v2_{no_rot_opt,no_trans_prior,no_refine,weight_perm}.json`
- 流程图：`idea-stage/figures/structural_prior_flow.png`（脚本 `draw_structural_prior_flow.py`）
- 正式报告：`idea-stage/SWAPVIEW_STRUCTURAL_PRIOR_RESULTS_20261219.md`、实现/审计：`idea-stage/SWAPVIEW_STRUCTURAL_PRIOR_AUDIT_20261219.md`
