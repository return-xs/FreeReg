# 结构场系统拆分：统一 D1–D3 核心 + 按分支 representation（2026-12-19）

## 研究动机

上一轮把 TF-Global V2 默认的 D4/D5 结构缓存（`structural_cache/src` 2500 点 + `tgt_conf_adap_v2` 2500 点）直接作为 Structural-prior v2 的输入后，dev56 出现明显退化：虽然提案耗时下降（32.74→23.95 s/pair），但冻结 `rot_cluster10` 选择后 RRE<10 由 54/56 降到 50/56、RRE mean 由 4.95° 升到 10.19°、高 27 对 mean 由 5.99° 升到 13.23°。场级审计已定位原因：

1. 源侧 dense grid 为 19200 个有效粗格点，D3 缓存是它的 2500 点子采样；旋转先验从 200 个均匀法向样本做非凸 SO(3) 梯度上升，对采样集合敏感；FFT 结构相关的点密度也变化。
2. 目标侧 `tgt_conf_adap_v2` 是填洞渲染、raster 坐标、conf_floor=0.5 的 2500 点场；SPv2 proxy 原本依赖 raw z-buffer 可见区、不填洞、原始点云坐标 `Q[pid_t]` 与 raw `edge*conf`。填洞场的 support/edge 在部分 pair 上削弱正确姿态优势。
3. 候选分布漂移与槽位共识选择头耦合，尾部离群放大。

根因不是“两侧必须用不同边缘提取器”，也不是 D1–D3 数学算子必须分叉；而是**同一个 D1–D3 需要向不同下游任务暴露不同的结构场 representation**，不能把面向 D4/D5 固化的一种 `.npz` 缓存强塞给所有分支。本实验检验这个拆分：把 D1–D3 核心统一成一个实现，独立构造（a）dense source grid、（b）2500 点 D4/D5 缓存、（c）raw target field、（d）filled target field，分别由 TF-Global D4/D5 分支与 Structural-prior v2 分支按需读取；随后在固定 dev56 上做 representation 2×2 对比，验证 representation 是否解释上一轮退化，并检验统一实现可复现既有结果。

## 拆分后的系统

### 1) 唯一 D1–D3 底层实现：`experiments/freereg_swapview/d1d3_core.py`

固定为既有算子链：

```text
D = depth (float32, holes=0)
  └─ D1 local_features(D, K, stride=4) → feat {X,N,Dc,tangent_res,vc,D,valid,logD,invD}
       └─ D2 plane_mixture(feat, k_max=6) → probabilistic plane mixture
            └─ D3 continuous_edge_field(feat, mix)['edge_score'] → raw continuous edge field
```

输出 `(feat, raw_edge_field)`；不训练、无 GT、无阈值分类。`swapview_common.edge_field`、source/target representation builder、Structural-prior proxy 均复用这一实现；旧 `fixed_field_proposal`/`d3cache_proposal` 仅作为等价性对照与历史复现。

### 2) 四类 representation（显式命名、各自存储/参数、不共享 D4/D5 固化缓存）

| 名称（代码常量） | 用途分支 | 点数/支撑 | 坐标与填洞 | 权重约定 |
|---|---|---|---|---|
| `dense_source_grid` | SPv2 源侧提案与 dense proxy | 源 D1–D3 全部有效粗格点（7Scenes 19200） | DA3 depth dense 有效格，无填洞 | `E_s = raw_edge * conf_s`（source conf=1），`vsrc=vc*conf_s`；权重不过 max 归一化 |
| `point_cache_2500` | TF-Global D4/D5 源/目标点表示；SPv2 可选源表示 | 从 dense D1–D3 有效点确定性采样 `maxpts=2500, seed=1`（排序索引） | 点坐标/法向/切残差取自用同一 D1–D3 的 dense 场 | `wP = raw_edge / max(raw_edge_valid)`（D4/D5 缓存约定）；按缓存精度保存/读取（float32 → float64） |
| `raw_target_field` | SPv2 目标侧提案与 proxy | raw z-buffer 有效粗格点数可变（dev56 约 1107–11303，mean 6622） | **不填洞**；目标点坐标取原始点云 `Q[pid_t]`，目标法向/权重来自 raw 渲染 D1–D3 | `w_t = raw_edge * conf_t`（无 max 归一化、无 fill） |
| `filled_target_field` (`tgt_conf_adap_v2`) | TF-Global D4/D5 目标默认；SPv2 可选目标表示 | 填洞渲染 D1–D3 上确定性采样 2500 点 | 最近邻填洞 D1–D3 后 raster backprojection 点 `P`；预 splat support 计 spacing/conf | `wP = (raw_edge/max) * (0.5 + 0.5*conf)`，conf_floor=0.5 |

补充：
- `dense_source_grid` 和 `point_cache_2500` 都由同一次 `compute_d1_d3_fields(Ds, K, stride=4)` 输出派生；2500 点 representation 只做确定性子采样与缓存归一化，不重新定义边缘算子。
- `raw_target_field` 和 `filled_target_field` 都由同一次 D1–D3 核心从各自渲染深度计算；区别是渲染/填洞/坐标/权重 representation，而不是两层算子。
- TF-Global D4/D5 分支继续使用冻结 `point_cache_2500` 源 + `filled_target_field` 目标（历史默认配置）；SPv2 分支默认继续使用 `dense_source_grid` 源 + `raw_target_field` 目标，不共用 D4/D5 `.npz` 作为输入契约。
- 所有 representation 都记录点数、权重和、权重约定、来源与共享核心 ID；分支只读取自己声明的 representation。

### 3) 分支连接

- **TF-Global D4/D5 分支（基线，不改内部）**
  - 读 source `point_cache_2500` + target `filled_target_field` 2500 点云，输出冻结 13 个 D4 候选（dev56 使用既有 `tf_candidates_ind56.json` 不变）。
- **SPv2-rawfield 主分支（默认）**
  - 源 `dense_source_grid`（提案点 + proxy dense 场）；目标 `raw_target_field`。
  - 旋转先验 64 starts × 200 法向（seed0, κ=10）；每旋转 FFT 相关 8 峰，512 初姿；`FixedSourceViewObjective` proxy + pattern refine；配额 5/4/4 → 13 槽。参数全部沿用冻结 v2，不调参。
- **SPv2 representation 消融分支（本轮实验）**
  - 在 SPv2 提案/proxy 的输入接口上切换 source ∈ {`dense_source_grid`, `point_cache_2500`} 与 target ∈ {`raw_target_field`, `filled_target_field`}，共 2×2=4 个组合；其余算法参数、预算、D4 13 槽、`rot_cluster10` 选择头全部冻结相同。
  - 对每个组合：SP13 + D4 13=26 槽，取 `T_s2t` 旋转，σ=10° 高斯核槽位共识 top-1；按统一 v2 协议在 dev56 离线评测。

## 实验设计（dev56，固定 56 对）

- 数据/分母：`output/freereg_swapview/independent_pairs.json` 56 对（7 scene×8），全 56 对固定分母；0 error 才计入完整结果；错误/缺失保留分母并计 invalid/0。
- 4 个 representation 组合：
  1. `dense_source_grid + raw_target_field`（既有主配置，作为预期复现对照）
  2. `dense_source_grid + filled_target_field`
  3. `point_cache_2500 + raw_target_field`
  4. `point_cache_2500 + filled_target_field`（上一轮直接 D3 缓存输入的预期近似复现；若与旧 `structural_ind56_v3_d3cache` 有微小数值差异，报告 difference，不隐藏）
- 统一评测输出：每组合保存候选 JSON、逐对 RRE/RR/RTE/bad 与池 oracle min RRE/<5/<10；主表报告 scene 宏平均 RRE mean/median、RRE<5/<10 计数与率、RR、bad_total、RTE mean/median、候选池 oracle；并报告每组合提案耗时 mean/median。
- 与基线比较：固定 D4 13 槽同池（selection 只换 SP representation），以及 D4 13 槽独立 D5/F1 参考值从既有冻结结果引用；不重新调选择器。
- 质量控制：
  1. 现有 `test_structural_prior_correctness.py` 与 `test_global_proposal_correctness.py` 基线回归通过；
  2. 新 core 与旧 `TF.local_features/plane_mixture/continuous_edge_field` 在 dev56 抽样上逐字段数值一致（`max abs diff=0`/浮点容差）；
  3. 新 builder 四个组合与旧 `build_fixed_source_data`、`build_d3cache_source_data`（分别对应组合1/4）在 dev56 抽样点云/场/objective score 等价性校验；
  4. named6 sanity（6 对×4 组合）先跑通 0 error、13 槽契约、无 NaN；
  5. dev56 全 56×4 对运行，所有 pair 0 infrastructure/selection/metric error；逐对复核 26 槽索引/配额/来源；
  6. 选择器/评测的 GT 只离线评测；提案/选择路径无 GT、无训练、无 RoMa、无 FreeReg 缓存/分支、无阈值分类。
- 热启动/预期与停止规则：不根据 dev56 结果调任何常数；4 组合全部跑完并报告；若出现构建错误，按 code review 修复后重跑受影响的完整组合，不挑选“最好组合”后只报该结果。

## 限制与披露

- dev56 是多轮使用的开发集，所有对比为探索性、非独立确认；p 值如报告需声明未做多重校正。
- 不重启全量评测；全量 manifest 分母不在此轮。
- 相机链 P0 仍未闭合（K585 depth→cloud 既有约定）；`proxy ≠ D3(render(TQ))` 仍成立。
- representation 消融不是“D1–D3 换算法”的消融：D1–D3 完全相同，仅改变 representation/采样/填洞/坐标/权重/分支读取。
- 所有候选为 pose-only，IR/FMR 按协议 N/A；RRE/RTE 使用所有 pose-valid 对；RR 使用固定目标 cloud 上 RMSE<0.1m。
- 计时不含 DA3/结构缓存预构建/下游精位姿，不称为端到端 FPS。

## 文件与产物

- 计划/图：本文件、`idea-stage/figures/structure_rep_split_flow.png`
- 代码：`experiments/freereg_swapview/d1d3_core.py`、`structure_representations.py`、`run_structural_prior.py`、`analyze_representation_matrix.py`
- 产物：`output/freereg_swapview/structural_ind56_rep_{dense_grid,point2500}_{raw,filled}.json`、`representation_matrix_dev56_v1.json`、`validate_representation_equivalence.json`
- 结果：`idea-stage/STRUCTURE_REPRESENTATION_SPLIT_RESULTS_20261219.md`

## 评审后修订（2026-12-19，正式实验前冻结）

评审（Codex 线程 `01a28e1a-cd68-7ab0-b25d-d3114e231e2d`）指出的问题已落实：

1. **锁定环境与真 legacy 重放**：正式实验统一使用 `conda return-freereg` 解释器（Python 3.8.5 / NumPy 1.23.1 / SciPy 1.9.1 / OpenCV 4.3.0，`OMP/OPENBLAS/MKL_NUM_THREADS=1`），输出 meta 记录 `environment`。`run_structural_prior.py` 的旧 `--input-mode fixed` 仍调用旧 raw-field builder，`--input-mode d3cache` 仍真实读取冻结缓存（不改为在线重建）；新 representation 路径仅在显式 `--source-rep/--target-rep` 时启用、独立版本 `structural_prior_v2_representation_split_20261219`。历史缓存/端点与新建路径分别报告，不把跨环境缓存差异说成容差。
2. **RNG 解耦**：`structural_prior_proposal.py` 新增 `rng_mode='legacy'|'independent'`。legacy 保持单 RNG 顺序消耗用于历史复现；正式 representation 实验固定 `independent`：source normal 采样、target normal 采样、rotation starts 使用三个独立 `RandomState(0)` 流，四组合旋转起点完全相同，避免改变点数连带改变目标采样/旋转初始化。meta 明确记录 `rng_mode` 与三个 stream seed。
3. **proxy 契约显式化与控制**：`source_branch_views` 的 proposal 与 proxy 字段分别记录。主 4 组合保留历史行为：`dense_source_grid` proxy 用 raw_edge*conf dense 场；`point_cache_2500` proxy 用它历史缓存约定 `raw_edge/max` dense 场。另加 2 个固定 proxy 控制：source 仍为 `point_cache_2500` proposal，但 proxy dense 固定为 `dense_source_grid` raw 场（`source_proxy_contract='fixed_dense_raw'`），从而分离“2500 点采样”和“proxy 权重缩放”的贡献。正式矩阵共 6 组合：
   - `dense_grid+raw`、`dense_grid+filled`、`point2500+raw`、`point2500+filled`；
   - `point2500+raw|fixed_dense_raw_proxy`、`point2500+filled|fixed_dense_raw_proxy`。
4. **权重/ID 契约**：所有新 representation 在消费边界统一 `max(w,0)` 并记录 `negative_weight_clamped` 计数（与旧 cache loader clamp 约定一致）；raw/filled 分别记录 `pid_space`（原始点云索引 vs 局部采样索引）和 `radius_px`/`radius_policy`。D1–D3 仍唯一实现 `d1d3_core.compute_d1_d3_fields`；`swapview_common.edge_field` 也调用该 core。
5. **正式验收/证据**：`validate_representation_equiv.py` 改为显式 `passed`/失败退出码，独立直接调用 TF D1–D3 验证 core、验证 dense+raw 与旧 builder 精确一致；point2500+filled 新建路径与跨环境冻结缓存差异单列 `exact_equality` 披露，不靠容差宣称等价。`analyze_representation_matrix.py` 重写为：全局 schema/env/组合配置失败则阻断正式表；逐对契约失败/缺失保留固定 56 分母并标 invalid；先完成全部无 GT 选择并保存 26 槽分数/选中索引/来源/T，再离线逐对评测（GT/点云/指标异常隔离）；选择前逐槽 `valid_T`，26 槽不完整即该对 invalid 不缩池；oracle 仅统计有效候选并记录 `n_valid_candidates`；输出完整 per-pair RRE/RTE/RMSE/RR/pose_valid/bad/T/选择证据、per-scene 有效数、pooled oracle 与固定 high27（来自冻结 `rre_cluster_selection_ind56_v2.json`）及计时分量；TF-Global V2 D5 top1 基线直接由冻结 D4 `best_T` 在同一评测器重算。
6. **规范环境说明**：冻结缓存与历史 D4 pool 是旧环境产物；新 representation 路径在同环境重算，可能与旧缓存有差异，正式报告同时给出旧端点候选/结果与新建路径结果并披露，不混为同一产物。
