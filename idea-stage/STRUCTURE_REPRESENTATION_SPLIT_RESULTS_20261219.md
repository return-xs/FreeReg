# 结构场系统拆分：统一 D1–D3 + 多 representation 的 dev56 对比（2026-12-19）

## 研究动机与问题

TF-Global V2 默认配置（`structural_cache/src` 2500 点源缓存 + `tgt_conf_adap_v2` 2500 点填洞目标缓存）面向 D4/D5 点云匹配。上一轮直接把这份 D4/D5 缓存作为 Structural-prior v2 的输入，dev56 出现尾部退化（`RRE<10` 54→50/56，RRE mean 4.95°→10.19°，高27 mean 5.99°→13.23°）。场级审计表明：同一 D1–D3 算子需要面向不同下游分支暴露不同结构场 representation，而不能用一份被 D4/D5 固化的 `.npz` 强塞所有分支。本轮把系统拆为唯一 D1–D3 core + 四类显式 representation，并在固定 dev56 上运行 2×2 主矩阵 + 两个固定 proxy 控制，检验 representation 差异并保持历史端点可复现。

## 实现（代码与流程图）

- 统一 D1–D3：`experiments/freereg_swapview/d1d3_core.py`；`compute_d1_d3_fields(D,K,stride=4)` 调用 `local_features → plane_mixture(k_max=6) → continuous_edge_field`，无训练/无 GT/无阈值。`swapview_common.edge_field` 也调用该 core。
- Representation 层：`experiments/freereg_swapview/structure_representations.py`（`structure_representations_v2`）
  - `dense_source_grid`：源 dense 粗格点（dev56 19200），`E_s=max(raw_edge*conf,0)`，`vsrc=vc*conf`；
  - `point_cache_2500`：由同一 D1–D3 dense 场确定性采样 `maxpts=2500, seed=1`（排序索引），单位法向，`wP=max(raw_edge/max(raw_edge_valid),0)`，float32 存储契约；
  - `raw_target_field`：raw z-buffer 有效区不填洞，`X_t=Q[pid_t]`（`pid_space=original_cloud_index`），`w_t=max(raw_edge*conf_t,0)`；
  - `filled_target_field`（`tgt_conf_adap_v2` 语义）：最近邻填洞渲染→D1–D3→2500 采样，raster 点 `P`，`wP=max((raw_edge/max)*(conf_floor+(1-conf_floor)*conf),0)`，`conf_floor=0.5`，`pid_space=local_sample_index`，radius policy 显式记录。
  - `source_branch_views` 显式区分 proposal 与 proxy 字段：`source_proxy_contract='representation'`（历史：dense proxy 用 raw dense；pointcache proxy 用历史 `edge/max` dense）与 `'fixed_dense_raw'`（proxy 固定为 dense raw 场，用于分离采样与权重缩放）。
- 旋转先验 RNG 解耦：`structural_prior_proposal.py` 增加 `rng_mode`；正式矩阵用 `independent`，source normal 采样、target normal 采样、rotation 起点各用独立 `RandomState(0)` 流（旧 `legacy` 单流保留用于历史端点复现），四组合共享同一批旋转起点。`propose_structural_prior` 元数据记录 `rng_mode`、stream 名与 seed。
- 矩阵 runner：`run_structural_prior.py` 新增 `--source-rep/--target-rep/--source-proxy-contract/--rng-mode`，新路径版本 `structural_prior_v2_representation_split_20261219`；旧 `--input-mode fixed/d3cache` 保留真实旧行为（旧 builder / 读取冻结缓存），不混版本。每个输出 meta 记录环境指纹。

流程图：`idea-stage/figures/structure_rep_split_flow.png`；计划：`idea-stage/STRUCTURE_REPRESENTATION_SPLIT_PLAN_20261219.md`；代号映射：`idea-stage/IDEA_REPORT.md`。

## 质量门禁（正式矩阵前）

- 环境：正式运行 `conda return-freereg`：Python 3.8.5 / NumPy 1.23.1 / SciPy 1.9.1 / OpenCV 4.3.0；`OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1`；输出 meta 写入 `environment`。
- 既有单测：`test_structural_prior_correctness.py`、`test_global_proposal_correctness.py` 在 canonical env 均 `assertions_passed=true`（GT token 泄漏=[]）。
- 等价性 QA（`validate_representation_equiv.py`，named6；输出 `validate_representation_equivalence_v2.json`）：`passed=true`，0 error，failures=[]；`core_vs_direct_tf` 精确 0、`dense_raw_vs_legacy_fixed` 网格/提案点/目标点/objective 全部 max_abs=0；`point2500_filled_vs_legacy_frozen_cache` 的 exact_equality=false（因冻结缓存为其它依赖环境产物，新 core 在同环境重建后 source normals/weights 与目标 weights/normals 不同；按契约单列披露，不靠容差宣称等价）。
- 独立 RNG 测试：`rng_mode=independent` 下改变源点数时 64 个初始旋转完全一致；`legacy` 下不一致（符合预期）。
- 历史端点复现（canonical env，样例 pair）：旧 `--input-mode fixed --rng-mode legacy` 与 `structural_named6_v2` 候选 maxT=0.0；旧 `--input-mode d3cache --rng-mode legacy`（读冻结缓存）与 `structural_named6_v3_d3cache_smoke` 候选 maxT=0.0。
- named6 sanity：6 组合×6 对全部 0 error、13 槽/rank/5-4-4 配额/元数据契约通过。
- 分析器 `analyze_representation_matrix.py`：全局 schema/env/组合配置错误阻断正式表；逐对 contract/无效 T 保留 56 分母并标 invalid，不缩池；先无 GT 选择并保存 26 槽分数/选中索引/T，再逐对离线 GT 评测并隔离异常；oracle 仅统计有效候选并记录 `n_valid_candidates`；保存逐对 RRE/RTE/RMSE/RR/pose_valid/bad、per-scene 有效数、high27、计时分量。TF-Global V2 D5 top1 基线由冻结 `tf_candidates_ind56.json` 的 `best_T` 在同评测器重算。


## 正式结果（dev56，56 对固定分母，canonical `return-freereg` 环境）

产物：`output/freereg_swapview/representation_matrix_dev56_v1.json`（`evaluation_complete=True`, `n_eval_errors=0`, 全 56 对有效，全部组合 `n_pair_contract_failures=0`）；分析日志 `tmp/matrix_analyze.log`。所有 6 组合 `D4 13 + SP 13`（实际候选见下）经冻结 `rot_cluster10` 选 top1；TF-Global V2 基线为该冻结 D4 池的 `best_T`（D5 top1）在同评测器重算。所有结果为 dev56 探索性对比，无训练/无 GT 参与提案或选择。

| 组合 | RRE<5 | RRE<10 | RRE mean° | RRE med° | RR | bad | RTE mean m | RTE med m | 池 oracle mean min RRE° / n<5 / n<10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| TF-Global V2 D5 top1（基线） | 28/56 (.500) | 52/56 (.929) | 5.770 | 5.435 | .3214 | 46 | .2157 | .1756 | N/A（单位姿） |
| `dense_grid+raw` | 36/56 (.643) | 54/56 (.964) | 4.944 | 4.430 | .3571 | 46 | .2246 | .1854 | 3.329 / 47 / 55 |
| `dense_grid+filled` | 38/56 (.679) | 55/56 (.982) | 4.804 | 4.192 | .2143 | 49 | .2205 | .1770 | 3.014 / 52 / 55 |
| `point2500+raw` | **39/56 (.696)** | 54/56 (.964) | 7.655 | 4.187 | **.3750** | **45** | .2360 | .1788 | 3.192 / 49 / 55 |
| `point2500+filled` | 37/56 (.661) | 52/56 (.929) | 6.202 | 4.474 | .1964 | 49 | .2494 | .2039 | **2.870 / 52 / 55** |
| `point2500+raw|fixed_dense_raw_proxy` | 39/56 (.696) | 54/56 (.964) | 7.636 | 4.122 | .3571 | 45 | .2538 | .1836 | 3.161 / 49 / 55 |
| `point2500+filled|fixed_dense_raw_proxy` | 37/56 (.661) | 52/56 (.929) | 6.196 | 4.479 | .1786 | 50 | .2593 | .2063 | 2.874 / 52 / 55 |

`RR`/`bad`/`RTE` 为按 AGENTS 次要披露指标；`bad` 为 RRE≥5° 或 RTE≥0.1m 或 invalid；`RRE mean/median` 与 RTE 为 scene-macro（各 scene 先均值/中位数再跨 scene 等权）；RRE<5/<10 率为每 scene 先算再宏平均。`dense_grid+filled` 有 1 对（`pair_f0eee278d9028e0b827d6513`）实际结构候选 12 槽（refined=4, init_proxy=4, init_corr=4；规范位姿精确去重后合法 underfill），该对 pool 共 25 个有效候选；`summary.n_pool_underfills=1`、`n_candidates_min=12`，其余组合 13/13 槽、26 候选；oracle 该对 `n_valid_candidates=25`，已在 `meta.validation` 记录，不静默缩池/不伪造 26。

### 配对变化（dev56 探索性，固定 56 分母；未做显著性宣称）

- 相对 TF-Global V2 D5 top1：`dense_grid+raw` RRE<5 W13/L5，RRE<10 W3/L1，RR W7/L5；`dense_grid+filled` W13/L4、W3/L1、RR W4/L10；`point2500+raw` W14/L3、W3/L1、RR W7/L4；`point2500+filled` W14/L5、W3/L3、RR W4/L11。
- 目标 representation（其余相同）：dense raw→filled：RRE<5 W5/L3、RRE<10 W1/L0，但 RR W5/L13、bad 46→49，RTE mean .2246→.2205；point raw→filled：RRE<5 W6/L5、RRE<10 W0/L2，RR W2/L11、bad 45→49，RTE .2360→.2494。
- 源 representation（其余相同）：dense→pointcache（raw target）：RRE<5 W5/L2、RRE<10 W1/L1、RR W5/L4，bad 46→45；但 RRE mean 4.944→7.655（尾部离群，如 heads scene 7.70→29.24°）、median 4.430→4.187。filled target 下 dense→pointcache：RRE<5 W6/L5、RRE<10 W0/L2、RR W2/L11。源采样 2500 不是单调“更好/更坏”，会改变尾部与候选簇。
- 固定 proxy 控制（验证“采样 vs proxy 权重缩放”）：`point2500+raw|fixed_dense_raw_proxy` vs `point2500+raw`：RRE<5 与 RRE<10 逐对完全一致（W0/L0/ties56），RR W1/L2；`point2500+filled|fixed_dense_raw_proxy` vs `point2500+filled`：RRE<5/<10 W0/L0/ties56，RR W0/L1。即固定源 proxy 权重约定的影响很小，主差异来自 proposal 的源/目标 representation 采样/几何/坐标/权重，而非单侧 proxy 缩放。
- 固定 high27（冻结 `rre_cluster_selection_ind56_v2` 的 plus_f1 高 RRE 子集，仅解释性）：TF baseline mean7.789/<5 3/<10 23；dense+raw6.122/11/26；dense+filled5.854/12/26；point+raw12.308/13/25；point+filled8.401/14/24；controls 与对应主组合几乎一致。

### 历史端点复现/差异披露

- legacy `--input-mode fixed --rng-mode legacy` 在 canonical env 对 pair0 与 `structural_named6_v2` 候选 maxT=0.0；legacy `--input-mode d3cache --rng-mode legacy`（读冻结缓存）与 `structural_named6_v3_d3cache_smoke` 候选 maxT=0.0。
- 新 `dense_grid+raw` 使用 `rng_mode=independent`（三独立流）因此与历史 legacy-RNG v2 有轻微差异（历史 dev56：RRE<5 35/56, <10 54/56, mean4.953, median4.373, RR .339, bad48；新：36/54, 4.944, 4.430, .357, 46）；不是同一 RNG 路径，不能声称逐对等同。
- `point2500+filled` 是 canonical core 在同环境重建的 representation；QA 显示它与跨环境冻结缓存（旧 `tgt_conf_adap_v2`）逐字段不等（source weights/normals、target weights/normals；`exact_equality=False` 单列），因此与历史 `structural_ind56_v3_d3cache`（frozen-cache + legacy RNG：RRE<5 36, RRE<10 50, mean10.19, RR .321, bad48）也不是同一产物。历史 v3 的尾部退化是 frozen-cache 输入适配的结果；本矩阵对 canonical 重建的 filled target 给出独立结果：RRE coverage 好但 RR/bad 明显变差。

### 计时（仅归档分量，不是端到端 FPS）

canonical 并发 6 个 runner、每 runner `jobs=8`、其余租户 CPU 负载下：`sec_mean` dense/point raw 164–165 s/pair、filled 124–128 s/pair；`sec_prep_mean` 4.3–5.2 s；`sec_prior_mean` 119–161 s；旋转共识选择 mean 约 4–12×10⁻⁵ s。计时包含数据加载/表示构建/提案，不含 DA3、下游精位姿与离线 GT 评测；jobs 并发与系统负载使绝对耗时不可直接与旧归档秒数或端到端 FPS 比较。

## 结论（限制在 dev56 探索）

1. 已实现统一 D1–D3 core + 四类显式 representation；`source_proxy_contract` 历史行为与 `fixed_dense_raw` 控制均可运行；旧端点可重放。
2. 在当前 canonical 重建 + independent RNG 下，所有 SP 组合相对 TF-Global V2 D5 top1 均提高 RRE<5 覆盖（28→36–39/56），RTE 与 RRE tail 的变化因 representation 而异。`dense_grid+raw` 保持较好综合平衡（RRE<5 36, <10 54, mean4.94, RR .357）；`point2500+raw` 取得最高 RRE<5 39、最高 RR .375、最低 bad45，但 RRE mean 尾部变差（7.655）。
3. 目标 `filled_target_field` 在 canonical core 下提高候选池 oracle 覆盖（n<5：dense 47→52，point 49→52；point+filled oracle min mean 2.87 最好），但会显著压低旋转共识选中结果的 RR（dense .357→.214，point .375→.196）并增加 bad；守恒的是 RRE median/部分 RRE 计数，不是平移/配准成功。与旋转-only 选择器不读平移、候选平移随目标 representation 分布变化一致，需后续精位姿/选择器处理，不能用本结果宣称 filled 场整体更优。
4. 固定 proxy 控制显示源 proxy 缩放不是主因；源/目标采样、填洞/坐标/权重 representation 本身才是主因。下一阶段若要采用新 representation，应作为独立冻结版本并做独立确认/dev 以外验证；不在 dev56 上调 σ/配额/阈值，不重启未验证全量评测。



## 全量 7Scenes/ScanNet 复核结果（2026-12-20，见 FULL_REP_COMPARE_RESULTS_20261220.md）

- 全量 7Scenes(2629)/ScanNet(551) 三组合（dense_grid+raw、dense_grid+filled、point2500+raw）完成，`evaluation_complete=True`, 0 eval error, 0 contract failure, baseline compare passed（2629/2629、551/551）。候选 underfill 合法记录（7S 13/33/20 对，SN 5/5/1 对，实际最小 10/11/12 槽）。
- 7S：TF V2 RRE<5/10 .4935/.8619, mean/med8.279/5.388, RR.3286, bad2112, RTE.240；三组合 RRE<5 .5830–.6060、RRE<10 .8928–.9039、median4.543–4.585 改善，但 RRE mean10.201–11.128、RR.2667–.2849、bad2162–2184、RTE.271–.284 变差。
- ScanNet：TF V2 RRE<5/10 .7843/.9527, mean/med4.959/3.051, RR.6191, bad319, RTE.168；三组合 RRE<5 .8009–.8049 略升，但 RRE<10 .9407–.9504、mean6.806–8.469、median仅filled3.016略好、RR.424–.447、bad365–374、RTE.239–.259 全面退化。
- 结论：dev56 的 `dense_grid+filled` 优势/局部 RRE 结果在全量不复现/不泛化；三组合全量均不能替换 TF-Global V2。完整表/结论见 `FULL_REP_COMPARE_RESULTS_20261220.md`。
