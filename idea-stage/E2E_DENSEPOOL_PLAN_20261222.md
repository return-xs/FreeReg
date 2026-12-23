# 端到端统一位姿架构计划：E2E-DensePool-Mdual（2026-12-22，design review 后修订版）

## 0. 研究动机与纠正
用户明确否定上一版 `freereg_densepool` 的流程：它把架构写成 **Phase-1 GT-free selection（读取冻结 candidate/evidence 缓存）→ Phase-2 GT-only evaluation**，并非像 TF-Global v2 那样从输入一对数据直接端到端输出一个位姿。用户要求：
> "我们的架构必须端到端输出一个位姿，不允许像你这样还做了个什么 Phase-1 GT-free、Phase-2 GT-only。要像 TF-Global v2 那样的，最终是输出一个位姿，然后直接拿这个位姿去评测。"

因此本实验把同一跨数据集数学架构实现为真正的端到端推理流程：输入一个 pair 的源/目标数据，在同一个推理函数内生成候选、计算连续证据、用冻结 `M_dual` 选出一个位姿并写盘；GT evaluator 是架构外部的独立评测器，只在推理结束后读取**位姿文件**和 GT，不参与选择。研究目标不变：同一套 training-free 规则在三固定 manifest（7Scenes test 2629 / ScanNet test 551 / RGBDScenesV2 test 231）上同时 RR > FreeReg DA3 且 RRE/RTE/bad/valid 不劣于冻结 default；无训练/无阈值分类/无数据集特异权重或分支/推理无 GT/默认配置不改。

设计评审：Codex gpt-6-astra(max) session `01a29cb8-8c5b-7823-b630-aaf0973e1f75` **ACCEPT WITH FIXES**；本版已修 MAJOR-1..7 与全部 MINOR，见下文标注。

## 1. 端到端架构定义：E2E-DensePool-Mdual

### 1.1 输入 contract 与三数据集解析（MAJOR-1 修订）
推理只接受 inference manifest 的白名单字段（不能用统一六字段等长校验，实际字段数不同）：

| dataset | inference row 字段 | 数量 | K | 深度/缓存 base |
|---|---|---:|---|---|
| 7scenes | `pair_id, scene, image_file, cloud_file, target_cloud` | 5 | 固定 `K7=[[585,0,320],[0,585,240],[0,0,1]]` | `output/freereg_coarsepose/7scenes` |
| scannet | 上述 5 项 + `intrinsics` 路径 | 6 | `np.loadtxt(intrinsics).reshape(3,3)` | `output/freereg_coarsepose/scannet_2d3d` |
| rgbdv2 | 上述 6 项 + `source_rgb` | 7 | `np.loadtxt(intrinsics).reshape(3,3)` | `output/freereg_coarsepose/rgbdv2` |

- 统一适配器 `parse_manifest_row(dataset,row)` 解析出 `(pair_id,scene,Ds_path,Q_path,K,H,W,src_cache,tgt_cache,base)`；不再调用 `swapview_common.paths()`（其非 7scenes 分支会误把 RGBD-v2 指到 ScanNet），也不调用旧 runner 的 `main()`/`load_manifest()`（其读完整 GT manifest）。未知 dataset 直接报错。
- 输入数据：源 DA3 深度 `Ds`（`base/da3/<image>.npy`，float32）、目标点云 `Q`（`row['target_cloud']`，float64）、K；`H,W = Ds.shape` 必须与 K 对应的渲染尺寸一致。固定米制、统一 camera/image 坐标。
- 冻结预处理：仅为 D1-D3 特征缓存（同 TF-Global v2 口径）：`base/structural_cache/src/<image>.npz` 与 `base/structural_cache/tgt_conf_adap_v2/<cloud>.npz`；**不读取**旧 proposal JSON、evidence JSON、selection/eval JSON（等价性审计脚本是唯一例外，且属于测试工具，不进入推理）。
- 允许的 cache loader/builder 按分支显式固定（MAJOR-2）：anchor 用原始 npz dtype（float32）读入；D4 转 float64；D5/rot/nn 用既有 `make_d5_objectives`/`load_rotation_normals`/`load_nn_sample`（传明确 `base`）；SP/fixed-field 用 `build_representation_inputs(Ds,Q,K,H,W, ...)` 动态构建。不得用动态 filled builder 替换历史 `tgt_conf_adap_v2` 缓存，反之亦然；负权重/截零差异按历史分支契约保留。记录 `numpy/scipy/python` 版本、代码文件 SHA256（新脚本与依赖模块）、manifest/evidence 之外的输入/缓存指纹与运行元数据到输出 meta，用于复现与续跑隔离。

### 1.2 单 pair 推理流程（全部在 worker 内，无 GT）
**步骤 A：生成四路候选（不使用旧 proposal 缓存）**
1. **anchor**：
   - 从 `src` 与 `tgt_conf_adap_v2` npz 读 `P,NP,wP`，**保持缓存原始 float32 dtype**；
   - 调用 `solve_continuous(P,NP,wP,Q,NQ,wQ, seeds=(0,1), stage2_top=4)`；
   - 取返回的 top1 `best_T`（第三个返回值不使用）作为 anchor；anchor 是 index 0。不得为省一次求解而用 D4 top1 代替。
2. **D4**：
   - 用同一批缓存数组显式 `.astype(float64)`，按历史权重原样（不截零）调用
     `solve_continuous(..., seeds=(0,1), stage2_top=4, n_cand_top=20)`；
   - 返回第三项是 `[(score,T), ...]` 排名列表（当前参数通常 13 个），保持原 rank 顺序取全部 `T` 作为 `d4` 流；不追加/不使用 refined 结果。
3. **sp_raw**：
   - 调用 `build_representation_inputs(Ds,Q,K,H,W, source_rep='dense_source_grid', target_rep='raw_target_field', source_proxy_contract='representation')` 构建 `FixedSourceViewObjective` 与 data；
   - 调用 `propose_structural_prior(obj_raw,data_raw, record_trajectory=False, rotation_opt=True, translation_prior='corr', rng_mode='independent')`；
   - 只取返回 `result['candidates']` 原列表（rank 顺序，不追加 `refined_candidates`、不重新排序）作为 `sp_raw` 流。
4. **sp_filled**：同上，使用 `target_rep='filled_target_field'` 构建目标表示，输出 `sp_filled` 流。
5. **不生成 `sp_point`**；四路流都必须存在且非空（anchor 必须 1 个；d4/sp_raw/sp_filled 生成结果为空/异常→该 pair 失败，不能静默变成另一套架构）。

**步骤 B：候选池校验与 numeric dedup**
- 按固定顺序拼接：`anchor → d4 → sp_raw → sp_filled`；
- 每个候选必须 valid SE(3)（4×4 finite、最后一行 [0,0,0,1]、R^T R≈I、det≈1），否则该 pair 失败；
- `candidate_id = f"{pair_id}|{source}|r{rank}"`，保留每个流原始 rank；
- numeric dedup：顺序扫描，若与已保留任一 T 满足 `np.allclose(T, T_kept, rtol=0.0, atol=1e-9)` 则丢弃（首次出现保留）；重复位姿不报错；
- 得到保留顺序列表 `Ts_unique` 与 specs；anchor 必须是 index 0；所有允许来源都在 `ALLOWED_SOURCES`；空池/越界失败。历史候选数只作观察记录（7S 35–40 / SN 37–40 / RGBD 37–39），**不是固定常数或 pair 拒绝条件**。

**步骤 C：7 个连续证据通道（同一 worker，仅对 Ts_unique）**
1. **D5**：
   - 用 `ContinuousObjective` 从指定缓存构建两个目标：search `(n_eval=350, w_exp=1.0, w_floor=0.3)`，selection `(n_eval=400, w_exp=2.0, w_floor=0.0)`；内部 `RandomState(2)` 采样是冻结契约；
   - 以 `candidate_rotvec_translation(Ts_unique)` 编码，分别 `score_batch(..., sg=0.15, st=0.40)`；
   - `d5 = s_sel + 0.05*s_search`。不得直接拿 proposal score 当作此证据。
2. **raw/fill fixed-field 分量**：
   - 复用步骤 A 的 `obj_raw`（`dense_source_grid × raw_target_field`）与 `obj_fill`（`dense_source_grid × filled_target_field`），调用 `score_components(Ts_unique)`；
   - 取 `normal_dot` 与 `edge_cd` 两个分量；保持 raw 的原始 `Q[pid]` 坐标与 filled 的填充栅格采样坐标契约；各自使用自己的 support/normalization 合同，不互换。
3. **rot**：
   - 从 `src`/`tgt_conf_adap_v2` 缓存用 `load_rotation_normals(dataset,row,base=base)`：法向单位化、权重按**有符号和**归一化、同一个 `RandomState(0)` 顺序抽 300 源/300 目标索引；
   - `rotation_evidence_scores` 使用 `κ=(5,10,25,50)`，返回多尺度平均核分数。
4. **nn**：
   - `load_nn_sample(dataset,row,base=base)`：seed 0 抽取 400 源/400 目标点与法向，源权重按有符号和归一化；
   - 在**目标 400 点样本** `sample['Qt']` 上建 KDTree；对每个 T 变换源点/法向查目标最近邻，分数为 `sum(ws * abs(dot))`（无目标权重乘积/距离权重）。
5. 所有通道必须是长度 `len(Ts_unique)` 的 finite float64 向量；缺失/非有限/长度错位→pair 失败。

**步骤 D：M_dual 选择并输出原始位姿**
- 对每个通道在 `Ts_unique` 内独立做 population zscore：
  `mu=mean(v)`，`sd=std(v, ddof=0)`；`sd <= 1e-12` 时整通道输出 0，否则 `(v-mu)/sd`；
- 固定 7 通道公式与顺序：
  `S = 3*z(d5) + 4*z(raw.normal_dot) + 4*z(fill.normal_dot) + 2*z(raw.edge_cd) + 2*z(fill.edge_cd) + 2*z(rot) + 1*z(nn)`；
- `argmax(S)` 取第一个最大（无近似并列容差，anchor-first tie）；不投票/不设阈值/不在选择后精修；
- 输出 `T_out = Ts_unique[k]` 的原始矩阵（`T_i2c` image→cloud），附 `selected_candidate_id/source/rank/score`；这是架构输出唯一用于评测的位姿。
- 说明：上游候选生成本身含 DE/ICP/pattern refinement；“无精修”仅指 **M_dual 选中后不再精修**，不宣称整体流程无精修。

### 1.3 位姿输出文件与失败/续跑契约（MAJOR-4 修订）
- 每 pair 由 worker 返回一条结果，原子写入 `output/freereg_densepool_e2e/pair_results/{ds}/{pair_id}.json`：
  - 成功：`status="ok"`, `T` 4×4 list, `selected_candidate_id/source/rank/score`, `pool_size_raw/pool_size_unique`, `timing_s`, `fingerprint`；
  - 失败：`status="error"`, `T=null`, `error_stage`（input/load/anchor/d4/sp_raw/sp_filled/dedup/channels/select/output）, `error`（截断 traceback）, `pair_id`；不得填 identity 或偷偷回退 anchor；
  - 结果记录包含运行指纹（dataset、manifest SHA、code SHA、config、cache/input fingerprint、dependency versions）。
- 主进程合并文件：必须扫描并校验所有 pair 文件；缺失/重复/额外/损坏/指纹不符记录分别明确报错；正式文件 `{7s,sn,rgbdv2}_poses.json` 含：
  `meta={dataset, n_manifest, n_processed, n_success, n_errors, n_missing, complete, subset, runs_fingerprint, wall_s, env}`，
  `rows=[{pair_id,scene,status,T,selected_...,error_stage?,error?}]`（行数等于 manifest 全部 pair 数，失败行保留 id 与 null T）。
- `complete=True` 仅当：`rows` 的 pair_id 集合/顺序与 manifest 完全一致、`n_processed==n_manifest`、`n_success==n_manifest`、`n_errors==0`、`n_missing==0`、`subset=False`、所有 T 有效。`--limit`/smoke 结果只能写独立 `smoke/` 输出，不会用于正式 gate。
- 续跑：默认按 pair 结果文件逐个复用**指纹完全一致且 status 校验通过**的记录；损坏/旧版本/旧输入指纹文件拒绝复用（或 fail，不混入）；`--force` 才重算。worker 异常返回 error 记录；进程池异常导致缺失 pair 在合并时记 missing 并 fail。正式 gate 只在 `complete=True` 时评估；未完成文件只允许带 `complete=false` 诊断输出，不能通过 gate。

## 2. 独立评测器与 strict gate（MAJOR-5 修订）
`eval_e2e.py` 是架构外部独立评测器，不重新计算候选/通道/选择，也不重放旧 densepool selection：
1. 只读取正式 `{ds}_poses.json` 和 GT manifest；验证 `complete=True`、ID/顺序/数量匹配、所有 T 有效；
2. 每 pair `T_gt_c2i = inv(source_pose) @ target_pose`，调用统一 `eval_ours_pair(T_i2c,T_gt,target_cloud)`：
   - 内部 `T_est=inv(T_i2c)`；目标点云 RMSE<0.1m→RR=1；RRE/RTE 公式；bad_pose（RRE≥5° 或 RTE≥0.1m 或 invalid）；pose-only IR/FMR=N/A；固定 manifest 分母；无效位姿 RR=0/bad=true/valid=false/RRE=RTE=null；
3. 聚合：scene 内 mean/median（RRE/RTE 只在 pose-valid），跨 scene 等权宏平均；bad_total 求和；保存 per-pair/per-scene；从 per-pair 重建 summary 并校验恒等；
4. 冻结对照绑定：
   - default 定义：7S/SN `current_bank14::M_raw5`，RGBD R0 default；读取冻结 default 的逐 pair T（7S/SN/RGBD 既有冻结 default selection 文件，校验 manifest/pair/身份/文件 SHA），用同一 evaluator 重算 default summary，必须与冻结 reference max diff ≤1e-6；default 逐 pair 指标用于 paired；
   - DA3 参考：7S `RR=0.5165937284327083`、SN `0.6217875911477679`、RGBD 两层级变体 `l246=0.6261609993765522`、`l046=0.6330456201928211`；校验 reference 文件 pinned SHA/schema/完整分母；
5. paired 公式校验：`ΔRR_macro = (1/S) Σ_s (repairs_s - regressions_s) / N_s`，与 summary 差 ≤1e-9；
6. strict gate 合取：
   - RR > DA3（RGBD 同时 > l246 与 l046）；
   - RRE mean/median、RTE mean/median、bad_pose rate/total 不增（浮点非劣容差 `1e-12`），valid 不减；
   - 必需指标全定义、无零有效姿态 scene、default reproduction ≤1e-6、complete=True；
   - 输出 `output/freereg_densepool_e2e/{7s,sn,rgbdv2}_eval.json` 与 `cross_dataset_summary.json`；汇总器从 per-pair 重建各 summary、从内嵌参考文件重建 checks，拒绝被篡改/不完整 eval。
- 阈值边界说明：选择规则无阈值分类；valid SE(3)/finite/长度/完整性与去重 atol、zscore eps、收敛参数属于数值/有效性检查，不是样本阈值；评测中的 RR/RRE/RTE 阈值只用于指标计算与 nonworse gate。

## 3. 等价性验收（MAJOR-6 修订）
- 预先固定 smoke pairs（各数据集 inference manifest 前 2 个 pair_id）：
  - 7scenes: `pair_00173341d8e99c58917f79f7`, `pair_001a2da673f0c26e01123091`；
  - scannet: `pair_00362836d9eaff74b4c4b4f9`, `pair_00abe111544e7f123c8f59e2`；
  - rgbdv2: `pair_00bfc305c037c8a7b9df1f7c`, `pair_01782277873f8e8ad650fd58`。
- 独立审计脚本 `audit_equivalence.py`（仅测试/审计工具，不进入推理）比较新端到端 worker 输出四路候选 T/rank、dedup 映射、7 通道、池内 zscore/M_dual 分数、选中 candidate_id 和原始 T 与旧 densepool 冻结 evidence/proposal 的同源字段（旧 artifacts 仅此脚本读取）；不一致必须先排查原因并报告，不能静默回退旧 evidence。
- 全量完成后比较新位姿文件与旧 densepool 选中 T：报告 changed_pairs/数量、原因分类；如一致记录一致，如不同报告差异，不修改数学规则去迎合旧结果。

## 4. 资源、成本与运行计划（MAJOR-7 修订）
- 历史四路候选生成单 pair 平均 CPU 秒（仅参考、未含 7 通道/调度）：
  - 7S ~123.9 s/pair（含 anchor+D4+SP_raw+SP_filled）；48 worker 理想外推约 **113 min**；
  - SN ~158.5 s/pair；48 worker 理想外推约 **30 min**（考虑负载可能偏乐观）；
  - RGBD-v2 ~103.1 s/pair；48 worker 理想外推约 **8 min**。
- 加 7 通道、动态 representation 构建、任务调度与内存开销，实际更慢；串行等效吞吐估计约 0.006–0.010 pair/s，**没有证据表明当前达到高 FPS**；本次如实报告单 worker 延迟、并行吞吐、分阶段耗时与首次预处理成本，不夸大 FPS。
- 64 CPU 核、约 125 GiB 内存环境；启动前限制 `OMP_NUM_THREADS=1/OPENBLAS_NUM_THREADS=1/MKL_NUM_THREADS=1`；先 smoke 测峰值 RSS/吞吐，再决定 jobs（计划 jobs=48，内存不足则降 jobs，不能 OOM）。无 GPU 训练/推理；若使用 GPU 先 `nvidia-smi`。
- runner 支持 `--limit`（独立 smoke dir）、逐 pair 结果文件断点续跑、完成/错误计数；全量按 dataset 分开跑，每 dataset 可 resumable。

## 5. 执行与检查清单
1. 实现 `experiments/freereg_densepool_e2e/`（复制 `pipeline/`）：`e2e_common.py`（schema/K/cache/fingerprint/确定性规则/推理核心）、`run_pose_e2e.py`（worker/原子落盘/合并/续跑/位姿输出）、`eval_e2e.py`（独立评测）、`audit_equivalence.py`（smoke/全量旧对照审计）、`test_e2e_units.py`、`README.md`。
2. 设计评审 fixed → 代码评审（包含研究动机/代码/测试）→ 修复 → 单测 → smoke（固定 6 pairs，独立目录）→ 等价性审计 → 全量三数据集（7S/SN/RGBD）→ 评估/汇总 → 结果文档与树/IDEA/总档案更新。
3. 所有产物在 `output/freereg_densepool_e2e/`；默认 `config/d1d_default.yaml` 不改；不训练；无阈值分类/删样本；三数据集同一规则（仅路径/K/schema 适配）；探索性非盲确认披露保留。

## 6. 代号映射
| 代号 | 定义 |
|---|---|
| E2E_Pose | 端到端推理函数对单 pair 输出的唯一 `T_i2c`（anchor/D4/SP_raw/SP_filled 池经 7 通道 M_dual 选出） |
| E2E_anchor | float32 原始缓存 + `solve_continuous(seeds=(0,1),stage2_top=4)` top1 |
| E2E_D4 | float64 缓存 + `solve_continuous(seeds=(0,1),stage2_top=4,n_cand_top=20)` 排名 candidates |
| E2E_SP_raw / E2E_SP_filled | `propose_structural_prior` 在 dense_source_grid × raw/filled_target_field 的 candidates（仅原 rank，不加 refined_candidates） |
| E2E_Mdual | 3z(D5)+4z(raw.normal_dot)+4z(fill.normal_dot)+2z(raw.edge_cd)+2z(fill.edge_cd)+2z(rot)+1z(nn)，池内 population zscore ddof=0/eps1e-12，argmax first |

## 7. 流程图
`idea-stage/figures/densepool_e2e_flow.png`（脚本 `draw_densepool_e2e_flow.py`）已按评审修订：架构框内完整串行输入→候选生成→池校验/dedup→7 通道→M_dual→单一位姿输出；GT 评测器在架构外侧，只从位姿文件连入；无 Phase-1/Phase-2。

## 8. 统一环境修订（2026-12-22 用户决定）
用户确认：**统一只用 `return-freereg`**（Python 3.8.5 / NumPy 1.23.1 / SciPy 1.9.1），不采用 base Python 3.13 的分支环境。因此：
- 历史 `TF_GLOBAL_CONF_ADAP_V2.json` 的 7S/SN anchor（base 3.13 归档）不能作为本架构产物；所有 anchor/D4/SP/证据都由 `return-freereg` 单环境在推理 worker 内 fresh 计算；
- 历史 densepool 通过表仅作历史归档选择结果，不是本单环境端到端架构结果；必须按本计划重新全量输出 pose 并独立评测；
- 当前架构流程文档已按要求同步到 `/home/data/return/paper_exam/tmp_2.md`。
