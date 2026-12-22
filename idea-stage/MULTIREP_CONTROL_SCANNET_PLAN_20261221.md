# StructBank-MEV-MR 后续：权重×2 归因对照 + ScanNet full 551 评测（2026-12-21）

## 1. 研究动机（必须先回答）
上一轮 7S full 2629 新架构 `StructBank-MEV-MR = pool_unique × M_dual` 已达到用户硬目标：RR `0.542424 > FreeReg DA3 .516594`、RRE mean `6.2988 ≤ default 6.3995`、RTE mean `.16926 ≤ .19097`，且 median/bad/valid 不劣于默认。但用户要求：
1. 补 `M_raw5_geomx2` 对照，区分“filled 目标场提供额外互补几何证据”与“只是把 FixedSourceView 几何证据权重×2”两个机制；
2. **也要评测 ScanNet**（full 551，统一 AGENTS v2 固定 manifest/分母），报告新架构及各预注册公式相对当前 D1-D default / FreeReg DA3 / FreeReg raw 的结果与完整性。
仍不训练、无 GT 进选择、无硬阈值分类、不改默认配置（候选配置 `config/d1d_multirep_v1.yaml` 保持 default:false）、不删样本/不调数据集特异参数。

## 2. 代号/公式（冻结）
| 代号 | 定义 | 目的 |
|---|---|---|
| `M_raw5` | `3zD5 + 4z_raw.nd + 2z_raw.edge + 2z_rot + 1z_nn` | 默认五通道对照（raw 目标场） |
| `M_fill5` | `3zD5 + 4z_fill.nd + 2z_fill.edge + 2z_rot + 1z_nn` | 仅 filled 目标场对照 |
| `M_dual_avg` | `0.5*M_raw5 + 0.5*M_fill5`（同子集先各自 zscore，再等权平均，不再标准化） | 等总权重跨表示主对照（geom 总权重 6） |
| `M_dual` | `3zD5 + 4z_raw.nd + 4z_fill.nd + 2z_raw.edge + 2z_fill.edge + 2z_rot + 1z_nn` | 上一轮达标架构（geom 总权重 12，raw/fill 各半） |
| **`M_raw5_geomx2`（新增）** | `3zD5 + 8z_raw.nd + 4z_raw.edge + 2z_rot + 1z_nn` | **关键归因对照：geom 总权重同为 12 但只来自 raw；与 M_dual 比较可隔离 filled 目标场在相同几何权重下的增量** |
| `M_raw_nd` / `M_fill_nd` | 对应单 normal_dot 通道（population zscore） | 单通道诊断 |
所有 zscore 在候选集合内 population ddof=0（std≤1e-12→0）；所有公式预注册、全部报告；`M_raw5_geomx2` 系数是直接由 M_raw5 几何项 ×2（与 M_dual 的 raw+fill 几何总权重相同），不是拟合权重。argmax 输出原候选 T，无精修/阈值/GT。

## 3. 实验设置与数据契约
### A. 7S 归因对照（full 2629）
- 复用上一轮已保存的 **Phase-1 GT-free 证据** `output/freereg_d1d/multirep_evidence_7s.json`（通道/候选/去重/三集合索引；由已审计代码产生，无 GT/metrics 读取）。新脚本增加 `--reuse-evidence` 模式：仅从已保存的 GT-free 通道数组按冻结集合重新计算全部公式选择并保存到新的 evidence 文件；**在所有选择写出后**才加载离线 GT metrics cache（不重新跑评分、不读取 GT 进入选择）。若代码 reviewer 认为需要完全重跑，则可改用普通 full 模式（成本已知约 956s/24 workers）。
- ScanNet 归档参考（仅离线对照，不进入选择；以归档 JSON 全精度断言，代码写入 `meta.references` 的 source/branch/hash，不靠文中舍入数）：
- D1-D default（`full_eval_d1d_scannet.json` `summary.new_bank_multiev`）：RR `.7079392679285567`、RRE mean/median `4.678129520904376 / 2.579162643638313`、RTE mean/median `.14223293024517927 / .10472240054553235`、bad_rate `.4471695643479212` / total `253`、valid `551`。
- FreeReg DA3（compare `summary.da3_prune`）：RR `.6217875911477679`、RRE `4.854876350097952 / 3.4708364740518967`、RTE `.18150064213509645 / .13337746698760727`、bad `.5724425189255399 / 330`。
- FreeReg raw（`full_eval_d1d_scannet.json` `summary.freereg_raw_reference`；compare `summary.raw`）：RR `.5246400472667363`、RRE `6.5936894757483575 / 4.378403115958364`、RTE `.23731758956719712 / .17250468148291337`、bad `.6389853632941883 / 357`。
7S 归档参考不变：default RR `.4641916415121596`、RRE mean/median `6.399527139830122 / 4.486135669613754`、RTE `.19096631022938285 / .15522161549337232`、bad `.7300973237067412 / 1832`；DA3 RR `.5165937284327083`、RRE `7.643392521887294 / 5.284637807779201`、RTE `.21664325212235583 / .16297247417952596`、bad `.7138756109387739 / 1729`；raw RR `.3978447007285696`。
### B. ScanNet full 551（新）
- 主报告对象预注册为 `pool_unique × M_dual`；**全部 7 公式×3 集合与 3 参考（default/DA3/raw）的完整差值都必须报告**，不得只报最好组合。ScanNet 的 `RR>DA3、误差≤default` 仅为预先固定的辅助比较条件，不是用户评测请求的成功门槛，也不能据此把 ScanNet 评测判成失败；超过 DA3 不等于优于 default。保留披露：`M_dual` 原为次要变体、经 7S 结果选定；本轮冻结不消除此前多重比较。
- 固定 manifest `output/freereg_coarsepose/manifests/scannet_test_matchable_overlap50.json`（551 unique pairs）；full eval `output/freereg_swapview/full_eval_d1d_scannet.json`；compare `output/freereg_coarsepose/scannet_2d3d/compare_scannet_test_overlap50_agreement_v2_conf_adap_v2.json`。
- 冻结提案：anchor `output/freereg_coarsepose/scannet_2d3d/TF_GLOBAL_CONF_ADAP_V2.json` records；D4 `output/freereg_swapview/tf_candidates_scannet551.json` rows；SP raw/filled/point `output/freereg_swapview/structural_full_scannet551_rep_{dense_grid_raw,dense_grid_filled,point2500_raw}.json` rows。候选数量按各自冻结文件（D4=13；sp_raw=12–13；sp_filled=11–13；sp_point=12–13），`pool_unique` 按原顺序数值去重（rtol=0 atol=1e-9 首次保留）；`bank_b14_rr4` 固定 anchor+13 槽四流交错。输入 caches 存在性已核验（structural_cache/src、tgt_conf_adap_v2、da3、target_cloud、intrinsics 全部存在）。
- 源/目标证据通道完全同 7S 代码与常数；`build_representation_inputs(dense_source_grid, {raw,filled}_target_field)`、D5、D1-A rot、nn；ScanNet K 从预生成推理 manifest 的 `intrinsics` 路径读取并校验 3×3 有限、正焦距（推理可见，无 GT），不沿用 7S K；sanitized worker 字段为 `image_file, cloud_file, target_cloud, intrinsics, scene`；提案传入选择器前只保留身份与 `T`（剥离 RR/RRE/时间等归档字段）；`scene` 仅作身份/统计，不控制参数；GT 不在 Phase1/scoring 选择；缺失/重复/join 不一致中止正式报告，不跳过 pair，合法 underfill/无效位姿按既定规则记录。
- GT 隔离强化：Phase1 与 7S reuse 只读取预先生成的白名单推理 manifest `output/freereg_d1d/inference_manifest_{7s,scannet}.json`（由 `build_inference_manifests.py` 离线生成；仅 `pair_id, scene, image_file, cloud_file, target_cloud, intrinsics`，绝不含 GT pose/depth 字段）；完整 GT manifest 只在 Phase2 读取并校验白名单的 `source_manifest_sha256` 与 pair/scene 集合。proposal 加载拒绝重复 `pair_id`；metrics 缓存 schema 允许协议规定的无效位姿记录 `RR=0, RRE=null, RTE=null`，允许不同候选共享相同 `pose_hash`（身份由 `pair_id|stream|rank` 唯一），继续拒绝截断/NaN/部分 null/重复候选身份。
- reuse 输出默认写入 `multirep_evidence_7s_control.json` / `multirep_diagnosis_summary_7s_control.json`；写盘前拒绝输出路径与 `--reuse-evidence` 输入同文件（也拒绝 evidence/summary 同路径）；reuse 前强制旧 6 公式×3 集合及身份字段完整存在并逐项断言不变；每 pair refresh 计时移入循环，总 wall 另记。`references` 含 default/DA3/raw 有效位姿数量，各组合输出相对三参考的完整指标差值、四格配对输出 RR/RRE/RTE/bad/valid 差值。
- 位姿约定核对：候选 `T_s2t`，离线 evaluator 用 `inv(T_s2t)` 对 `T_gt_c2i`，目标点云 `pcd_points` 计算 RMSE；与归档 compare 一致。
- 离线 GT-only metrics cache：`build_allrep_metrics.py --dataset scannet` 生成 `output/freereg_d1d/allrep_candidate_metrics_scannet.json`（dict(meta, rows)，含 manifest/proposal/evaluator hashes；只供 Phase2 evaluator）。严格 join 按 `(pair_id, stream, rank, pose_hash)`，所有列（names/candidate_ids/pose_hashes/RR/RRE/RTE）长度 == n_pool_raw；默认 7S/ScanNet 的 `M_raw5` 在 `current_bank14` 逐对复现归档通道/T/指标/汇总（≤1e-9；7S 之前已过，本轮重跑 ScanNet 需证明；7S refresh 也需检查 default parity 与 old summary 一致）。
- 统一 AGENTS v2 指标：fixed manifest denominator；scene-macro RR/RRE mean+median/RTE mean+median/bad_rate/bad_total/valid；无效保留分母；IR/FMR N/A pose-only；所有集合×公式全部报告；paired repairs/regressions 与宏平均恒等式；oracle 覆盖与成员检查；严格 JSON allow_nan=False。

## 4. 预注册判定与披露
- 7S 四格归因（同候选集合、同集合内 zscore、同顺序/tie-break；主比较集合预注册为 `pool_unique`，其余集合用于诊断）：
  | FixedSourceView 几何总系数 | 仅 raw | raw/fill 各半 |
  |---|---|---|
  | 6 | `M_raw5` | `M_dual_avg` |
  | 12 | `M_raw5_geomx2` | `M_dual` |
  主比较为右下 `M_dual` vs 左下 `M_raw5_geomx2`（同为几何总权重 12，仅证据来源不同）；并用配对 repairs/regressions/宏差值报告四格之间（`M_raw5→M_raw5_geomx2`, `M_dual_avg→M_dual`, `M_raw5_geomx2→M_dual`, `M_raw5→M_dual_avg` 等）的具体指标差值，**不直接称统计显著**。若 `M_dual` 与 `M_raw5_geomx2` 差值接近零，只能说“未观察到 filled 替换相对 raw 加权翻倍的额外净收益”，不能断言收益主要来自权重×2（可能存在不同 pair 的收益与损失抵消）。该归因仅针对 **FixedSourceView 证据配比**：D5 与候选池仍含 filled；相同系数总量不等于相同组合方差，也不足以证明 raw/fill 双向协同优于两种单表示。
- ScanNet：报告全部 7 公式×3 集合的 RR/RRE/RTE/bad/valid、相对 default/DA3/raw 的完整差值、per-scene、覆盖、paired identity；**不因 ScanNet 结果调参/改公式**。辅助比较条件如实列出，未满足时作为迁移权衡披露，不隐藏、不因此判评测失败。
- 复用 7S 证据边界：记录 `source_evidence_sha256`、原 producer provenance、新 selector 版本与冻结公式/集合定义；校验 2629 对完整、候选身份/顺序、三集合索引；从对应集合通道重新做集合内 zscore（不截取其他集合已标准化分数）；断言旧 6 公式×3 集合选择不变；全部新选择落盘后才加载 GT metrics/归档比较。若旧 metrics cache 的 provenance 因本轮编辑 `build_allrep_metrics.py`/`multirep_common.py` 变化，则重建成 GT-only cache，不覆盖或关闭校验。
- 探索性披露：`M_dual`/`M_raw5_geomx2` 为预注册对照公式；7S full 与 ScanNet full 均属于本轮/前轮探索性/迁移诊断，非独立盲确认；不拟合权重/不删样本/不改默认配置。
- AGENTS v2 可检查断言：固定 manifest 2629/551；无效位姿 RR=0、bad=1、RRE/RTE=null 不进误差均值，零有效位姿 scene 不静默移除；pose-only IR/FMR=null/N-A；scene 等权宏平均，bad_total/valid 全量计数；配对恒等式 `ΔRR=mean_scene((repairs−regressions)/n_scene)`；严格 join `(pair_id,stream,rank,pose_hash)` 与列等长；`duplicate_of` 成员映射；覆盖统计仅 Phase2；`allow_nan=False`。
- 代码实现在同一 `experiments/freereg_multirep/` 下参数化 dataset；新增 `--dataset`, `--reuse-evidence`, `--metrics-cache`（默认按数据集），校验 provenance；先 smoke（7S reuse 子集无GT校验/重选 dry-run + ScanNet `--limit 2` Phase1 smoke，不加载 Phase2 GT）再 full；单测扩展覆盖 dataset config、geomx2 公式、reuse 选择不加载 metrics、ScanNet frozen refs、strict join、无效位姿 schema/宏平均/配对恒等式、IO防覆盖与白名单 manifest。计时区分缓存重选、Phase1 与端到端；本轮未测端到端 FPS 记未测，不用 evidence 重选吞吐替代。

## 5. 产物
- 计划/图：本文件；`idea-stage/figures/multirep_control_scannet_flow.png`（`draw_multirep_control_scannet_flow.py`）。
- 代码：扩展 `experiments/freereg_multirep/{multirep_common,build_allrep_metrics,build_inference_manifests,multirep_diag,test_multirep_units}.py`。
- 输出：白名单推理 manifest `output/freereg_d1d/inference_manifest_{7s,scannet}.json`；7S refresh `output/freereg_d1d/multirep_evidence_7s_control.json` / `multirep_diagnosis_summary_7s_control.json`；ScanNet `output/freereg_d1d/allrep_candidate_metrics_scannet.json` / `multirep_evidence_scannet.json` / `multirep_diagnosis_summary_scannet.json`；结果文档 `idea-stage/D1E_CONTROL_SCANNET_RESULTS_20261221.md`。
- 评审：Codex gpt-6-astra(max) 设计+代码审查记录到 `output/freereg_d1d/` 与结果文档；只读评审后执行。


## 6. 执行结果
- 2026-12-21 已执行（代码 round2 ACCEPT WITH FIXES 后；仅 1 MINOR 文档候选数已修）；结果/全部 7×3/paired/覆盖/per-scene/完整三参考差值/限制/成本：`idea-stage/D1E_CONTROL_SCANNET_RESULTS_20261221.md`；JSON `output/freereg_d1d/multirep_diagnosis_summary_{7s_control,scannet}.json`。默认配置未改。
