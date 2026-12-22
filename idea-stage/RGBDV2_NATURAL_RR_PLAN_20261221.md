# RGBDScenesV2 test 统一评测与自然 RR 证据研究方向（2026-12-21，v2 按评审修正）

## 0. 研究动机（用户目标复述与边界）
用户要求：把 **RGBDScenesV2 的 test 划分**（`/home/data/return/paper_exam/datasets/RGBDScenesV2`；可配准 pair 筛选 `/home/data/return/paper_exam/UniCorrn/research/curated_eval/metadata/matchable_20261021`）作为评判数据集；并且希望以**更自然的方式**取得 RR 提升——像 D5 连续结构似然那样，由清晰的几何/物理机制带来收益，而不是靠多表示候选池扩张或手调 z-score 权重叠加。完整目标仍是自然 RR 提升；R0 诊断是前置步骤，不是终点，不允许收窄研究问题。

硬约束（沿用 AGENTS.md v2 与冻结协议）：
- training-free：不训练/微调任何网络或适配器；
- 推理/选择阶段不看 GT（位姿、传感器深度、标注、目标对应真值都不进入选择）；GT 仅离线 Phase-2 评测与诊断；
- 无硬阈值分类/筛选/弃权删样本；固定 manifest 分母 231，不删除困难 pair；
- 不按数据集调参、不改默认 `config/d1d_default.yaml`；
- 统一 AGENTS v2 评测（scene-macro RR、RRE mean/median、RTE mean/median、bad_pose rate/total、valid；pose-only 的 IR/FMR=N/A；RR=RMSE(target cloud points)<0.1m；RRE≥5°或RTE≥0.1m或无有效位姿为 bad）。

## 1. 数据契约（RGBDScenesV2 test）
- 原始 metadata：`datasets/RGBDScenesV2/metadata/test.pkl`（497 对，scene 11–14）。
- 既有人工规则筛选集合 `matchable_20261021`（README 规则：精确 pair 保留例外优先；否则命中复核 notes/RGB 规则/点云规则者排除，其余保留；**不要求每对逐一人工确认**）：`matchable_pair_rgbdv2_test.csv` 保留 468 对（原始排除 29，见 `matchable_pair_rgbdv2_test_excluded.csv`）；在其上沿用 AGENTS 覆盖率 ≥50% 得 **231 对**（原始 overlap≥0.5 为 242 对，其中既有规则排除 11 对后保留 231；**不重调半径/不重建筛选**）。场景计数：scene 11:20, 12:41, 13:73, 14:97；82 唯一源图、82 唯一目标云；固定分母 231。数据准入/评测阈值是离线口径，不是推理阶段质量筛选。
- 输入文件：源 RGB `datasets/RGBDScenesV2/data/<image_file>`；目标点云 `datasets/RGBDScenesV2/data/<cloud_file>`；内参 `datasets/RGBDScenesV2/data/<scene>/camera-intrinsics.txt`（fx=fy=540.021232, cx=320, cy=240；逐 scene 校验一致）；源传感器深度 `depth_file`（mm uint16，区别于原始 0.1mm）只用于离线 evaluator，**不用于推理/选择**。
- 位姿约定（明确矩阵方向）：metadata `image_pose`/`cloud_pose`，已验证 `T_gt_c2i = inv(image_pose) @ cloud_pose`（cloud→image）；`T_gt_i2c = inv(T_gt_c2i)`（image→cloud）。所有候选位姿统一为 **T_i2c（source image camera → target cloud frame）**，与历史 `solve_continuous`/SP 输出一致；Phase-2 evaluator 接收 T_i2c 后按 AGENTS 取逆得 cloud→image 的 `T_est` 计算 RR/RRE/RTE。
- 生成 manifest：`output/freereg_coarsepose/manifests/rgbdv2_test_matchable_overlap50.json`，字段：pair_id/scene/image_file/depth_file/cloud_file/source_rgb/source_depth_gt/target_cloud/intrinsics/overlap/img_overlap/pcd_overlap/source_pose/target_pose/**T_gt_c2i/T_gt_i2c**（旧 `cloud_to_image`/`T_gt` 二义字段不再使用）。不修改原始 metadata/curated 文件。
- GT 隔离接口：离线 builder 同时写**严格白名单 inference manifest**（仅 pair_id, scene, image_file, cloud_file, target_cloud, intrinsics, source_rgb；所有 Phase-1/缓存/提案/selection 只读它）与**完整 GT manifest**（含 poses/depth/overlap/T_gt/imference sha；只在 Phase-2 binding 校验后读取）。推理 worker 只接收白名单行（不含 overlap/pose/depth/source_depth_gt/annotation）；manifest 建库离线读取 GT 不属于推理泄漏。Phase-1 selection meta 绑定 manifest SHA、proposal 文件 SHA、候选顺序/姿态哈希；Phase-2 用 frozen 函数重建 bank/dedup 并重放 D5/M 公式校验方法身份，缺失方法按 invalid 保留分母，契约漂移拒绝。

## 2. Phase R0：数据缓存 + 冻结基线评测（先诊断）
1. **源侧深度**：冻结 `DA3METRIC-LARGE`（`experiments/freereg_da3/precompute_da3.py`；原图 RGB + K；离线 HF cache；不读传感器深度/目标点云；不使用 DA3 预测位姿/K）生成 82 张唯一源图的米制深度 `output/freereg_coarsepose/rgbdv2/da3/<image>.npy`（raw*focal/300 后恢复原分辨率；`return-unicorrn` env）；记录 job manifest/哈希/耗时。
2. **目标渲染/结构缓存**：按冻结构建器/常数（无新参数）：
   - 目标点云 z-buffer 渲染 radius=2 + 最近邻填洞 → `target_depth/<cloud>.depth.npy/.depth16.png`；
   - `structural_cache/src`：`build_structural_cloud(Ds, K, stride=4, maxpts=2500, seed=1)`（与 7S/SN 源缓存一致）；
   - `structural_cache/tgt_conf_adap_v2`：`build_rendered_target_field(C, K, 480, 640, stride=4, maxpts=2500, seed=1, conf_ratio=3.5, conf_floor=0.5)`（默认 D5 目标缓存）。
3. **冻结候选（分别沿用历史输入精度/调用契约，分开保存）**：
   - **Anchor**：`run_rgbdv2_anchor.py`，npz 原 dtype(float32) + `solve_continuous(seeds=(0,1), stage2_top=4)`（其余默认参数；契约同 `run_7scenes_thresholdfree.py`），写 `output/freereg_coarsepose/rgbdv2/TF_GLOBAL_CONF_ADAP_V2.json`；**不与 D4 共用一次求解结果**。
   - **D4**：`run_rgbdv2_d4.py`，caches 转 float64 + `solve_continuous(seeds=(0,1), stage2_top=4, n_cand_top=20)`（契约同 `export_tf_candidates.py`），写 `output/freereg_swapview/tf_candidates_rgbdv2.json`。
   - **SP 三表示**：`run_rgbdv2_sp.py` 冻结 `run_structural_prior.run_one`：`source_rep/target_rep = (dense_source_grid, raw_target_field) / (dense_source_grid, filled_target_field) / (point_cache_2500, raw_target_field)`，`source_proxy_contract=representation, rng_mode=independent, rotation_opt=True, translation_prior=corr, control=none, trajectory=False`。
   - 复现披露：历史归档 `TF_GLOBAL_CONF_ADAP_V2` 在当前环境重解与归档位姿不一致（既有 `FULL_EVAL_ARCHITECTURE_20261219.md` 已披露历史环境/候选生成器差异）；在 7S 首对诊断中当前 float32 与 float64 契约返回值相同且等于 D4 top1，均不同于历史归档。故 RGBD-v2 的 anchor/D4 只声称按各自契约在**当前冻结代码**上新生成，不声称逐 bit 复现旧归档；两文件分别落盘并记录契约。
   - **冻结默认 bank 明确定义**：`StructBank-MEV` 默认 = anchor + 13 个交错去重槽（D4 与 SP dense_source_grid+raw_target_field 逐轮交替；允许欠填，anchor-first tie；**不保证恰有 14 个不同姿态**）；选择器 M_raw5（五通道 zscore 权重 D5=3, raw normal_dot=4, raw edge_cd=2, rot=2, nn_abs=1；权重/常数固定，不改）。
4. **Phase-1 GT-free 选择落盘**：`select_rgbdv2.py`（workers 仅收 sanitized rows 与提案 JSON）先计算所有候选集合与全部方法选择并保存 `output/freereg_rgbdv2/rgbdv2_selection_r0.json`；**保存并冻结后 Phase-2 才读取 GT**。主消融：同一冻结 B14 bank 上比较默认选择器 vs `S_D5 = S_sel + 0.05*S_search`（一律用共同 D5 重新评分，不用 SP 文件里的 proxy score）；SP-only 明确为 `pool_unique`（anchor+D4+三 SP 去重全集）上 D5 与多表示公式，并单列 SP 来源；同时报告 anchor-only、D5-only（当前 bank/pool）、多表示诊断组合（pool_unique/bank_b14_rr4 公式）。
5. **统一离线评测**：`eval_rgbdv2.py` 固定 231 分母；**无效处理**：选择缺失/无效 SE3 记 `RR=0, bad_pose=true, pose_valid=false, RRE/RTE=null`（保留该 pair 在分母）；有效错误姿态仍计 RRE/RTE；某 scene 零有效位姿时其 RRE/RTE 不参与 macro、报告 `n_valid_scenes`（RR/bad 仍按固定分母覆盖全部 scene）。提案文件 `complete` 必须为 True、选择行不得有契约错误，否则阻止正式结果发布（不缩小分母）。输出 scene-macro RR、RRE mean/median、RTE mean/median、bad rate/total、valid、逐 scene、paired repairs/regressions（vs default）、候选 oracle 覆盖。**失败归因（retention gap 等）**：生成全集无正确候选 → generation gap；全集有但冻结 bank 无 → retention gap（同时报告 raw pool→unique pool→bank→selected 逐级）；bank 有但未选中 → selection gap。均为离线 GT 诊断，不进入推理。
6. **成本/FPS 口径**：分开报告 (a) selector-only 耗时与 FPS（含逐通道分解）；(b) 缓存摊销 FPS（82 唯一源图/82 唯一云复用，披露并发/硬件）；(c) 端到端吞吐（计入 DA3 推理、渲染/缓存构建、anchor/D4/SP 提案、选择；FPS=pairs/总耗时），不得以 selector-only 冒充整条方法。
7. **诊断目标**：量化 R0 默认相对 anchor/identity 的 RR 净收益，诊断生成/保留/选择瓶颈、D5 与其他通道排序相关性、正确候选与错误候选的几何/可见性区分。此阶段只诊断，不据 RGBD-v2 结果调参/改默认。

## 3. Phase R1：自然 RR 改进候选（R0 诊断后冻结公式再实现；R1 起即为探索性）
优先原则：选择有明确物理/几何意义的连续一致度/似然，不采用“按数据集网格搜索权重”或“盲目扩池抬覆盖”。首次依据带 GT 的 R0 结果选择 R1 方向或公式后，R1 即标记为**探索性验证**（测试分布/结果已参与方向选择）；7S/SN 已有历史开发，回测也不等于独立盲确认。R1 执行前冻结公式、常数、消融与成本预算。候选：
- **H-NAT1（D6：源视角渲染—可见性一致度）**：候选 T 把目标点云变到源相机（T_i2c^{-1}），无阈值连续 soft-splat/z-buffer 渲染目标深度/法向/边，与源 DA3 连续结构场在可见像素支撑上比较；增加深度顺序/遮挡一致的连续项。**新增量明确为**源视角渲染的深度顺序/遮挡解释（不是重复已有 SwapView FixedSourceView）。物理边界：被遮挡表面不等于 free-space 违例；渲染缺点/填洞不等于真实观测；DA3 是预测几何表面。用连续支持归一/空支持处理与尺度来源（仍含超参数，必须披露），防止仅很小可见区域获高分；不直接启用旧 `_free_pen` 的 `z>0.05` 门控并称无阈值。
- **H-NAT2（D5 的可见性/互支持连续化）**：D5 双向残差已存在；本候选新增量是连续**互支持/覆盖归一**约束（如前进/反向最近结构支持同时存在与覆盖率加权），目标是缓解平面/高权边或局部可见区域主导；以固定 bank 比较旧 D5 与新机制及去掉新增项的消融，报告实际 repairs/regressions，并按 D4/SP 来源分解。
- **H-NAT3（联合边—法向连续似然）**：D5 已含点面残差、法向与边权；本候选新增量是**新的联合对应/耦合机制**（如边—法向联合全局似然而非 zscore 多通道拼接），若 R0 显示旋转/平移耦合误差是瓶颈则优先。单一连续似然替代多通道 z-score 加权，不调固定权重；先 RGBD-v2 231 验证，冻结后 7S/SN 回测跨数据集一致性。
所有候选禁止：GT 进评分、按 RGBD-v2 选阈值/挑样本、仅靠扩池/复发权重获益、只报分数变高/相关性降低而不报 RR 与 repairs/regressions（不足以证明增量价值）。

## 4. 预注册验收/失败判据（R1）
- 主终点：RGBD-v2 test 231 固定分母 scene-macro **RR** 高于 R0 冻结默认（同一 evaluator/manifest；非 oracle 上界）；同时报告 RR/RRE/RTE/bad/valid、逐 scene、paired repairs/regressions、成本/FPS。
- 若 RR 未超过冻结默认 → 记本轮无增益；若机制消融不能区分新旧机制 → 记机制未获支持；若 RR 提升但 RRE/RTE/bad 恶化 → 明确记权衡，不隐藏。不能用删 pair/无效化/数据特异参数/阈值筛选取得。
- 因果/机制证据：与 anchor-only、D5-only、默认 bank 旧机制、去掉新增项的消融比较；固定 bank 避免扩池混淆；必要时做固定常数敏感性；每 scene 报配对变化；复用 82 图/82 云的 231 对不是独立样本。
- 独立性与披露：RGBD-v2 test 作为新判据，但 R0 GT 结果被用于选择 R1 方向后即为探索性验证；7S/SN 只作跨数据集回测，不反向调参；不改默认配置直到明确批准。FreeReg raw/DA3 reference 非 R0 前置；若要宣称相对其优势，必须在同一 231 对、同一 evaluator 重算，不能混用 UniCorrn 原协议数字。

## 5. 当前阶段产物与状态
- 本计划：`idea-stage/RGBDV2_NATURAL_RR_PLAN_20261221.md`
- 数据/模型流程图：`idea-stage/figures/rgbdv2_natural_flow.png`（`idea-stage/figures/draw_rgbdv2_natural_flow.py`），含 caches→提案→选择→GT barrier→离线 evaluator，R1 评分在推理侧，GT 边界仅包围离线 evaluator。
- 代码目录：`experiments/freereg_rgbdv2/`（含复制 `pipeline/`）；R0 scripts：`rgbdv2_common.py`, `rgbdv2_binding.py`, `build_rgbdv2_manifest.py`, `prep_rgbdv2_caches.py`, `run_rgbdv2_da3.py`, `run_rgbdv2_anchor.py`, `run_rgbdv2_d4.py`, `run_rgbdv2_sp.py`, `select_rgbdv2.py`, `eval_rgbdv2.py`, `diag_rgbdv2_r0.py`, `run_rgbdv2_default_method.py`, `report_rgbdv2_cost.py`, `test_rgbdv2_units.py`（7/7 PASS）。
- 实验树与代号映射：`实验树.md` 与 `idea-stage/IDEA_REPORT.md` 已登记 R0 节点及代号；旧“暂不测 RGBDv2”记录由本次新指令更新。
- 评审：设计评审（Codex gpt-6-astra max）ACCEPT WITH FIXES 已落实；R0 代码 round1 REJECT → round2 REJECT（1 CRITICAL diag容器 + binding bank/method replay/逐行SP/DA3 provenance/成本等 MAJOR）→ 已逐项修复并补 7 组合成/mock/231-pair diag 测试 → 重提 round3 后执行。
