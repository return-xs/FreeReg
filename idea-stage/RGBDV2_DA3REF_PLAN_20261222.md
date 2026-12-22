# RGBDScenesV2 test FreeReg DA3+prune B 参考评测计划（2026-12-22）

## 0. 研究动机与目标
用户指出：R1 D6 是针对 RGBD-v2 诊断选择的单数据集方案，不能作为满足泛化性的架构；需要找到**同一套 training-free 架构**，在 7Scenes test（2629）、ScanNet test（551）和 RGBDScenesV2 test（231）上同时满足：
- RR > FreeReg DA3 + prune B；
- 其他指标不劣化（至少不劣于各数据集冻结 D1-D default：RRE均值/中位数、RTE均值/中位数、bad_pose率/总数、valid不减少；同时报告相对 FreeReg DA3 的差值）。
- 推理/选择不用 GT、传感器深度、标注、overlap；无硬阈值分类/删样本；不调数据集特异参数；固定 manifest 分母；不改 `config/d1d_default.yaml`。

7Scenes/ScanNet 已有统一 AGENTS v2 的 FreeReg DA3+prune B 参考和 D1-D default / 多表示候选结果；**RGBDScenesV2 test 231 上还没有 FreeReg DA3+prune B 参考值**。在不知道这个目标值之前，不能判断现有架构（例如 `pool_unique × M_dual`）或新架构是否“超过 FreeReg DA3 且其他指标不劣化”。本实验只补齐这个冻结参考，并产出跨数据集候选筛查表；不是新方法、不调参、不改变默认。

## 1. 固定输入与协议
- 输入：`output/freereg_coarsepose/manifests/rgbdv2_test_matchable_overlap50_inference.json`（231 pairs；82 unique RGB/82 unique clouds；仅白名单字段）。GT manifest `rgbdv2_test_matchable_overlap50.json` 只在 Phase-2 evaluator 读取。
- 源深度：冻结的 DA3METRIC-LARGE 输出 `output/freereg_coarsepose/rgbdv2/da3/<image>.npy`（`run_rgbdv2_da3.py` 的 provenance 校验：模型 snapshot/weights/config SHA、82 jobs、RGB/K/output SHA）。
- 目标深度：从 inference manifest 的 target cloud + K 用固定 `render_variant(..., radius=2, fill=True, mode='rc')` 渲染 480×640 目标深度，固定 float32 米制 NPY 与 uint16 毫米 PNG 转换（`clip(round? no: np.clip(D*1000,1,65535).astype(uint16))`，与原 prep 一致），输出本次实验目录 `output/freereg_rgbdv2_da3ref/target_depth/`；记录 cloud/K/参数/两输出 SHA。仅用 inference-visible RGB/cloud/K。**正式特征提取前将新渲染的 82 个 NPY 数组与 PNG 解码像素逐一和冻结 R0 `output/freereg_coarsepose/rgbdv2/target_depth/` 对比，要求逐元素一致（当前预检查 max diff 0）；任何差异须解释并解决，不覆盖 R0、不按效果选版本。**
- 统一 AGENTS v2：231 固定分母；IR 半径 .05m / depth<=6m；FMR IR>=.1；RR 用 PnP-RANSAC 在目标云点上的 RMSE<0.1m；RRE/RTE 覆盖所有 pose-valid pair（含错误姿态）；bad_pose=RRE>=5° 或 RTE>=0.1m 或 num_corr<4 或无效 PnP；scene-macro 聚合（31? no 4 scenes: 20/41/73/97）。

## 2. Phase-1（GT-free）FreeReg 特征与匹配
- 为不改变原 FreeReg 推理，使用原始 `pipeline_feat` / `pipeline_match`（复制到实验目录的 `pipeline/`；模型 checkpoint 与 prompt/seed/step/FCGF 设置与 7Scenes config 一致；两个变体共享共同 7Scenes 配置的 `match.dpt_mask.max=eval.mask.max=10`，只切换官方层级列表）：
  - ControlNet RGB diffusion features + FCGF geometric features（源：RGB 分支 + DA3 depth；目标：渲染 depth 分支）。
  - 为了在同一特征提取上公平评估两个官方层级列表，一次 forward 保存 union save_layers `[0,2,4,6]`（模型原本输出全部层，不改变推理；两种配置 max check layer 都是 6，关键点网格不变）；匹配时分别使用共同 7Scenes 配置下的 `check_layers=[2,4,6]`（7Scenes/3DMatch 层级列表）与 `[0,4,6]`（ScanNet/KITTI/demo 层级列表）。两变体完整报告；不根据结果选择或改权重。准确称“共同 7Scenes 超参下的两个官方层级变体”，不称完整复现两套数据集配置。
  - 特征配置只设置数据源几何元数据（RGB/depth size 640×480、相机 K=[[540.021232,0,320],[0,540.021232,240],[0,0,1]]、dpt_scale=1000）与 FreeReg 原配超参；无数据集特异方法参数。
- 匹配：`pipeline_match(cfg, rgb_ftype=['rgb_df','rgb_gf'], dpt_ftype=['dpt_df','dpt_gf'], processor_type='se3', weight=[1,1])`；逐 pair PCA + 特征融合 + mutual NN 完全复用原函数；**只调用 feature_pca_and_aggregate -> feature_match -> prune_edges，不调用会执行 SE3 或读取 GT 的 match/process_meta/run**。PCA 缓存 key 显式含变体名与配置 SHA（`sid=f"{variant}_{cfg_sha8}_{pair_id}"`），两变体互不复用 PCA 结果；记录配置哈希。
- 剪枝：对每个变体的 mutual NN 匹配 `prune_edges(..., tau=0.3, grid=9, min_edges=6, seed=2929)`（原 FreeReg DA3+prune B 协议；禁止改 tau/seed）。`kept` 是 N×2 原始关键点索引对；`n_kept=len(kept)`，不依赖 fallback 时可能为零的 stats 字段。
- 输出 Phase-1：每 pair 的 `pps` 和 `kept`（原始索引对）、n_pps=len(pps)/n_kept=len(kept)、prune stats、耗时；完成标志仅在全部 231 无错误时置 true。
- 失败语义：缺文件、哈希错、重复/额外 ID、配置/输入绑定不符属于执行失败，不发布正式结果；正常得到零对应、少于四对应或无效 PnP 属于方法结果，保留记录和固定分母按协议计失败。
- smoke：使用独立输出目录，先对完整 inference manifest 执行 `verify_da3_provenance()` 与输入校验，再按预先固定顺序取前 2 对做特征→匹配→prune；不得与正式输出混用。正式提取固定遍历顺序、固定启动和配置；不做“文件存在就跳过”的随机状态续跑。
- Phase-1 不读取 GT manifest、不读取 sensor depth、不做选择/不输出样本筛选。

## 3. Phase-2（GT-only）统一评测与候选筛查
- `eval_reference.py` 先校验 Phase-1 产物完整性/输入哈希（inference manifest、DA3 provenance、target render 输入、配置）与 231 IDs，再加载 GT manifest（T_gt_c2i/T_gt_i2c、source_depth_gt、target_cloud）。
- 对两个变体分别按 AGENTS v2 逐 pair 计算 `eval_freereg_pair` 等价指标（IR/FMR/RR/RRE/RTE/bad_pose/num_corr），scene-macro + per-scene；报告 `da3_prune_l246`、`da3_prune_l046` 以及其参考 summary/deltas。
- 输出 `output/freereg_rgbdv2_da3ref/rgbdv2_da3ref_eval.json`。
- 指标细则以 evaluator 实际代码为准：同时保存 `num_corr_pnp`（有效像素/有限目标点，PnP 使用）与 `num_corr_ir`（再经 0<GT depth<=6m 筛选）；逐场景均值和逐场景中位数后跨场景等权宏平均，bad_pose_total 另求和；无有效姿态场景报告 RRE/RTE N/A 和有效场景数，不因为排除该场景而判非劣通过。
- 候选跨数据集筛查只读现有 Phase-2 归档（7S/SN frozen selection summary/eval JSON；RGBD-v2 `rgbdv2_eval_r0.json` + 本参考），不再触达推理/选择或按 GT 重新挑候选。**明确区分两类条件**：(A) RR 分别超过各数据集 DA3 参考（RGBD-v2 同时报告两个层级变体，并预先规定达标需超过两者 RR）；(B) 其他指标（RRE mean/median、RTE mean/median、bad_pose rate/total、valid）不劣于冻结 default；同时报告相对 DA3 的差值，不混称。无任何已有方法同时满足三数据集时，才设计新的通用架构。

## 3b. 成本/FPS 口径（预注册）
- 分别记录：DA3 源深度（引用历史 `da3_meta` 官方计时，不能记 0；若复用历史缓存说明 provenance 绑定）、目标渲染、源特征提取、目标特征提取、每变体 PCA/match/prune、Phase-2 PnP/eval 计时。
- 报告两种 FPS：缓存条件下（复用已构建特征/渲染，仅匹配+prune 或仅推进选择）与完整首次构建摊销（DA3+渲染+特征+匹配+prune+评估），均给出公式和 wall/并发；两个变体共享特征的成本明确单列，双变体实验吞吐不称为单方法 FPS；GT 指标计算单列，不混入推理 FPS。GPU 运行前 `nvidia-smi` 选最空闲卡并在进程启动前设置 `CUDA_VISIBLE_DEVICES`（底层存在 `cuda:0` 与无参数 `.cuda()`）。

## 4. 评审、隔离与合规
- 目录 `experiments/freereg_rgbdv2_da3ref/`（复制 `pipeline/`；脚本：特征提取/匹配/评测/单测/README；配置 `configs/`）。
- 设计评审（Codex gpt-6-astra(max)，含研究动机）→ 修复 → 代码评审 → 修复 → smoke/小样本 → 全量。GPU 运行前用 `nvidia-smi` 选择最空闲卡。
- 所有产物写在 `/home/data/return/paper_exam/FreeReg/output/...`（cwd 下），禁止 `/tmp`、`/`、`~/`。
- 训练/微调禁止；无任何 GT 进入 feature/match/prune；无阈值删 pair；默认配置与 R0/R1 冻结产物不改。

## 5. 流程图
见 `idea-stage/figures/rgbdv2_da3ref_flow.png`（脚本 `draw_rgbdv2_da3ref_flow.py`）。
