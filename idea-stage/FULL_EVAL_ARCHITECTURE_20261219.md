# 当前配置与 TF-Global 结合架构 + 全量评测方案（2026-12-19）

## 研究动机

用户要求：说明当前配置（Structural-prior v2 多起点提案 + RRE-only 旋转候选共识选择）如何与 TF-Global 结合，然后开始 7Scenes、ScanNet 全量评测，评测标准严格按 `AGENTS.md` 统一 v2 协议。

## 当前架构（两层组合）

1. **TF-Global D4 候选生成（冻结现有模块）**
   - `experiments/freereg_coarsepose/continuous_global.py::solve_continuous`（既有 TF-Global 配置 seeds=(0,1), stage2_top=4, n_cand_top=20）使用冻结 `structural_cache/src` 与 `tgt_conf_adap_v2` 结构点云/法向/权重，输出 13 槽 D4 候选（及既有 TF-GLOBAL 最终位姿记录）。
   - 既有 TF-Global 最终结果 `TF_GLOBAL_CONF_ADAP_V2.json` 作为**历史归档基线**同协议重评；它是历史环境/候选生成器产物，不是当前生成器重解结果（ScanNet 551/551 的 best_T 与历史 T 存在环境差异，此前已披露），因此当前配置与基线差值不能全部归因于新增选择头；协议校对一致只证明评测口径一致。

2. **SwapView Structural-prior v2 附加候选（本分支新增，不改 TF-Global 内部）**
   - 输入同一 pair 的源 DA3 深度 `D_s` 与目标 cloud `Q`；经统一固定源场 `build_fixed_source_data` 得到源/目标结构点、法向、边权（无填洞；K=585 几何链声明沿用，P0 开放）。
   - 旋转假设：有效粗法向均匀采样 200/侧（seed0, κ=10），在 SO(3) 从 64 个固定随机起点梯度上升，保留全部 64 个旋转；平移假设：每旋转在零延拓 3D splat/FFT 法向条件化结构相关场中，在 `[-2,2]^3` 内用固定 σ_d=0.10m 连续软多样性取 8 峰；512 初姿经固定源视角 `FixedSourceViewObjective` 评分并用 proxy top16∪corr top8 的规范位姿去重起点做固定 pattern search，最终 13 槽（5 refined / 4 init proxy / 4 init corr）。
   - 范围更正：候选生成内部沿用既有优化（TF-Global 内部含 Stage-2 平移优化、导出的 13 槽还经过 D5 排序；Structural pattern search 同时更新旋转与平移）；**共识选出后不追加平移精化**，最终输出原地保留所选候选平移（并非“整个候选生成过程没有平移优化”）。全部参数冻结（v2）。

3. **RRE-only 旋转候选共识选择（当前选择头）**
   - 将 D4 13 槽与 Structural 13 槽合并为 26 槽候选（不重新提案、不改候选）。
   - 取每个候选 `T_s2t` 的旋转 `R_i`，计算 26×26 两两 SO(3) 角度，按固定 σ=10° 连续 Gaussian 核计算 `S_cons(R_i)=Σ_j exp(-0.5(θ_ij/σ)^2)`，选 top-1 作为粗位姿输出。
   - 只依据候选旋转；无训练/无 GT 评分/无阈值分类/无平移精化；输出保留该候选原始平移但评分不读平移。无对应关系输出（pose-only），故按协议 IR/FMR 不计算（null/N/A），RR 直接使用输出位姿作为 `T_est`。

## 全量评测方案

- 数据：`output/freereg_coarsepose/manifests/7scenes_test_matchable_overlap50.json`（2629 对，7 scene）与 `scannet_test_matchable_overlap50.json`（551 对，31 scene）；所有 manifest pair 固定分母，不删样本；错误/缺失计 RR=0/bad=True。
- 需要生成的候选：7Scenes 全量 D4（`tf_candidates_7s_full.json`，`export_tf_candidates.py` seeds0,1）与 7Scenes/ScanNet 全量 Structural-prior v2（`structural_7s_full.json`、`structural_scannet551_full.json`）；ScanNet 全量 D4 已有 `tf_candidates_scannet551.json`（seeds=0,1，551 对，0 error）。
- 统一评测脚本：`experiments/freereg_swapview/eval_full_swapview.py`，严格按 `AGENTS.md`：
  - `T_gt_c2i = inv(source_pose) @ target_pose`；输出 `T` 按源→目标 `T_s2t` 传给统一 `eval_ours_pair`（内部按协议取逆并计算 RR/RRE/RTE/bad/rmse）；目标点云 `Q` 上 RMSE<0.1m 记 RR=1；RRE/RTE 对所有 pose-valid 对；bad 包含 RRE≥5° 或 RTE≥0.1m 或无效/缺对应；逐 scene 求 RR mean/RRE mean+median/RTE mean+median 后跨 scene 等权宏平均；全 pair 固定分母；IR/FMR 因 pose-only 输出记 N/A（与既有 TF-Global ours 一致）。
  - 耗时/FPS 口径：只能给**归档分量耗时代理**（D4 `time_s` + Structural `sec` + 共识选择；两者并发/计时边界不同，且不含 DA3 深度推理、TF 结构缓存预构建与离线 GT 评测），报告 mean/median 及其倒数 `reciprocal_mean_s`，不称实测单进程 FPS 或端到端实时。
  - 基线：既有 `TF_GLOBAL_CONF_ADAP_V2.json` 在同一 evaluator 中重算，并与既有 `compare_*_agreement_v2_conf_adap_v2.json` 的 ours 指标逐对严格校对（ID 唯一、必需字段/空值对称、输出 checked/passed/failed 与失败明细）。
  - 契约：全量模式强制候选文件配置（D4 seeds=(0,1),stage2_top=4,n_cand_top=20；Structural v2 version/scalars）与每 pair 13+13 槽/rank 顺序；任何契约失败 pair 保留固定分母并记 invalid，合法重复旋转保留。
  - 声明限制：相机链 P0 开放；proxy≠D3(render(TQ))；本轮参数冻结、不在 test 上再调参；**dev56 全部 56 对包含在 7Scenes 全量 test manifest 中**，故全量结果不能表述为独立确认；扫描数据/内存/磁盘写入均在 `/home/data` 工作目录；耗时代理非端到端含 DA3。
- 输出：`output/freereg_swapview/full_eval_{7s,scannet}_v1.json`；报告 `IDEA_REPORT.md`/`EXPERIMENT_TRACKER.md`/`实验树.md` 及结果文档。

## 执行状态（已启动）

- 7Scenes D4 full 候选生成已启动（background）：`export_tf_candidates.py --dataset 7scenes --pairs-file output/freereg_coarsepose/manifests/7scenes_test_matchable_overlap50.json --out output/freereg_swapview/tf_candidates_7s_full.json --jobs 24` → log `output/freereg_swapview/tf_candidates_7s_full.log`。
- 7Scenes Structural-prior v2 full 候选生成已启动（background）：`run_structural_prior.py --dataset 7scenes --pairs-file .../7scenes_test_matchable_overlap50.json --out output/freereg_swapview/structural_7s_full.json --jobs 40` → log `output/freereg_swapview/structural_7s_full.log`。
- ScanNet D4 full 已存在：`output/freereg_swapview/tf_candidates_scannet551.json`（551 对，seeds=0,1，0 error）。
- ScanNet Structural-prior v2 full 候选生成已启动（background，jobs=8）：`run_structural_prior.py --dataset scannet --pairs-file .../scannet_test_matchable_overlap50.json --out output/freereg_swapview/structural_scannet551_full.json` → log `output/freereg_swapview/structural_scannet551_full.log`。
- 统一评测脚本 `eval_full_swapview.py` 已实现并在 dev56 固定候选上 smoke 校验：结果与冻结 `rot_cluster10` 一致（RR .3393 / RRE mean4.953° / median4.373° / RRE<5 .625 / RRE<10 .964 / bad48），56/56 对、0 error。
- 待候选生成完成后运行：`eval_full_swapview.py --dataset 7scenes ... --baseline-file output/freereg_coarsepose/7scenes/TF_GLOBAL_CONF_ADAP_V2.json --baseline-compare-json output/freereg_coarsepose/7scenes/compare_7scenes_test_overlap50_agreement_v2_conf_adap_v2.json --out output/freereg_swapview/full_eval_7s_v1.json`（ScanNet 同理，manifest/`TF_GLOBAL_CONF_ADAP_V2.json`/`compare_scannet_test_overlap50_agreement_v2_conf_adap_v2.json`）。
- 注意：当前系统 CPU 被其他用户训练任务重度占用（load average ~90+），全量 Structural prior 每对耗时远高于 dev56；全量任务预计需较长时间。无 GPU/训练；候选与结果写入 `/home/data` 工作目录。
