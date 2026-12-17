# 7Scenes test（matchable + overlap≥50%）三架构统一评测（2026-12-17）

> **协议更正提示（2026-12-17 后续）**：本文件中的 `IR_match` 使用 0.3m 阈值（来自 FreeReg `pipeline/gen_eval.py`/config 的 `eval.ir.thres=0.3`），不是 2D3DMATR 标准；2D3DMATR 使用 `acceptance_radius=0.05m`、FMR=IR>=0.1、RR=RMSE<0.1m、RRE/RTE 仅成功对。本文件此前的 IR/RR 数值需按 `AGENTS.md` 的 2D3DMATR 评测协议重评后才能作为最终结论。


## 研究动机

按用户要求，在 7Scenes test 集上比较 **FreeReg raw**、**FreeReg DA3+剪枝变体 B**、**我们的 training-free TF_GLOBAL**，统一数据、GT 与评测协议，指标 IR、RR、RRE、RTE。

## 评测集合与覆盖率口径

- 数据：`/home/data/return/paper_exam/datasets/7Scenes`；
- 仅保留 `UniCorrn/research/curated_eval/metadata/matchable_20261021/matchable_pair_7scenes_test.csv` 中 curated 筛选后的 pair（人工筛选规则 + keep override 已反映在该 CSV；不是逐对人工确认）；
- 覆盖率采用 `UniCorrn/data/datasets_generate_scripts/7scenes/build_metadata.py` 定义：源 depth 反投影与目标点云的双向 3D 最近邻（r=0.0375），`overlap = min(img_overlap, pcd_overlap)`，保存在 `datasets/7Scenes/metadata/test-full.pkl` 并由 curated CSV 继承；筛选 `overlap >= 0.50`，得到 **2629 对**（7 场景：redkitchen 855, office 508, fire 504, chess 347, pumpkin 305, heads 60, stairs 50；507 唯一源图、544 唯一目标点云）。
- Manifest：`output/freereg_coarsepose/manifests/7scenes_test_matchable_overlap50.json`。
- 流程/结构图：`idea-stage/figures/7scenes_eval_flow_20261217.png`。

## 三架构与输入

1. **FreeReg raw**：ZoeDepth 源深度 + ControlNet 扩散特征/FCGF + 互选最近邻 + 原版 `ransacor(0.2, 50000, scaling=True)`（Open3D 0.11.2，`max_validation=1000` 上限，原版随机源）；目标为点云渲染深度。
2. **FreeReg DA3+剪枝 B**：DA3 源深度 + 严格 I2P（目标帧不读 RGB）+ 尺度一致性剪枝 τ=0.3（seed=2929）+ 原版 `ransacor`；与之前 `FAIRNESS_DECOMPOSITION` 的 B 组一致。
3. **TF_GLOBAL（我们）**：DA3 源深度 + 目标点云渲染深度；D1–D3 连续结构云 → D4 两阶段连续全局优化 → D5 连续似然 MAP；无训练、无 GT、无 FreeReg 特征/边缓存；本评测搜索预算 `seeds=(0,1), stage2_top=4`。
4. **Identity 对照**：T=I。

推理阶段均不使用 GT。目标点云渲染：`render_7scenes_target_depth.py` 从 `cloud_NNN.npy`（目标相机系）做 z-buffer（半径 2px）+ nearest-fill（不读 target 原始深度）；`build_7scenes_target_index.py` 保存填洞前有效掩码与胜出原始点索引用于 IR_match。源内参 K=585 为 7Scenes metadata 的近似标定（已注明）。

## 统一评测协议

- GT 位姿：`T_gt = inv(cloud_pose) @ image_pose`（source image camera → target cloud camera；与 pkl `cloud_to_image = inv(image_pose)@cloud_pose` 差 <1.2e-15）；
- 位姿误差：FreeReg 官方 `utils.r_eval.compute_T_err`；
- RR：`RRE<20° 且 RTE<0.5m`；strict RR：`RRE<5° 且 RTE<0.2m`；
- SE(3) 合法性：4×4 有限、末行 0001、`R^T R=I` 且 `det(R)=+1`（1e-3）；非法输出计为 RR 失败并保留原矩阵；全对均值使用统一声明的惩罚（RRE=180°, RTE=10m），另列有效位姿均值；
- **IR_match**（仅 FreeReg raw/B）：FreeReg `gen_eval` 口径 <0.3m 对应内点率；使用源 GT depth 在匹配源像素点，以及目标点云在匹配目标像素上的**真实 splat 支持原始点**；渲染填洞区域不计分；报告有效边数/总边数；
- **IR_pose**（所有方法统一）：固定采样源 GT depth ≤3000 个有效像素，经预测位姿变换到目标相机后，到目标点云最近点距离 <0.3m 的比例；
- 同时报告全对与成功对 RRE/RTE、中位数；耗时仅报告 TF_GLOBAL（其余方法未统一计时，不虚报 FPS）。

## 结果（n=2629，overlap≥0.5）

| 方法 | IR_match | IR_pose | RR (20°/0.5m) | strict RR (5°/0.2m) | 全对 RRE (valid / penalty) | 全对 RTE (valid / penalty) | 成功对 RRE | 成功对 RTE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Identity | — | .7752 | .3317 | .0186 | 21.40° / 21.40° | .640 m / .640 m | 10.89° | .276 m |
| FreeReg raw | .7420 | .8980 | .8551 | .2389 | 8.29° / 8.42° | .309 m / .316 m | 6.42° | .250 m |
| **FreeReg DA3+剪枝 B** | **.9479** | **.9163** | **.9779** | **.6181** | **4.69° / 4.76°** | **.177 m / .181 m** | **4.19°** | **.163 m** |
| 我们的 TF_GLOBAL | —（pose-only） | .8944 | .9095 | .4245 | 8.89° / 8.89° | .266 m / .266 m | 4.97° | .195 m |

补充：
- FreeReg raw 有 2/2629 个输出 `det(R)=-1`（非 SE(3)，计为失败）；DA3+剪枝 B 有 1/2629 个 `det(R)=-1`；TF_GLOBAL 全部 2629 个位姿合法。
- FreeReg raw 平均总边 228.0、splat 有效边 96.9；B 总边 107.0、有效边 47.0（填洞像素排除后）。IN：raw 74.47、B 45.56；FMR：raw .9985、B .9947（仅对应级参考）。
- TF_GLOBAL 全量耗时：40 并行 wall 1079.5s（吞吐 2.44 pair/s）；单对平均计算 16.29s（串行吞吐 .061 pair/s）。FreeReg 匹配阶段 4 shard 共约 8–9min（含 GPU 匹配；未作为统一 FPS 比较）。
- 结论：
  1. 统一协议下 **FreeReg DA3+剪枝 B 最强**（RR .9779、strict .6181、IR_match .9479、RRE 4.69°、RTE .177m）。
  2. 我们的 TF_GLOBAL 优于 FreeReg raw（RR .9095 vs .8551、strict .4245 vs .2389、RTE .266 vs .309m、成功对 RRE 4.97° vs 6.42°、成功对 RTE .195 vs .250m；IR_pose .8944 vs .8980 基本持平），但全对有效 RRE raw 8.29° 略低于我们 8.89°，且整体显著低于 DA3+剪枝 B。
  3. 7Scenes 上 DA3+剪枝 B 的原版求解器与严格 I2P 边集非常强；TF_GLOBAL 的连续结构似然在部分 pair 上误差尾部更大（RRE 中位 4.64°，但全对均值 8.89°），后续需改进低重叠/平面对称/尾部分布与 FPS。
- 实现修正记录：Codex 评审发现并修复 (1) PCA 缓存键丢失目标序列导致 125 组冲突 → 改用完整 `pair_id` 作键，已重新生成全部 2629 个 PCA 缓存并验证与原 torch PCA 匹配逐元素一致；(2) `torch.load` 兼容 PyTorch 1.12/2.x；(3) 加入 SE(3) 合法性校验、缺失/错误状态、全对惩罚口径、IR_match 有效掩码与真实点云点、identity 对照；(4) raw/B 求解异常分开记录，避免相互抹除。

## 产物

- Manifest：`output/freereg_coarsepose/manifests/7scenes_test_matchable_overlap50.json`
- 数据生成：`experiments/freereg_coarsepose/{build_7scenes_manifest.py,render_7scenes_target_depth.py,build_7scenes_target_index.py,zoe_7scenes.py,extract_7scenes_features.py,precompute_7scenes_pca.py}`
- FreeReg：`{run_7scenes_freereg_match.py,run_7scenes_freereg_solve.py,merge_7scenes_pps.py}` → `output/freereg_coarsepose/7scenes/{freereg_match_pps.pkl,FREEREG_RAW_DA3PRUNE_poses.json}`
- TF_GLOBAL：`{build_7scenes_structural_cache.py,run_7scenes_thresholdfree.py}` → `output/freereg_coarsepose/7scenes/TF_GLOBAL.json`
- 统一评测：`eval_7scenes_all.py` → `output/freereg_coarsepose/7scenes/compare_7scenes_test_overlap50.json`
