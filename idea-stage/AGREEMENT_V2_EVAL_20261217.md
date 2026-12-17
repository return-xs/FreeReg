# 统一评测协议（AGENTS.md v2）7Scenes / ScanNet 三架构重评（2026-12-17）

## 研究动机

按用户更新后的 `FreeReg/AGENTS.md`「## 评测协议」重新评测 7Scenes 与 ScanNet，对比 FreeReg raw、FreeReg DA3+剪枝 B、我们的 TF_GLOBAL。统一使用同一套评测脚本（`experiments/freereg_coarsepose/eval_agreement_v2.py`），不再使用各方法项目自身评测脚本。

## 数据与覆盖率

- **7Scenes test**：`UniCorrn/research/curated_eval/metadata/matchable_20261021/matchable_pair_7scenes_test.csv` 中 curated 可配准 pair，按源 `datasets/7Scenes/metadata/test-full.pkl` overlap（双向 3D NN r=0.0375 取 min）筛选 `overlap>=0.5` → **2629 对**（7 场景；507 源图/544 目标 cloud）。Manifest：`output/freereg_coarsepose/manifests/7scenes_test_matchable_overlap50.json`。
- **ScanNet test**：按用户确认也使用 `matchable_20261021` 的 curated 可配准 pair；`matchable_pair_scannet_test.csv` 按源 `datasets/scannet_gen/metadata/test.pkl`（UniCorrn `build_scannet.py` 生成，31 场景 test 帧划分）overlap>=0.5 → **551 对**（31 场景；251 源图/247 目标 cloud）。Manifest：`output/freereg_coarsepose/manifests/scannet_test_matchable_overlap50.json`。
- 说明：ScanNet 数据为 `datasets/scannet_gen`（`depth_file`/`cloud_file`/`camera-intrinsics.txt` 齐全），不是 FreeReg 原始 `data/scannet`；因此该 551 对结果与之前 2635 对结果不可直接对比。此次按用户明确要求在 ScanNet 上也应用 matchable_20261021 筛选。

## 统一评测协议（AGENTS v2）

- 图像侧 GT depth：`metadata["depth_file"]` 原始 uint16 毫米，`scaling_factor=1000` 转米；有效条件 `0 < d <= 6.0 m`（2D3DMATR `depth_limit=6.0`）；不是目标点云、不是方法预测 depth。
- 图像侧 3D 点：匹配源像素 `uv=(u,v)` 用图像相机内参 `K` 与 GT depth 反投影。7Scenes `K=585` 近似标定；ScanNet 用各场景 `scannet_gen/data/<scene>/camera-intrinsics.txt`（约 577.59/577.87 等）。
- 目标侧 3D 点（FreeReg raw/B 对应）：目标渲染深度反投影 `dpt_kpts_xyz`（由目标点云渲染得到），不强制映射到 `cloud_*.npy` 点；RR 的 RMSE 按协议在目标点云 `cloud_*.npy` 的 `pcd_points` 上计算。
- GT 位姿方向：`T_gt = cloud_to_image = inv(image_pose) @ cloud_pose`（点云相机系 → 图像相机系），与 `scannet_gen` / 7Scenes `cloud_to_image` 逐对断言一致。
- **IR/FMR（FreeReg raw/B）**：
  - 对应集：方法输出的匹配（raw 用未剪枝互选 `pps_raw`；B 用 τ=0.3 剪枝 `kept`），对应为源图像像素 `uv` ↔ 目标 3D 点 `dpt_kpts_xyz`。
  - IR：用 GT 位姿把目标 3D 点变换到图像相机系，与源像素 GT depth 反投影的 3D 点比较；3D 欧氏距离 `<0.05m` 记内点；`IR = 内点数 / num_corr_ir`（仅源像素 GT depth 有效 0<d<=6m 的匹配可计算，num_corr_ir>0 时计算，否则 IR=0）。
  - FMR：每对 `IR>=0.1` 记 1，否则 0；逐 scene 平均后跨 scene 等权宏平均。
- **RR（FreeReg raw/B）**：`num_corr_pnp` = 方法输出的有效 2D-3D 对应数（不应用图像 GT depth 掩码；仅要求像素在图像内、目标 3D 点有限非零）；`num_corr_pnp>=4` 时用 OpenCV `solvePnPRansac(objectPoints=target_xyz, imagePoints=source_uv, cameraMatrix=K, SOLVEPNP_P3P, iterationsCount=50000, reprojectionError=8.0px)` 估计 `T_est`（cloud→image）；在目标点云 `pcd_points=cloud_*.npy` 上计算 `RMSE=sqrt(mean_i ||T_gt p_i - T_est p_i||²)`；`RMSE<0.1m` 记 RR=1，否则 0；`num_corr_pnp<4` 或 PnP 无效记 0。逐 scene 平均后跨 scene 等权宏平均。
  - 修正：初始版本错误地把图像 GT depth 有效掩码也用于 PnP 输入（会删掉部分匹配并翻转部分 RR）；已按 Codex 评审修正为仅在 IR/FMR 使用 GT depth 掩码，PnP 使用全部方法有效对应；两数据集结果已重算。
- **RRE/RTE（FreeReg raw/B）**：对所有 pose-valid pair（`num_corr_pnp>=4` 且 PnP 返回有效 4×4，包含错误姿态，不只 RR 成功对）计算：`RRE=acos(clip(0.5*(trace(R_est^T R_gt)-1),-1,1))*180/pi`，`RTE=||t_gt - t_est||₂`。`num_corr_pnp<4` 或 PnP 无效的 pair 不参与 RRE/RTE 均值，只计入 bad_pose。逐 scene 求 mean 和 median，再跨 scene 等权宏平均。
- **bad_pose**：`RRE>=5°` 或 `RTE>=0.1m` 或 `num_corr_pnp<4` 或 PnP 无效的 pair 数。
- **TF_GLOBAL（无对应输出）**：按用户确认，IR/FMR 记 **N/A**（不用预测位姿投影/最近邻伪造对应内点）；RR/RRE/RTE 直接用预测位姿：`T_ours` 为 image→cloud，取 `T_est=inv(T_ours)`（cloud→image）；在目标点云 `pcd_points` 上按同一 RMSE<0.1m 计算 RR；RRE/RTE 对所有有效预测位姿计算（含错误姿态）；bad_pose 按 `RRE>=5° 或 RTE>=0.1m 或位姿无效` 统计。逐 scene 后宏平均。
- **FPS**：见结果表；特征提取为帧级预处理，匹配/求解阶段吞吐分别标注。

## 7Scenes test 结果（n=2629，7 场景宏平均）

| 方法 | IR | FMR | RR | RRE mean | RRE median | RTE mean | RTE median | bad_pose rate (total) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FreeReg raw | .2057 | .7652 | .3978 | 10.66° | 7.11° | .285 m | .199 m | .7722 (1839/2629) |
| FreeReg DA3+剪枝 B | **.4046** | **.8961** | **.5166** | **7.64°** | **5.28°** | **.217 m** | **.163 m** | **.7139 (1729/2629)** |
| TF_GLOBAL | N/A | N/A | .3130 | 8.71° | 5.35° | .241 m | .193 m | .8389 (2135/2629) |

补充：FreeReg raw 平均 `num_corr_pnp=205.38` / `num_corr_ir=184.00`；B 平均 `92.52` / `84.67`。

## ScanNet test 结果（n=551，31 场景宏平均）

| 方法 | IR | FMR | RR | RRE mean | RRE median | RTE mean | RTE median | bad_pose rate (total) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FreeReg raw | .2834 | .8681 | .5246 | 6.59° | 4.38° | .237 m | .173 m | .6390 (357/551) |
| FreeReg DA3+剪枝 B | **.5322** | **.9622** | **.6218** | **4.85°** | **3.47°** | **.182 m** | **.133 m** | **.5724 (330/551)** |
| TF_GLOBAL | N/A | N/A | .5781 | 6.10° | 3.19° | .168 m | .126 m | .5766 (321/551) |

补充：FreeReg raw 平均 `num_corr_pnp=226.30` / `num_corr_ir=210.28`；B 平均 `115.55` / `110.33`。

## FPS / 耗时（本机同环境，特征预处理不计入单对匹配/求解吞吐）

- 7Scenes：TF_GLOBAL 全量 40 并行 wall 1079.5s → **2.44 pair/s**；单对 mean 16.29s（串行 0.061 pair/s）。FreeReg 匹配阶段 4 分片瓶颈 wall 464.9s → 5.65 pair/s（特征提取得分片预处理，未与 TF_GLOBAL 同口径）。
- ScanNet：TF_GLOBAL 32 并行 wall 262.0s → **2.10 pair/s**；单对 mean 14.78s（串行 0.068 pair/s）。FreeReg 匹配阶段 4 分片瓶颈 wall 140.7s → 3.92 pair/s（特征预处理未计入）。

## 结论

1. 新版统一协议（IR 0.05m / PnP-RANSAC / RMSE<0.1m / 宏平均）下，**FreeReg DA3+剪枝 B 在两数据集均为最强**：7Scenes IR .4046/FMR .8961/RR .5166/RRE 7.64°/RTE .217m；ScanNet IR .5322/FMR .9622/RR .6218/RRE 4.85°/RTE .182m。
2. FreeReg raw 弱于 B，但 7Scenes 上 RR（.3978 vs .3130）高于 TF_GLOBAL；ScanNet 上 TF_GLOBAL RR .5781 高于 raw .5246、RTE .168 优于 raw .237 和 B .182 接近，但 RRE 6.10°/bad_pose .5766 仍逊于 B。
3. TF_GLOBAL 无对应输出，按用户确认 IR/FMR 不伪造（N/A）；RC/RRE/RTE 直接用预测位姿评估。
4. 评测协议实现中已修复 PnP 输入被 GT 深度掩码误过滤的问题；宏平均、坐标方向和 PnP 像素顺序已核对。

## 产物

- 统一评测：`experiments/freereg_coarsepose/eval_agreement_v2.py`
- 7Scenes：`output/freereg_coarsepose/7scenes/compare_7scenes_test_overlap50_agreement_v2.json`
- ScanNet：`output/freereg_coarsepose/manifests/scannet_test_matchable_overlap50.json`、`experiments/freereg_coarsepose/{build_scannet_2d3d_manifest.py,render_scannet_target_depth.py,zoe_scannet.py,extract_scannet_features.py,precompute_scannet_pca.py,run_scannet_freereg_match.py,merge_scannet_pps.py,build_scannet_structural_cache.py,run_scannet_thresholdfree.py}` → `output/freereg_coarsepose/scannet_2d3d/compare_scannet_test_overlap50_agreement_v2.json`
- 流程图：`idea-stage/figures/agreement_v2_eval_flow_20261217.png`
