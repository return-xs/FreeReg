# P0 相机链 / 深度证据契约审计（v2，2026-12-20；未启动方法实验）

> 用户顺序第 1 步：**先修证据与坐标契约：P0 相机链闭合、DA3 深度误差/尺度可辨识性、跨模态可观测证据定义与失败判据**。
> 本文件经 Codex `gpt-6-astra` max 评审（thread `01a291c2-dd5a-75f3-be0c-9d271a72f677`，ACCEPT WITH FIXES）修订。只读审计，不改数据/权重/既有全量结果，不重跑预测，不调参。
> 审计脚本：`experiments/freereg_swapview/p0_camera_contract_audit.py`；结果：`output/freereg_swapview/p0_camera_contract_audit_v2_20261220.json`（已含 507 图/251 图逐图记录）。

## 1. 状态结论（严格区分三层证据）

**接口契约层面（当前管线代码/缓存/评测调用）**：已统一并审计——7Scenes 源/目标统一按深度网格与 K585 处理（源评测 `color_*.png` 统计支持深度网格对齐解释，不是原 RGB 相机 525 的 `raw_color_*.png`）；ScanNet 源/目标统一采用 manifest 逐场景深度相机 K（5 组，与 DA3 jobs 逐图最大差 0）；DA3 输出统一作为米制 z-depth 在 640×480 网格；源→目标位姿方向 `T_s2t=inv(T_c2i)=inv(target_pose)@source_pose`，`T_c2i=inv(source_pose)@target_pose`；位姿/单位/投影约定与评测协议一致。

**样本一致性证据**：支持上述接口约定（见 §2）：
- 7Scenes 507 张唯一源图中，**503/507（99.21%）** 评测 `color_*.png` 与按 `generate_depth_proj.py` 约定（像素中心 0.5+i/0.5+j）将 `raw_color` 从 RGB 相机 525 重采样到深度网格 585 的结果比原位 raw 更接近；有效掩码内通道 MAE 中位 24.71→14.93 /255；4 个例外均为 heads/seq-01。
- 7Scenes 64 对均匀采样中 K585 在 **64/64** 对 GT depth→target cloud 最近邻优于 K525（中位 1.61cm vs 4.71cm）；但 target cloud 本身按 K585 构建，这是内部一致性检查，不能作为独立物理标定证明。
- DA3 与 GT depth：全 507/251 唯一图；7S/SN shape 全等；DA3/GT z 比中位 .984/1.008；z-depth 与 range-depth 假设在**同一 GT z 观测空间、同一最小二乘尺度拟合**下比较：7S medabs 残差 z 更小 462/507（91.1%）、RMSE 更小 493/507（97.2%）；SN 235/251（93.6%）两者均 z 更小（z 中位绝对残差 .044/.036m vs range .074/.069m；该残差是**离线用 GT 做每图尺度对齐后**得到，不是在线 DA3 噪声尺度）。
- 7S 32 对 pose 采样：`manifest T_gt == inv(target_pose)@source_pose` 最大差 6.8e-16；正交性残差 `max|R^T R−I|` c2i 最大 3.16e-4（原 pose 舍入）；SN 32 对 `manifest cloud_to_image == inv(source_pose)@target_pose` 最大差 0.0。

**上游生成/采样链（尚未完全确证）**：7Scenes 评测 `color_*.png` 的实际生成代码/重采样版本不在工作区；503/507 的统计支持不能单独证明实际生成过程、完整像素网格或 4 个例外；ScanNet `build_scannet.py` 的 `read_color_aligned` 是直接 resize，注释“同 FOV”不能替代 RGB 内参在采样变换下与 depth K 的严格关系与像素中心约定；位姿公式重算只证明实现一致，不独立证明上游物理坐标系归属。因此**不能宣称 P0 物理/生成链完全闭合**；当前没有已证实的契约错误要求重跑既有结果，但若后续补齐上游生成链或独立标定发现错误，必须重新评估全部既有结果，不能预先豁免。

**物理/数据残余限制**：7Scenes 评测 RGB 生成统计上支持使用传感器深度辅助重采样（若上游使用 sensor depth，则方法入口后不读 GT 与“整个输入生产不依赖深度”分别成立；论文不能宣称未经深度辅助预处理的原始 RGB 能力）；光度重采样残差中位 14.93/255；物理相机内参/畸变未独立验证；GT 非正交舍入存在但不是加性误差底；DA3 有单目深度误差/图间偏差；本地 DA3METRIC-LARGE 配置 `output_dim=1`（DPT 不产生 confidence），不能假定重新保存即可获得 depth_conf。

## 2. 数据集契约表

| 字段 | 7Scenes（当前评测/管线） | ScanNet（当前评测/管线） |
|---|---|---|
| 源彩色 | 评测 `color_*.png`（按深度网格处理，统计支持对齐解释，非原 RGB 525 的 `raw_color_*.png`；上游生成代码未在库内，统计支持 503/507） | `color_*.png` 由 `build_scannet.py::read_color_aligned` 将原 1296×968 彩色直接缩放到 640×480；源原始数据在 `/home/data/return/paper_exam/datasets/scannet_source` 可读，RGB/depth 内参缩放屏幕见 §2.3，仍非上游 resize 生成链的完整证明 |
| 源传感器深度（仅离线 GT） | `depth_*.png`，uint16 mm，z-depth，640×480 | `depth_*.png`，uint16 mm，z-depth，640×480（source `depth.gtd.png`） |
| 源相机 K_s | `fx=fy=585, cx=320, cy=240`（`config/7scenes.yaml`） | 每场景 `camera-intrinsics.txt`（551 对共 5 组不同 K） |
| 目标点云 Q | `UniCorrn/.../7scenes/build_cloud.py`：raw depth K=585 反投影 + pose→world + TSDF（voxel .025, trunc .030）+ keyframe 相机系；K_t=585 | `build_scannet.py`：单帧 depth 用该场景 K 反投影 + voxel .025 下采样；该帧相机系；K_t=manifest K |
| 位姿方向 | `source_pose/target_pose` camera→world；`T_c2i=inv(source_pose)@target_pose`（cloud→image）；`T_s2t=inv(T_c2i)`；manifest `T_gt=T_s2t` | `cloud_to_image=inv(source_pose)@target_pose`；`T_s2t=inv(cloud_to_image)` |
| 网格/投影 | 640×480；深度 z 反投影 x=(u-cx)/fx*z, y=(v-cy)/fy*z；投影 π(K x)；D1–D3/渲染/评测同一 K 与同一像素网格 | 同左；K 逐场景 |
| 单位/深度类型 | 米；z-depth（非 range）；depth PNG mm/1000 | 米；z-depth；depth PNG mm/1000 |
| DA3 输出/预处理 | `precompute_da3.py`：输入评测 `color` + K585；模型处理 378×504（两轴比例 .7875），`focal_processed=460.6875`，`z_m=raw*focal_processed/300`，bilinear resize 回 640×480；507 jobs 全用 color、K585 唯一、与 K7 diff 0；输出米制 z-depth | 251 jobs 全用 color、内参与 manifest 逐场景最大差 0；输出/公式同左 |
| DA3 与 GT 比例/类型（离线全唯一图） | ratio 中位 .984（5–95%: .858–1.135）；z 更小 medabs 91.1%、RMSE 97.2%；logcorr 中位 .967 | ratio 中位 1.008（.963–1.056）；z 更小 93.6%（medabs/RMSE 一致）；logcorr .984 |

**位姿/投影契约**：
- 给定 `T=T_s2t`（source→target）与目标点 `q_t`，目标点投到源图像必须写 **`π(K_s T^{-1} q_t)`**；源点变到目标 `T x_s`；避免方向歧义。
- GT 位姿正交残差为原 pose 舍入（7S 采样 max c2i orth 3.16e-4；SN ≤2e-6），评测按协议不修改原 GT；GT self-RRE 不是额外加性误差底。

## 3. DA3 深度误差/尺度可辨识性（修正后的形式化）

离线定义（GT 仅分析与未来离线评估用，不进推理）：`D_DA3(u)=s·D_true(u)+b+δ(u)`。

**先区分“正则选一个解”与“数据能辨识解”**：若 δ 的允许空间包含常数/尺度方向，则存在精确规范歧义
`s' = s+a, b'=b+c, δ' = δ - a D_true - c` 产生完全相同观测；低维/平滑/低秩/加正则**不自动消除**该歧义，只选择某个解。因此 S2-D 必须先规定：
1. δ 的基底/先验（低维、平滑、零均值等），哪些分量与 s、b 分离；
2. 规范条件/gauge（如约束 δ 与常数/尺度正交）与与位姿变量的联合秩/可辨识条件；
3. 何为数据辨识（观测约束）vs 先验正则选择；
4. 独立约束来源，禁止用待评估 T0 的残差生成锚点再自证。

**几何条件**：
- 单平面/近正视：在相应残差模型且缺少独立约束时，深度偏移、尺度与沿法向平移可互相补偿，单平面无法分辨；需非共面/多方向结构或独立跨模态几何约束（至少检查实际残差雅可比零空间，不是“有两个法向”口号）。
- 局部自由修正场会吸收位姿错误/非刚性畸变；需低维/刚性耦合/正则/规范。
- 深度不确定度与位姿联合估计必须检查秩；不能用放大噪声尺度掩盖错误位姿。
- 单目纯深度重建的全局缩放歧义 ≠ 一般带已知米制目标点/多非退化对应的 2D–3D 位姿估计的平移不可辨识；不能把前者直接套后者。
- “RGB、DA3、派生结构场”不是天然统计独立证据；用依赖 T 的几何残差作正常似然不是循环，**循环的问题是把同一拟合残差再当独立正确性证据**。

## 4. 跨模态可观测证据定义与分级（接口级）

- **源侧推理可见**：源 RGB/其梯度/边缘、`D_DA3`、由 D1–D3 得到的法向/平面/边缘/置信权重、局部平面拟合残差与噪声估计。注意 RGB 边缘可来自纹理/阴影/反光，深度边缘可来自深度跳变/轮廓/采样空洞，共享像素网格不等于共享特征语义，后续必须定义哪些事件类型可对应及极性处理。
- **目标侧推理可见**：Q、目标 D1–D3 连续结构场（无法向颜色纹理，只有几何）。
- **候选 T 依赖的跨模态证据**：候选 T 下源观测与目标渲染/结构场的一致性、软 2D–3D 对应（显式未匹配/遮挡质量）、重投影/射线几何（方向按 §2 公式）；**属于待估 T 的似然可以依赖 T，但不能把同一拟合残差再当独立正确性证明**。
- **仅离线 GT 证据**：GT depth/pose/T_gt/target 真值；只在离线审计/评估读取，不进入推理/选择/校准。

**P0 失败判据（后续任何方向必须校验）**：
1. 输入网格/内参/K/投影/深度类型/单位/位姿方向任一不符或混用 `raw_color`+K525 判失败；
2. 若声称 P0 全链闭合但无法给出上游生成/采样链证据，只能使用“接口契约统一 + 样本一致性支持”表述，否则判过度声明；
3. 未来深度校准/尺度修正若无可辨识规范/联合秩检查、单平面场景声称辨识、用错误 T0 自证、高自由度吸收位姿错误、靠放大噪声/覆盖困难观测改善分数，判失败；
4. 跨模态证据若跳过事件语义/极性定义、用相同残差自证、把 RGB/DA3/派生结构场当独立证据、或未匹配质量可被全部困难观测吸收，判失败；
5. 任何物理标定/上游生成残余被说成已解决判失败；若后续发现真实上游契约错误，既有结果必须重评，不得预先豁免。

## 5. 审计产物与上游文件指纹

- 脚本 `experiments/freereg_swapview/p0_camera_contract_audit.py`；结果 `output/freereg_swapview/p0_camera_contract_audit_v2_20261220.json`：包含 **507 张 7S 图逐图记录**（`color_grid.rows`）、**507/251 全唯一图 DA3 逐图记录**（`da3_contract.rows`）、64 对 GT depth→cloud 采样、32 对位姿采样、文件 sha256（7S `build_cloud.py`、`generate_depth_proj.py`、`config/7scenes.yaml`、`7scenes/da3_jobs.json`、SN `build_scannet.py`、`scannet_2d3d/da3_jobs.json`）。
- 采样约定披露：color warp 审计使用 `generate_depth_proj.py` 的像素中心 `u=0.5+i, v=0.5+j`；当前管线反投影/渲染用整数网格 `x=(u-cx)/fx*z`（0.5px 像素中心约定差异见结果 `sampling_convention_note`），本轮不宣称两者采样契约等价。
- ScanNet raw intrinsic screen：31 场景 raw RGB/depth 内参可读；13/31 按像素中心缩放后与 depth K 在 0.01px 内，18/31 有 ~2.39px fy/.123px center 差，记录于结果 `scannet.raw_intrinsic_screen`。
- 独立旁证：`/home/data/return/paper_exam/UniCorrn/refine-logs/i2p-pivot-20261125/INTRINSICS_AUDIT_RESULTS.md`（旧 33 对 32/33 重采样更近；其缩放/像素中心工程问题与本 P0 接口契约分列）。
- 既有 Anchor-D5 全量结果继续按当前接口契约有效；**不是因 P0 永久无需复核**：本审计未发现已证实错误，后续若补齐上游生成链/独立标定并证实错误，必须重评。
