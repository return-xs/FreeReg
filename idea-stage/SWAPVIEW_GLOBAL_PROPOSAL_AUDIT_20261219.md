# SwapView 全局提案：几何 / 原始 ID 契约审计（2026-12-19）

> 目的：在进入 D4/D5 无关全局提案前，先固定坐标、相机、原始点 ID 与评测契约。审计只读取 GT 位姿/深度/目标云做离线契约验证；不把 GT 用于推理、搜索或选择。无训练、无阈值分类、无 RoMa、无 FreeReg 分支/结构缓存（固定场由源 DA3 与原始目标云经共享 D1–D3 算子重算）。

## 审计脚本与产物

- 脚本：`experiments/freereg_swapview/audit_geometry_id.py`
- 结果：
  - 7Scenes named6：`output/freereg_swapview/audit_geometry_id_7s_named6.json`
  - 7Scenes 固定 ind56 的 12 对等距抽样：`output/freereg_swapview/audit_geometry_id_7s_ind12.json`
  - ScanNet 551 的前 12 对：`output/freereg_swapview/audit_geometry_id_sn12.json`
- 环境：官方 `return-freereg`（Python 3.8.5 / NumPy 1.23.1 / SciPy 1.9.1 / OpenCV 4.3.0）。

## 1. 位姿约定

- 协议：`T_gt_c2i = inv(source_pose) @ target_pose`（cloud→image）；`T_gt_s2t = inv(T_gt_c2i)`（source→target，作为 `T_ours` image→cloud 候选保存）。
- 7Scenes：manifest 的 `T_gt` 与 `T_gt_s2t` 最大差 ≤1.4e-15；ScanNet：`cloud_to_image` 与 `T_gt_c2i` 最大差 ≤2.7e-15。
- **源 GT 几何验证**（仅审计）：源 GT 深度用 K 反投影，经 `T_gt_s2t` 变换到目标坐标系后，对目标云做最近邻：
  - 7Scenes ind12 中位最近邻距离：K585 1.53cm，K525 4.24cm；每对 K585 都更优（12/12）。
  - 7Scenes named6：K585 6/6 更优（中位 1.65cm vs 4.09cm；`<5cm` 0.733 vs 0.573）。
  - ScanNet：manifest `intrinsics` 中位 1.63cm。
  - 错姿对照（恒等变换）中位 12–24cm。
  - 结论：**当前 K=585 约定在“源 GT 深度（depth 相机网格）→目标点云（target cloud 相机）”这一条链上内部一致；K525 在该链上不符合。** 这**不**关闭 RGB/DA3 相机内参与外参链的 P0：数据生成脚本区分 depth 相机 f=585、RGB 相机 f=525 及 depth→RGB 外参，DA3 预计算输出是 RGB 网格却使用了 K585；需要独立的 RGB 射线/外参核对。不能据 RR 选内参，也不宣称全链闭合。
- 位姿矩阵非严格正交：7Scenes manifest 位姿 det 误差中位 ~7e-5、最大 4.8e-4；以 GT 自身算 RRE 在 named6 为 .35–.92°、ind12 为 0–1.19°、SN12 0–.068°。它不是统一定值的加性误差层，也不是所有合法 SO(3) 估计的共同误差下界；**主评测保留原协议，另报正交性误差/诊断性 SO(3) 投影，不能混用**。审计 `T_s2t` 的独立对照应为 `inv(target_pose)@source_pose`（与 `inv(T_c2i)` 是代数恒等，只作代码路径核对；语义由 GT 深度→目标云最近邻几何验证）。

## 2. 源深度 / DA3 尺度

- 源 GT 深度有效率：7Scenes named6 0.868、ScanNet 0.785（前 12 对）。
- 源 DA3 全部有限；GT 共同有效像素上的 `DA3/GT` 深度比中位数：
  - 7Scenes named6：0.73–1.05（log 相关 .891–.985）；
  - 7Scenes ind12：0.90–1.16（log 相关 .765–.991）；
  - ScanNet 12：0.97–1.04（log 相关 .919–.991）。
- 结论：DA3 存在可见尺度偏差与场景依赖；任何依赖绝对米制深度的通道必须使用**尺度不变量（如相对深度的加权相关）**，并在固定场中显式披露。

## 3. 原始 target ID 保留契约（raw z-buffer，无填洞）

`render_raw_depth_ids` 与既有 `render_raw_depth` 使用完全相同的投影/offsets/r=2 z-buffer：

- 渲染深度与 `render_raw_depth` 最大绝对差：所有抽检对 **0.0**。
- 每个有深度像素的 winner ID 都是原目标云下标；**不存在 “winner_id=-1 但 depth>0” 像素**。
- 深度与 winner 原始点 z 最大差：named6 1.5e-7、ind12 1.2e-7、SN12 4.7e-7（float32 量化内）。winner 选择已在 2026-12-19 改为按 `(pixel,z,id)` lexsort 显式分组取唯一 winner，不再依赖重复高级索引赋值顺序；合成碰撞/同 z tie 回归通过（见 `correctness_global_proposal.json`）。
- 多候选 splat 冲突像素存在（缓存结构场构建统计一致），由确定性 z-buffer 规则保留最近/最小 ID 优胜者。
- 目标结构点（目标视角 raw render → D1–D3 coarse grid）的原始 ID 有效率：所有抽检对 **100%**。`X_raster_t`（coarse 像素反投影）与原始 `Q[pid_t]` 不同：c91d 中位 5.85mm、P95 10.97mm、max 13.54mm；9,766 个 coarse 点对应 8,784 个唯一原始 ID。**修正后的固定场投影使用原始 `Q[pid_t]`**，raster 仅保留为审计/诊断（见 `fixed_field_proposal.py`、`correctness_global_proposal.json`）。
- GT 下目标结构点投影到源视图：in-bounds 中位 0.77（named6）/0.90（ind12）/0.77（SN12）；在 DA3 稠密有效像素上落在源有效区域比例 100%（该统计本身几乎不提供遮挡一致性证据，仅作边界/有效性检查）。SN12 中 `pair_06ea704a…` 的 GT 对齐中位距离为 0.1683m（总体中位 .0163m），需单独解释，不能仅用总中位宣称所有 pair 正常。
- 结论：固定场投影所用几何与原始 target ID 契约一致；源→目标候选方向与 z-buffer 约定已核验。

## 4. 评测契约自检

- 以 `T_ours = T_gt_s2t`，`T_gt = T_gt_c2i` 调用 `eval_ours_pair`：
  - 所有抽检对 RR=1，`rmse_points` ≤5e-16；
  - RRE 等于上述非正交底噪（如 named6 .59°），bad_pose=False。
- 说明评测函数方向正确：候选须输出 source→target (image→cloud)，内部取 inverse 做 cloud→image。

## 5. 待评审/限制

- K=585 与 RGB 内参 525 的剩余 P0 链仍未完全闭合；不得据此调参或选内参。
- 源 DA3 的可见尺度误差限制了任何米制深度一致性通道；应优先尺度不变的相对结构。
- 当前所有 GT 使用仅为离线审计/评测；正式全局提案的候选生成不得读取 GT。


## 6. 2026-12-19 评审修订后的契约状态

- 固定场 proxy 已改为：原始目标坐标 `Q[pid_t]`、连续零延拓双线性 splat deposited support、masked normalized source 法向/深度插值、每通道自身线性支持门、normal directed mean dot（无 0.5 基线）、连续 front/facing、固定 log-depth variance damping `tau=0.1`、平滑法向正则 `NORMAL_EPS=0.01`、固定 `front_eps=0.05`。
- 已通过断言式正确性检查（`output/freereg_swapview/correctness_global_proposal.json`）：ID 冲突/同 z tie、masked 插值不被无效 NaN 稀释、边界 deposited mass 连续、法向抵消处连续、scalar=batch=0、原始坐标/ID 一致、GT 无 token 进入提案路径。
- 仍开放：RGB/DA3 相机链 P0；固定场 proxy ≠ `D3(render(TQ))`，ScanNet 551 的验证属于重渲染+重算 D3 的 SwapView 评分，不外推到本 proxy；遮挡只用连续 facing 近似，全云逐 pose z-buffer 未纳入 11.5k 预算。
