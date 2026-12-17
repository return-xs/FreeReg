# Target 深度图优先关键结构边提取：两层平面重建 + B/C 边 + 交点 J（2026-12-15）

## 研究动机

1. **用户回退要求**：target 侧必须检测出图中很明显的**木桌**、**椅背**边界；此前 dense depth 点云 + SNAP（文本/plane-seed 点提示 + NMS + raw 验证）仍然碎片化，漏掉椅背/木桌，却把一块地面圈成 mask。用户指示：“如果点云实在太稀疏，不好看，那还是从深度图入手吧”。
2. **根因诊断**：
   - target raw sparse depth 只有 3.7% 有效像素（11,312 / 307,200），且前景区域 raw 有效点里约 77% 是 far ghost returns（例如木桌表面像素 raw≈2.4 m，真值≈1.1 m）；
   - 上游 `dense.depth.png` 由 `fill_in_fast` 仅对 invalid 像素做近邻填充，不会修复 raw valid 的 ghost 点，导致木桌/椅背内部出现远深度条纹/空洞（`output/freereg_biedge/target_dense_gtd_raw_compare.png`）；SNAP 在碎片点云上自然失败。
3. **真实瓶颈**：不是分割模型不够强，而是输入的 dense 深度前景被 ghost 点污染。需要在**深度图层面**先用 raw 稀疏点重建干净的 piecewise-planar depth，再做结构边提取。

## 方法流程

流程图：`idea-stage/figures/depth_plane_target_pipeline.png`（脚本 `idea-stage/figures/draw_depth_plane_target_pipeline.py`）

实际推理流程（training-free，无 GT，无 target RGB，仅 raw depth + depth 相机内参 K）：
1. **局部深度包络检测 near 点**：对每个 raw 有效点取 25 px 邻域（向量化 kNN, kmax=256，掩蔽超出半径者）深度中位数/75 分位；满足 `z < q75 - 0.25 m` 且 `z < 0.8 * median` 标为 near 候选。
2. **两层 RANSAC 平面**：
   - 近层：near 点 sequential RANSAC；冗余平面拒绝（弱平面 ≥75% inlier 像素落在更强近层平面 2D hull 内、两平面预测深度差 <20cm、且其 hull 面积 ≥ 强平面 15% 才删；不再用会确定性删除小物体的全局 support-fraction 阈值）；
   - near 点归属：ray-plane depth residual ≤ 0.035 m；仅对一个平面在容差内的点作为 unique core；ambiguous 点只能在**满足自身 depth residual 容差**的候选平面中选 2D 最近 core；迭代 2 次重拟合；
   - 背景层：所有未被保留下来的近层平面拥有的 raw 点（含被拒/未归属 near 点）纳入背景 RANSAC 平面；被丢弃点获得第二次解释机会。
3. **平面深度重建**：
   - 近层：同平面 inlier 2D 聚类 + 凸包 mask，同平面多组件共享同一 label；像素覆盖按候选平面 ray-plane 深度取最近 z，且只在 `near_z < bg_z` 时覆盖背景（near 只是局部统计类，不无条件覆盖背景）；
   - 背景层：各平面 inlier 距离变换 Voronoi；候选掩蔽后从 `Zsel` 取值，无合法候选时 `D=0, L=-1`；
   - 输出 `D_rec`、label `L`、平面法向/offset、layer map、每平面 raw inlier pixel IDs（带 `view_ns` 命名空间）。
4. **标签融合 + 结构边**：
   - 相邻标签合并：仅同 layer、法向夹角 <10°、边界处两平面预测深度差 <6 cm；
   - `extract_edges_v2(D_rec, K, L, N)` 计算 B/C/P 边（wrapper 故意传 `raw_valid=all-False`，避免数值接近被误标成 observed_raw）；
   - 几何有效性校验：相邻支撑像素 (≤2px) 深度跳变不超过 `max(0.25, 0.20*z_med)`；3D 端点重投影到图像后与支撑像素距离 ≤ `2 + 0.05*fx/z_med` px（不枚取固定三维边长上界，沿视线方向的合法边不会被误删）；
   - 最终边集合确定后**重新构建角点 J**，只保留引用最终 edge_ids、degree≥2 的角点；允许 B-B 轮廓角点（要求 3D 交点深度与两条 B 边端点深度范围一致）。

## 代号映射表

| 代号 | 含义 |
|---|---|
| raw / near / ghost | 原始稀疏深度 / 局部包络判定的近处真前景点候选 / 前景区域中错误远深度点 |
| core / ambiguous | 仅落在一个近层平面 depth residual 容差内的点 / 同时落入多个平面的交叠点（仅在兼容平面中按 2D 最近 core 归属） |
| D_rec | 平面重建后的 target 深度图（float32, m） |
| L_raw / L_merged | 融合前后平面标签（背景 id 0..nb-1，近层 id nb..） |
| layer_map | 像素原始支撑层：1=近层平面 inlier，2=背景平面 inlier，0=无 raw inlier |
| B / C / P / J | 深度跳变/遮挡边 / 深度连续折痕边 / 平面内弱边 / 边交点或骨架 junction 角点 |
| geometry_origin | 固定 `plane_reconstruction`（由生成流程决定，不因数值接近改变） |
| raw_agreement_frac | 边支撑像素中 raw valid 且 \|D_rec-raw\|≤0.15m 的比例 |
| parent_plane_ids / plane_key | 边支撑像素对应的最终融合平面 label / 带 view_ns 的平面 key |
| boundary_origin | 固定 `reconstructed_label_boundary` |
| raw_plane_support_frac / raw_verified | 边支撑像素 3px 内存在父平面 raw inlier 的比例 / ≥0.25 |

## pair1 结果（scene0578_01, source 9 → target 10）

- raw valid：11,312 / 307,200 = **3.7%**；near 点 1,132。
- 近层平面 2 个：
  - table: `n=[0.01,0.97,0.25], d=0.627, cnt=500, zmed=1.16`，components mask 12,909 + 669 px；
  - chair back: `n=[0.01,0,1.00], d=1.428, cnt=338, zmed=1.44`，mask 29,832 px。
- 背景平面 9 个；标签融合 11→8（4 组合并）。
- 离线诊断（方法不读取 gtd）：`D_rec` vs `gtd` median 0.020 m，`<=0.10 m` 比例 **91.6%**（bottom 86.7%）；上游 dense bottom 仅 ~36-55% 且前景有远深度条纹。
- 边：**111 条**（B 38 / C 56 / P 17），角点 **47**，几何过滤 3 条。
  - 木桌：左后沿 B 0.380 m (x24-190, y370-373)、中段 B 0.344 m (x188-337, y366-370)、右侧边 B 0.341 m (x519-608, y374-471)；
  - 椅背：顶部/两侧/底部 B 轮廓完整；显示器、桌面、白板下沿等也有 B/C/P 边；
  - 背景墙面/桌面边缘有较多 C/P 小边（背景平面标签碎片化导致，见局限）。
- provenance：全部边 `provenance=completed_upstream`、`geometry_origin=plane_reconstruction`；39/111 边 `raw_verified=True`、61 边有 raw 父平面 inlier 3px 内支撑（不存在 observed_raw 误标）。
- 耗时（单次）：reconstruct 0.88s + merge 0.07s + extract 0.67s + post 0.15s ≈ **1.78 s/pair**（pair1 单样本；near 邻域统计已向量化到 0.02s）。
- 图：
  - 主结果：`idea-stage/figures/depth_plane_target_edges.png`
  - 深度重建对比：`idea-stage/figures/depth_plane_reconstruction_compare.png`
  - 与 source SAM3 合并图：`idea-stage/figures/key_structure_edges_result_v2.png`
  - Notebook：`idea-stage/depth_plane_target_result.ipynb`（已执行）
  - 数据：`output/freereg_biedge/depth_plane_target_pair1/{target_depth_plane_arrays.npz,target_depth_plane_result.json}`

## 附带 bug 修复（`experiments/freereg_biedge/edge_depth_v2.py`）

1. `_split_path_at_turns`：改为 **RDP 折线近似**（epsilon=1.5px；闭环在距起点最远点拆成两段）：直线（任意斜率/栅格相位/反向遍历）保持 1 段，圆弧按偏差切分；当前合成测试斜率 0/0.1/0.3/0.7/1.0 与反向均为 1 段，圆环覆盖 100%。
2. `_ordered_paths`：4 邻域优先（避免 8 邻域对角捷径跳过拐角像素）；endpoint 优先后再从未访问像素启动；修复闭环/附着环漏像素。
3. 重复边抑制：要求同类型、方向差<10°、横向距离<5cm 且投影重叠 >80%*min(len)，不再误删相邻共线分段或相距 8cm 的平行真实边。
4. 角点生成允许 B-B 轮廓角点（3D 交点深度与两条边端点深度范围一致）；wrapper 在几何过滤后重建角点，保证 edge_ids 引用一致。

回归：
- 新增 counterexample 单测 `experiments/freereg_biedge/test_depth_plane_target.py`（6 项全部 PASS：直线分段、闭环覆盖、ambiguous 不越权归属、7 个小平面保留、沿视线斜边保留/混合层剔除、B-B 矩形 4 角点）。
- 重跑 `idea-stage/biedge_repair_before_after.ipynb` 通过：synthetic parallel-plane/B geometry/flat label/circle/crease/lossless ID 断言均过；source NEW 180 边（B79/C75/P26），target NEW 120 边（B54/C52/P14），dev3 sparse verified 134/401 (33.4%)、refined 127（此前 42/158=26.6%；配对集略有变化）。

## Codex 评审（gpt-6-astra max）与处理

评审肯定研究动机，但指出多个正确性 blocker。本轮已修：
- **P0 provenance**：wrapper 不再把 raw_valid/raw_depth 传入 extractor（全 False），避免 \|D_rec-raw\|≤0.15 被标 observed_raw；新增 geometry_origin / raw_agreement_frac / parent_plane_ids / plane_raw_px_ids(view_ns) / boundary_origin / raw_plane_support_frac / raw_verified。
- **P1 直线分段**：RDP 替换累积转角；加入斜率/反向/闭环测试。
- **P1 ambiguous 归属**：仅兼容平面参与最近 core 选择（`dmat` 对 within=False 设 inf），并加 residual 不变量测试。
- **P1 小物体误删**：删除全局 15% 阈值，改为冗余近层平面判据；被拒/未归属 near 点纳入背景拟合；7 个 100 点平面测试全保留。
- **P1 遮挡与背景 bug**：near 只在 `near_z < bg_z` 时覆盖；背景从 `Zsel` 取值，无合法候选置 0/-1；near/bg 覆盖带 conflict 统计。
- **P1 几何过滤**：删除 `4*span*z/fx`，改为相邻像素深度跳变检查 + 按深度尺度放宽的重投影一致性检查；沿视线斜边测试通过。
- **P1 角点一致性**：几何过滤/预算后重建角点并校验 edge_ids/degree；允许 B-B 角点并检查深度一致。
- **性能**：向量化 near 邻域统计（0.636s→0.02s）；完整 stage_times 记录（总 1.78s，包括 merge/post）。

仍未完全解决（诚实记录）：
- 尺度/输入契约：0.2-8m 深度范围与像素/米阈值仍硬编码，未做分辨率+K 同步变化稳定性与 KITTI 远距离测试。
- 凸包/Voronoi 可见性：U 形支持的孔洞仍会被凸包填满，最近支持点不严格等价可见表面；当前 100% 覆盖率不是正确性目标，后续应加有限可见区域/不确定性。
- 重复边抑制仍以距离/重叠启发式，未基于边界身份+祖先链。
- 背景平面标签碎片化导致较多 C/P 小边（图 panel d 白板下方/桌面边缘）。
- 新路线（raw→重建→边）尚未在 dev/test 多 pair 上做结构指标与下游 IR/IN/FMR/RR/RRE/RTE/FPS 定量评测；当前仅 pair1 可视化 + 单测/反例。
- 2s/pair 只是 target 阶段，全流程 FPS 未达实时目标。
