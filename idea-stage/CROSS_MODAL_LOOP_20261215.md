# 双向跨模态结构边相互优化 v1（pair1 条件模式，2026-12-15）

## 研究动机

用户反馈 target 侧深度图路线仍有“杂线太多、重建深度不准确”，并明确建议：如果深度单侧难以解决，就进入**两条跨模态结构边提取分支相互优化**的环节；甚至可能主要需要优化深度图侧。本轮据此启动 P1 分支耦合 v1：

- 源侧已有可用的 RGB 结构观测：GPT 关键结构边缘词表 + SAM3 局部开放词表分割（table/chair/monitor/desk/whiteboard/wall/floor/bottle masks）。
- 目标侧已有 raw sparse depth → 两层平面重建深度与 B/C/P 边，但背景平面标签碎片化导致 wall/whiteboard 区域出现大量 C/P 杂线，部分边界受凸包/Voronoi 影响。
- 条件模式（E2）下使用训练-free A 臂粗位姿 H（来自缓存 FreeReg 对应 + weighted RANSAC + hierarchical PnP 精化；方法不用 GT；GT 只离线评估）进行跨视角投影，验证两分支是否能互补：T→S 用 target 几何复验/定位 source 边；R→T 用 source 先验带 + target 原始观测优化 depth/edge，并剔除杂线。

## 实际推理流程

流程图：`idea-stage/figures/cross_modal_loop_pipeline.png`（脚本 `idea-stage/figures/draw_cross_modal_loop_pipeline.py`）

符号映射：

| 代号 | 含义 |
|---|---|
| H / T | source→target 刚体变换（A臂粗位姿，4x4），条件模式给定，不用 GT |
| src_label_t / Zsrc_t | source masks/DA3 深度反投影经 H 投影到 target 视角的 z-buffer 语义 label 图和深度图 |
| src_boundary_t | 各 source 物体 mask 单独投影到 target 后的轮廓并集（形态学闭运算+去孔） |
| r_loc | Branch T→S 在 source RGB 上沿梯度 ±2px 对 SAM3 轮廓的亚像素定位残差（原始 RGB 新增证据） |
| target_supported_frac | source 物体轮廓投影到 target 后邻域内存在 target 深度跳变/label 边界的比例（target 原始几何验证） |
| both_supported / target_only / source_only | 合并边的原始证据来源分类（source 先验带支持 / 仅 target 原始观测 / 仅 source 观测） |
| completed | 仅由 source 先验提出、target 观测支撑不足的候选（不计独立支撑） |

流程（固定 ≤2 轮交替，无训练）：
1. **H 与 source prior 渲染**：A 臂粗位姿 H；将 source DA3 深度反投影经 H 投影到 target（640×480）z-buffer；用 SAM3 每 prompt 最佳 mask 渲染 source 语义 label 图 `src_label_t`、每个物体独立 mask 与轮廓 `src_boundary_t`；统计覆盖率、table/chair 投影与 target 重建区域 IoU。
2. **Branch T→S（target→source）**：将 target 重建深度/边投影到 source RGB 视角，验证 SAM3 轮廓：① 在 source RGB 上用 Sobel 梯度沿法向 ±2px 记录定位残差 `r_loc`；② 检查每个 source 物体轮廓投影到 target 后，target 重建深度/label 边界邻域是否有原始几何支撑（`target_supported_frac`）；③ 无 target 支撑的 source 物体边标记 unsupported 并从下一轮 R→T source 先验中移除（例如只在 source 可见/被视角裁掉的物体）。输出 verified source edges + ancestry。
3. **Branch R→T（source→target 深度/边优化）**：
   - 深度侧：保留近层 raw 平面重建（table/chair）；背景改用上游 dense depth（背景区较准确、近层区域被近平面替换）以消除背景平面碎片；同时用 source 先验边界做背景标签合并判据（同层、法向<15°、边界深度差<12cm、且该 boundary 不被 source 投影边界支持才合并）。
   - 边侧：对 target 重建边计算 `src_boundary_dist`（edge fit 像素到 source 先验边界距离）：B 边主要按 target 观测保留；C/P 杂线要求 source 先验带支持（边缘像素中位距 ≤ band 或 boundary frac 足够）或强 target raw 支撑/长度，否则被视为背景碎片杂线剔除；在过滤后的最终边集上重建角点 J，并记录双向 provenance。
4. **Round 2 复验**：用更新后的 target 几何/边边界再跑 T→S 更新 source verified 集合，再跑 R→T 更新 target 边与角点（固定 ≤2 轮）。
5. **评测与可视化**：before/after target 边叠加 target RGB/depth；source verified edges 叠加 source RGB；投影 source 边界与 target 骨架叠加；打印每类边数量、source 支持率、背景标签数、stage 时间；离线只读 gtd 打印诊断误差（方法不读）。

## 实验计划/判据（本轮先 pair1 条件模式，仅机制验证）

- 目标侧杂线：C/P 数量下降，且木桌/椅背/显示器 B 边保留；source 支持率提升。
- 深度侧：D_final 与 gtd 的 <=5cm/<=10cm 比例不下降（离线诊断）；背景标签碎片减少。
- Branch T→S：target 不支持的 source 物体被如实标 unsupported（不强行保留），support 的物体保留，记录 r_loc。
- 不得把 pair1 条件模式结果当论文主结果；后续需在 dev/test 多 pair 上做结构指标与位姿/IR/IN/FMR/RR/RRE/RTE/FPS 定量，及替换 H 为假设集/无初值全局路径。

## 失败模式与回退

- 粗位姿 H 误差（2–6° / 平移）会使投影带错位：需要带宽自适应/多假设；本轮 H 实测与 GT 差约 4.8°/0.14m，投影 table 精度 0.99、chair 0.88，但边缘仍可能偏移数像素，因此只用先验做门控/过滤，不直接覆盖 target 原始观测深度。
- 视角差异导致的物体不可见（bottle 等）：T→S 复验触发 unsupported，避免 R→T 幻觉补全。
- 背景采用上游 dense depth：仍需保留 `completed_upstream` provenance，不能报 observed_raw；前景近层继续来自 raw 平面重建。
- 若 2 轮后 target 杂线/深度仍无明显改善，则记录失败并停当前机制，不扩规模和论文主结果不采用。

---

## v1.1 实际运行结果与 Codex 评审修复（pair1，条件模式 H=A臂粗位姿，无 GT 进入方法）

### Codex 评审主要 blocker 及处理
1. **自证/反馈回路与验收缺失**：T→S 验证改用当前 target 深度同时检查 skeleton 附近支持与深度一致性，输出独立状态字段（geometry_supported / geometry_supported_depth_conflict / depth_consistent_no_boundary / not_visible_in_target / unsupported）；循环顺序改为同一轮内 verify→更新 prior→用同一 prior 过滤边，不再出现 prior 与边不同轮；source 全部不可用时不再恢复旧 prior。仍缺严格 A/B/C 空间块留出（待多 pair 协议实现）。
2. **内参/坐标不一致**：`get_A_arm_pose` 改用场景 `Ks/Kt`，并用 target depth+`tu` 重建对应 3D 点（`scene_Ks+Kt+target_depth_rebuilt_3D`），不再混用缓存 K 与旧 tx；Pose 相对 GT 离线诊断旋转误差 4.76°→3.90°（仅诊断）。
3. **渲染问题**：语义 label 渲染改为高分优先只填未占像素（修复低分覆盖高分）；物体 mask 只填小孔（≤80px）保留大遮挡/缺口，不再无条件 `fill_holes`；per-object mask 仍来自共享全场景 z-buffer owner（target 新遮挡物仍可能缺失，已记录局限）。
4. **source-aware 合并传递性漏洞**：改为组件级 protected boundary 约束 + 合并后平面 residual 重拟合校验；pair1 合并 11→9（merged_pairs=2，受保护边界 (2,4) 不再被 0-2/0-4 间接绕过），并记录每条 pair 的 protected/merged_rms。
5. **法向不同步**：背景替换后按 `D_final` 重新拟合所有平面法向/offset；pair1 实测最大法向变化 **28.46°**（证实原实现用旧法向做边类型有偏）。
6. **target-only 分支失效 bug**：过滤前恢复 `raw_plane_support_frac` / `raw_verified`（基于父平面 raw inlier pixel IDs 3px 内支持）；现在保留边中 49 条有 raw 平面支持、47 条 raw_verified；支持分类 47 both_supported + 7 target_only + 1 source_only。
7. **T→S 深度使用 & r_loc**：加入 `depth_agree_frac`（source 投影深度 vs target D_final，容差 max(0.12,0.08z)）；whiteboard 状态为 `depth_consistent_no_boundary`（深度一致但 target 深度无可分辨边界），不作为 target geometry verified，也不作为独立 target 投票；bottle `not_visible_in_target`；r_loc 改为沿 SDF 法向 ±3px 线性插值灰度导数峰 + 抛物线亚像素细分，输出 mean/std/valid_frac（仍为近似残差，未更新坐标）。
8. **性能/重复计算**：缓存 source 反投影与轮廓法向/梯度、缓存 source boundary；`extract_edges_v2` 增加 `compute_corners=False` 跳过废弃内部角点；A 臂求解单独计时 0.33s（不混入方法总耗时）。

### Branch T→S 验证结果（v1.1）

| prompt | status | visible_frac | target_supported_frac(8px) | depth_agree_frac | verified | prior_active | r_loc mean±std(px) | r_loc valid |
|---|---|---:|---:|---:|---|---|---:|---:|
| table | geometry_supported | 0.482 | 0.345 | 0.578 | ✓ | ✓ | 2.18±0.90 | 0.77 |
| chair | geometry_supported_depth_conflict | 1.000 | 0.354 | 0.436 | ✓ | ✓ | 0.96±0.90 | 0.81 |
| computer desk | geometry_supported | 0.926 | 0.538 | 0.717 | ✓ | ✓ | 1.45±1.43 | 0.88 |
| monitor | geometry_supported | 1.000 | 0.685 | 0.987 | ✓ | ✓ | 1.42±1.66 | 0.85 |
| whiteboard | depth_consistent_no_boundary | 0.974 | 0.000 | 1.000 | ✗ | ✓(source-only) | 1.88±1.92 | 0.85 |
| water bottle | not_visible_in_target | 0.000 | 0.000 | 0.000 | ✗ | ✗ | 1.34±1.38 | 0.91 |
| wall | not_visible_in_target | 0.044 | 0.651 | 1.000 | ✗ | ✗ | 1.51±1.58 | 0.52 |
| floor | depth_consistent_no_boundary | 0.148 | 0.000 | 0.995 | ✗ | (KEY外) | 1.80±0.62 | 0.51 |

- verified/prior_active KEY objects = table/chair/computer desk/monitor；whiteboard 以 source-only 先验保留但明确 `verified=False`；bottle 剔除。
- chair 的 depth_conflict 主要来自 chair 竖条缝隙处 source DA3 与 target 实心平面差异；按 Codex 建议用状态显式记录，而非把冲突当几何支持。

### Branch R→T 结果与消融（诚实归因）

| 配置 | target 边数 | 分类型 | 角点 J | D vs gtd（离线诊断） |
|---|---:|---|---:|---|
| B0 单侧 target baseline（raw 两层平面 + 原 merge） | 111 | B38/C56/P17 | 47 | med .020, <=5cm .852, <=10cm .925, p95 .266, p99 1.311 |
| B1 仅固定背景替换（无 source prior） | 75 | B22/C44/P9 | — | med .018, <=5cm .880, <=10cm .932, p95 .234, p99 1.302 |
| B2 B1 + source-aware merge（不过滤） | 92 | — | — | 与 B1 相同（source merge 不改变深度值） |
| B3 完整 cross-modal v1.1（source 筛边 + J 重建） | **55** | **B23/C24/P8** | **23** | 与 B1 相同 |

- **重要诚实结论（回答 Codex blocker 1）**：本 v1.1 的深度数值变化（B0→B1：<=5cm .852→.880）**全部来自固定背景替换（近层 raw 平面 + 背景 dense）**，不依赖 source prior；`D_final == D_b1`（离线核对一致）。source 先验目前真正改变的是 **target 边过滤/保留率与标签合并判据**（B0 111 → B3 55；其中 B0→B1 的 111→75 来自 hybrid 深度/merge，再由 source 过滤 92→55），并未实现 source 驱动的深度数值修改；后续迭代需让 source 提出深度面/边界修改并通过独立 target 观测验收。
- 合并：11→9（merged_pairs=2，记录 merged_rms≈0.015；受保护边界 (2,4) 保持未合并）。
- 双向支持：47 both_supported、7 target_only、1 source_only；raw ancestry: 49 边 raw_plane_support>0、47 raw_verified。
- 耗时（v1.1）：pose 0.33s（单独）；loop round1 .95s + round2 .99s + 渲染/收尾 = **3.65s/pair**（条件模式边阶段，不含 DA3/SAM3/上游补全/前端，非全流程 FPS）。

### 仍未解决（诚实记录）
- 深度更新仍非 source-dependent；要形成真正相互优化，需要 source 修改 target 平面/边界候选后用未参与修改的 target 原始观测（空间块留出）验收。
- 未实现 A/B/C 空间块留出；H 由全 raw 生成的缓存对应得到，严格留出需在 dense completion/特征/pose 之前做。
- 尺度未知/分辨率与 K 同步变化未统一（目前显式米制 0.2–8m 等）；KITTI 等远距离场景未验证。
- T→S 仍是 prompt/mask 级验证（Codex 指出应按边段而非整 mask）；whiteboard 这类 source-only 边界只作为假设保留。
- r_loc 还未更新输出坐标/协方差，只是近似轮廓法向梯度偏移。
- 所有阈值（band=8px、C/P frac 0.4、source_support_max 0.25 等）目前 pair1 设定，未做多 pair 预注册消融/自适应带宽（Σ 传播）。
- 全流程 FPS 未达标；未接最终对应/位姿求解与 IR/IN/FMR/RR/RRE/RTE 评测。

---

## 追加（2026-12-16）：去掉 FreeReg 分支，改为自建架构

用户要求“不用 FreeReg 分支，要一条我们自己搭建的架构”。已将跨模态 loop 的位姿来源从缓存 FreeReg 对应/A 臂 PnP 替换为自建结构匹配模块：
- 新增 `experiments/freereg_biedge/self_pose.py`：source SAM3 多边形 3D 角点（DA3 深度反投影）+ target 深度平面重建角点 → 自建 `global_scale_pose` 多峰尺度 + RANSAC/Umeyama 相似假设 T=sR x+t。
- `cross_modal_loop.py` 删除 `get_A_arm_pose` 与 FreeReg 缓存/模块依赖；投影函数支持相似变换。
- pair1 自建首位假设 s≈0.989，inlier=11；离线诊断（仅 GT 评测）RRE≈5.95°、RTE≈0.20m、pose 求解≈4.95s；跨模态最终 76 边/35 角点（B20/C33/P23），B2 无过滤 144 边；深度变化仍仅来自 B1 固定背景替换。
- 详见 `idea-stage/SELF_ARCHITECTURE_20261216.md` 与 `idea-stage/figures/self_architecture_pipeline.png`。
