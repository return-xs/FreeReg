# Edge-Point Cross-Modal Correspondence Frontend（EdgePX，2026-12-16）

## 研究动机

上一轮 P0 把跨模态对应压在每个关键物体 mask 多边形顶点 + 目标深度角点的“角点描述子”上：源端 pytest 只留下约 9 个角点（6 个在视野内），test24 上 24/24 弃权；而实际源 mask 轮廓点在 GT 下有 61.7%（≤0.15m）/81.9%（≤0.25m）落在目标深度重建边附近。问题不是需要更多后处理/门控，而是**前端没有把关键结构边缘当成几何曲线来建立点级对应**：边上大量可用的点/像素被丢弃，角点本身在跨模态定义下又脆弱。用户要求下一步把前端重构成**边缘点/像素级跨模态对应**：源端在 SAM3 关键结构边缘采样点/像素并记录类型、局部方向、所属平面/物体、邻域结构；目标端在深度重建 C/P/平面边缘采样并记录同类属性；以边点/边段为单位构造跨模态几何描述子，利用类型/方向/尺度一致性产生少量可靠对应，用 3 点相似变换/RANSAC 直接解位姿；角点仅作辅助验证；保留已有独立观测验收门控防止错误位姿覆盖，先把“能产出正确对应和初始位姿”做出来，再谈 A/B/C 架构对比。研究问题不缩窄：仍为训练无关、不读 GT、不用 FreeReg 分支/特征/缓存的自建关键结构对应管线。

## 方法（`experiments/freereg_edgepx/`）

### 1. 边缘点/像素采样与属性（`edge_points.py`）
- **源端关键结构**：
  - SAM3 多实例选择沿用 `state_clean.select_instances`（同 prompt 多实例 NMS/同义去重，含 wall/floor/object）；
  - 从 DA3 度量深度（resize 到 640×480，缩放 Ks）运行与目标一致的深度平面重建+边提取（`extract_target_structure_edges`），得到源端 typed C/P/B 边（每条边有 3D p0/p1、单位切向 u、长度、类型、二面角、depth_jump、parent plane ids/normals）；在边上按 3D 弧长采样像素/3D 点（默认 step=0.06m，固定 seed 采样上限）；
  - **SAM3 关键结构边缘**：对每个选中 SAM3 mask 提取外轮廓并在轮廓像素上采样；用 mask 内 DA3 深度中值反投影 3D 点、邻域轮廓点反投影差分得 3D 切向；用 mask 内外深度跳变推断 B/连续类型，结合源端重建平面标签取两侧平面法向，记录所属 SAM3 prompt/instance；与 DA3 结构边点组成源点云（config `source_mode` 支持 `da3+sam3` / `da3` / `sam3` 消融，正式配置默认 `da3+sam3`）；
  - 每个源点记录：`x,u,type,dihedral,depth_jump,edge_id,edge_len,f,side_normals(≤3),pix_s(原1296×968像素),sam3_prompt,sam3_instance,key_structure,neighborhood`。
- **目标端**：只从 `raw_recon`（raw 深度 16×16 棋盘 50% 分块）重建的 base edges 采样（绝不使用 raw_holdout/GT）；记录同类属性：`x,u,type,dihedral,depth_jump,edge_id,edge_len,f,side_normals(≤3 from merge plane normals),pix_t(Kt 投影),neighborhood`；可选 `target_state='base'`（本轮只做初始位姿前端，不做 A/B/C 循环）。
- **邻域结构**：基于边端点图计算每个采样点到边端点的弧长位置 f、最近端点/junction 距离、端点连接的其他边数量与夹角；分类 `kind ∈ {mid, endpoint, corner, T}`（T: 度≥3；corner: 端点处 2 条非共线边）。SAM3 轮廓点额外记录二维/三维轮廓转角曲率。

### 2. 边点对几何描述子与候选对应（`pair_match.py`）
- 对有序边点对 (p,q)，令 d=|x_q-x_p|，e=(x_q-x_p)/d；对两侧平面法向组合 (n_p,n_q) 构造**旋转/尺度不变量**：
  `f=[w_d log d, |u_p·e|, |u_q·e|, |u_p·u_q|, n_p·e, n_q·e, n_p·n_q, |n_p·u_q|, |n_q·u_p|]`
  （w_d=1.5，其余 1；切向无向用绝对值，平面法向用重建的相机侧规范符号）；类型/dihedral/邻域作为候选过滤与打分属性；
- 在 280 源/280 目标 proposal 子集（固定 seed）上建目标有序点对×法向组合 bank（cKDTree）；源端采样 2200 个无序点对、双向序 × 最多2×2法向组合查询 top-K=50；
- 对每个返回的 target ordered pair 累加对应加权票 `vote[p→a] += 1/(rank+1)`（同样 q→b），得到稀疏边点对应候选（阈值/排序固定）。

### 3. 3 点相似变换 RANSAC 与精化（`pair_match.py`）
- 取 top-800 得票边点对应；按票权（vote^2 与均匀混合）采样 60k 三元对应组，批量 Umeyama 解 similarity（scale 限制 [0.8,1.25]，符合 DA3 与目标均为米制深度）；三点的快速评分：批量变换源点子集（每 4 点取 1）到目标 KDTree，统计 `dist<=0.16m & undirected tangent angle<=25° & type compatible`；
- 保留 top 候选去重并精化（最多 4 轮）：1-1 贪心匹配（按距离；`dist<=.15m, tangent<=25°, type compat`）→ 对匹配点 + ±λ·切向（λ=0.15）做加权 Umeyama similarity；输出最终 frozen 对应（xs,xt,pix_s,pix_t,u_s,u_t,type_s,type_t,edge_id_s,edge_id_t,neighborhood 等）、inlier 数、median_d、mean_dir_deg、scale；
- 角点只作辅助：邻域 `corner/T` 属性进入记录与精化加权（不改唯一入口）。

### 4. 独立验收门控与选择
- 复用 P0 冻结门控：`acceptance.py` 的 `evaluate_pose_observation` / `evaluate_gate(variant='full')`；witness 仅用 `raw_holdout` + 固定单侧 target skeleton + 源 mask object boundary 点（`source_boundary_points`），与 proposal 的 `raw_recon`、源结构、匹配完全独立；不读取 GT；
- 对精化后的最多 25 个多样性假设逐个计算 obs/gate；主报告 `accepted` = 通过门控的假设中 gate score 最高者；若全不通过则弃权（保留已有状态语义：拒绝/弃权不覆盖）；
- 同时报告诊断 `top_gate` = 所有假设中 gate score 最高者（即使未过阈值），用于衡量前端初始位姿/对应质量；不以诊断冒充门控接受；另外报告 `top_inl` 对照；若发现门控在未见场景将错误姿态判过，将如实报告并分析独立观测失效原因（不回调测试集阈值）。

## 实验设置、代号映射与评测
- 数据集：ScanNet `dev24`（6 场景×4 相邻帧对，开发/调参/阈值冻结）、`test24`（预注册 6 未见场景×4 gap5 帧对，最终报告）；同 manifest/哈希/raw 分块路径（`output/freereg_arch/manifests/`），不读 GT 参与推理；3DMatch/KITTI 本轮未适配，结果仅限 ScanNet。
- 评测（`eval_edgepx.py`，GT 仅离线）：
  - **IR**：输出对应（frozen edge-point matches）中，经 GT 相似/刚体变换后 3D 位置误差 ≤0.15m 的唯一物理对应比例（唯一键 = 量化 xs+xt）；**IN** = 每对真对应数均值；**FMR** = IR>0.05 的 pair 比例；另报 `IR_dir` = 位置正确且切向无向角残差≤15°比例；
  - **IR_gtd/IN_gtd/FMR_gtd**：官方像素 gtd 口径（source/target pixel 反投影 gtd，0.3m 阈值，无 +0.5 uv 偏移，唯一像素对）；
  - **RR**：全部 manifest pair 为分母，RRE<20° 且 RTE<0.5m（abstain/missing/error 计失败）；**RRE/RTE** non-abstain 均值/中位数；`strict_RR` (5°,0.2m) 诊断；identity baseline；
  - **FPS**：`24 / sum(pair_total_time_s)`，pair_total_time 在线包含输入加载+target base 提取+源结构/边点提取+匹配+RANSAC+精化+门控+观测计算；SAM3/DA3 深度离线预计算不计（与历史口径一致并明确标注）；
  - 报告主指标：accepted（门控；RR/IR/IN/FMR/RRE/RTE/FPS）与诊断 top_gate、top_inl；分场景/per-pair 表；另附耗时分解。
- 代号映射：
| 代号 | 含义 |
|---|---|
| `EDGEPX_MAIN` | 正式配置：`source_mode=da3+sam3`, 3-point RANSAC + refine, P0 frozen gate, max 25 hypotheses |
| `EDGEPX_DA3ONLY` | 源端仅 DA3 深度结构边点（对照，不含 SAM3 contour 点） |
| `EDGEPX_SAM3ONLY` | 源端仅 SAM3 mask 轮廓边点（对照） |
| `EDGEPX_2PT` | 用 2 点+切向 proposal 替代/补充 3 点 RANSAC（消融） |
| `EDGEPX_NOGATE_DIAG` | 诊断：不做阈值过滤、仅 top_gate/top_inl 展示前端能力（非正式提交） |
| `EDGEPX_NORMAL_GATE`（可选） | 若主门控发现 independent false positive，仅在 dev 上设计并冻结的独立法向/平面一致性加严消融；默认不启用 |
- 可视化：完成后挑一个工作 pair 生成 `idea-stage/figures/edgepx_pair_vis.png` 与 `idea-stage/edgepx_pair_vis.ipynb`：左侧源 RGB 平面 + 采样边点/对应点，右侧目标点云投影到深度相机平面，不同颜色线连接对应像素-点，并展示边缘类型/邻域属性/真/假对应/门控前后 pose。遵循 ipynb+plotly 约定；脚本保留。

## 需 Codex 评审的问题
1. 源端用 SAM3 mask 轮廓 + DA3 深度结构边（平面重建）是否偏离“SAM3 关键结构边缘”的研究意图？若偏离，如何在不牺牲可匹配性的前提下让 SAM3 边缘主导？
2. 边点对描述子/投票/3点 RANSAC/精化是否有几何退化或数据泄漏风险（例如尺度范围、法向符号、type compat、unique match 评分、FPS 计时口径）？
3. 评测口径（IR/IN/FMR、IR_gtd、RR/RRE/RTE、FPS）与消融是否足够公平、无泄漏？是否应把 accepted 与 top_gate 分开主/辅？
4. 若 P0 门控在未见集把错误姿态判过，应如何在不读取 GT、不回调测试集阈值的前提下加强独立观测（如独立平面法向/深度法向一致性）？

## Codex 设计评审后的落地修改（2026-12-16）
- 修复 `batch_similarity`：`R = V diag(1,1,det(VU^T)) U^T`（原探索实现误差 2.1m），合成测试残差 <1e-12；正式实现不导入任何 probe 脚本。
- 源端改为 SAM3 主导：`source_budget=500`，`sam3_budget=250` + `da3_budget=250`（按实例/边段确定性配额）；DA3 补边必须带 `sam3_rel ∈ {inside_instance, boundary_band, adjacent_plane}` 关联，去 `unassociated`；SAM3 轮廓点 3D 位置严格落在像素射线上（局部同侧 mask 内有效深度），切向来自同侧 3D 轮廓，类型统一为 B(jump>0.10)/C(dihedral>=25°且无跳变)/P；记录来源；消融配置同总点数/预算。
- 描述子法向项改为 abs()，消除法向符号与两侧交换歧义；缺失法向走零法向 block 路径；明确 log d 非尺度不变量，仅作度量深度先验，尺度由 RANSAC/精化显式求解（范围 0.8–1.25）。
- 投票：同 group 同一物理四元组只投一次；加绝对描述子距离阈值 max_feat_dist=0.80；3 点采样过滤源/目标索引互异、三角形面积、三边尺度比偏差<=0.20；quick_score 使用一对一 target 唯一命中；精化改为真实点估计尺度 + 独立无向方向 `1-(v^T R u)^2` 的 Procrustes 迭代（不再使用 ±切向伪点）；2 点+切向仅作消融。
- 门控：保留 G0 冻结观测门控 `evaluate_gate(variant='full', cv=None)`，显式叠加 edge support>=8 记为 `G0_obs_full+G_support8`；`accepted` 仅从通过者选，`top_gate/top_inl` 用独立字段诊断（top_gate 使用门控观测，非纯前端指标）；不回调测试集阈值，若需 G1 仅在 dev 设计与冻结并保留 G0 结果。
- 评测：GT 仅 evaluator 读取；IR 使用 GT 刚体变换；唯一物理键去重但不代替两侧唯一性（最终匹配本身 1-1）；主表全 manifest 分母；IR_dir（单条无向切向）与 P0 多条有向入射边口径不同，不宣称同口径提升；官方 gtd 指标另报有效深度覆盖率；FPS 为预计算输入下在线 FPS（含输入加载、target base、源结构提取、匹配、门控），另列耗时分解与离线 SAM3/DA3 预计算说明。
- 测试：`test_edgepx.py` 合成相似变换/法向翻号/点+方向精化/空云/共线/SAM3 射线测试全部通过。
- 局限/披露：test24 在 P0 之后已被用于方向反思，非完全盲测；当前无新未见场景确认集；dev 相邻帧 identity baseline 很强（RR=0.917），须同时报告 identity；计时 0.059 pairs/s 偏低。

## 最终冻结实现补充（2026-12-16，Codex 代码评审后）
- 第二轮 Codex 代码评审 blocking 修复：`_local_inside_depth` 显式 bool mask；缺失法向保留点并建立独立 base-geometry bank（全点对）+ full-normal bank（双端有法向），source 缺失法向只查 base；DA3 补边无关联时不回退，预算统一 `source_budget=500`（`sam3_budget=250`+`da3_budget=250`）且最终 cap；`NO_DIRREF` 退化为纯点 Umeyama 旋转更新；proposal budget 统一定义为 `proposal_budget=8000` 个 quick-score 变换（3pt/2pt/both 记录实际生成/评分/精化假设数）；worker spawn+maxtasksperchild=1 新进程、allowlist 输入（无 GT 字段）、异常捕获+partial sealed、manifest/input/code SHA-256 校验（evaluator 验证失败直接报错）。
- 其余修订：`sam3_rel` 由 `adjacent_plane` 改名 `near_boundary`（不虚称平面邻接）；特征权重统一为单个 `2.25*log d`；方向精化目标明确为最大化 Σ|v^T R u|（sign-aligned Procrustes），尺度/平移只用真实点；三角形检查增加相对面积/最小边；位姿去重含 scale；最终对应记录含 SAM3 来源/关联/邻域归因。
- 已知未解决/后续：G1 独立门控需 dev 设计冻结+新盲测；test24 非完全盲测；SAM3 轮廓拟合质量不足（dev top_gate DA3ONLY 优于 MAIN）。
