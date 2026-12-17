# EdgePX v2：稠密深度+法向图+结构变化关键点+双分支互助调整（2026-12-16）

## 研究动机

用户明确指出 EdgePX v1 的三个核心问题：（1）v1 用目标 `raw_recon`（16×16 棋盘 50% 稀疏深度）重建的深度图根本不准确，应直接使用每帧稠密深度图（`data/scannet/<scene>/query/<frame>.dense.depth.png`，480×640 uint16 mm），空洞不做补全，直接定义为 `+inf`；并且之前讨论过的法向图有帮助，必须真正用于边/关键点提取与属性；（2）关键结构点采样不能在边上均匀撒点——例如显示器下边缘是一段平滑边缘，不能在这一段上采出多个关键结构点，必须只在结构变化处采样（角点、端点、T 型交点、边类型切换处、SAM3 轮廓简化后的转角顶点）；（3）双分支互助优化关键结构边缘的本意，是当两侧都各自采样对了关键结构，但采样位置不一致时，通过给定当前位姿的双向投影/回吸来调整采样位置；因此互助必须是真正在对齐/新增结构变化点，而不是把已经一致的对应简单取子集或丢弃。

因此 v2 的研究目标不变（不缩窄）：训练无关、推理不读 GT、不用 FreeReg 分支/特征/缓存，从稠密深度/法向的**结构变化关键点**建立跨模态点对应与初始相似位姿，再由双分支互助调整修正采样差异，最后仍用独立冻结 G0 门控接受/弃权并报告 IR/IN/FMR/RR/RRE/RTE/FPS。v2 同时需要新绘图，明确展示采样了哪些关键结构点（源端与目标端 ID），以及哪些图像侧点与哪些点云侧点建立了对应（含互助调整前后）。

## 数据与几何约定

- 源端与目标端均使用稠密深度图 `dense.depth.png`，uint16 毫米；无效/空洞像素深度置 `+inf`，有效掩码同时保留；推理不使用 v1 的 `raw_recon` 重建深度。两条稠密深度使用同一深度相机内参 `Kd = dpt_intrinsic`（fx=fy=577.870605, cx=319.5, cy=239.5）。源端 RGB/SAM3 masks 为 1296×968，源稠密深度为 640×480；源端 mask 用最近邻 resize 到 640×480，源稠密像素投影到 3D 后到全分辨率评估/可视化时按 `(1296/640, 968/480)` 缩放。
- 法向图：对有效稠密深度做归一化高斯平滑（sigma=1.5，空洞/无效不参与归一化），用 `moment_normals_valid(win=25)` 计算逐像素法向，定向使其朝向相机（`n·X<0`），再做高斯平滑（sigma=1.5）。法向图用于：（a）法向折痕 C 边；（b）B/C 边两侧法向与二面角；（c）关键点类型/边属性；（d）描述子法向项。
- 稠密结构边图：
  - B（遮挡/深度不连续）边：在逆深度图上做 Canny（low=0.05, high=0.10）；
  - C（法向折痕）边：`normal_crease_map`（角度阈值 35°，planarity_max=0.012，max_dz=0.06，step=4）清理后叠加；
  - 合并骨架剪枝，去除 `< min_comp_px=35` 的连通域、`< min_chain_px=18` 的碎链；
  - 沿骨架追踪链，用于结构变化检测。
- **结构变化关键点采样（不是均匀边上采样）**：
  - 骨架链端点（endpoint）、交叉点/T 型交点（crossing number，junction/T）、RDP 折线简化后的转角（`rdp_eps_px=6`，转角 ≥ `corner_deg=35°`）、B/C 类型切换点（type-change）；
  - 源端额外对每个选中 SAM3 mask 外轮廓做 `approxPolyDP(eps=10 px)`，只保留转角 ≥ `sam3_min_turn_deg=45°` 的顶点（平滑显示器下边缘中段不产生采样点）；与源稠密结构变化点合并并按 6px 去重；预算内分别限制 `source_sam3_max=90`、`source_dense_max=90`；
  - 目标端仅从目标稠密深度/法向的结构变化采样（`target_max=120`）；
  - 每个关键点记录：`uv`（稠密像素）、3D `X`（稠密深度反投影）、单位切向 `U`、类型 `T ∈ {B,C,P}`、两侧法向/二面角、邻域 `KIND`、边 ID、源端 SAM3 prompt/instance/rel 等；目标稠密点云在深度相机平面投影；源端点云展示在 RGB 平面（图像侧），目标端点云展示在深度相机平面（点云侧）。
- **双分支互助调整（`mutual.py`）**：
  - 给定初始位姿 T（seed = accepted if exists else top_gate）：
    - R→T 分支：把源端关键结构点投影到目标稠密深度平面，在 9px 半径内吸附到最近的类型兼容的**目标结构事件**（未截断的 endpoints/junctions/RDP corners/type changes universe；若落在已有采样点 1.5px 内复用原属性，否则作为新增 event 点并重算切向/法向/类型/深度）；
    - T→R 分支：把目标端原始点 + R→T 诱导点投影回源平面，在 9px 内吸附到最近的类型兼容的**源结构事件**（稠密结构事件 + SAM3 轮廓角点）；
    - 保留双向一致的 mutual pairs（类型兼容、切向无向残差 ≤30°），用吸附后的真实 3D 点+无向切向重新拟合相似变换得到候选 T_new；
    - 非退化提交：候选必须通过冻结独立 G0 门控且 gate score 不低于当前状态（容差 1e-9）；若失败回退保留初始位姿/对应；最终评估对应保留未被互助替换的初始一致对应，避免互助取子集导致指标人为下降；
    - 记录每轮 `n_r2t,n_t2r,n_mutual,n_new_src,n_new_tgt,scale,prev/new gate score,commit`，对应记录含 `s_label/t_label`（原采样点 S#/T#，新增结构事件 S+/T+）与吸附距离、方向残差。
- 其余匹配/门控/评测沿用 v1 冻结实现：`pair_match.py` 点对描述子 + base/full 法向 bank + 3 点相似 RANSAC（proposal budget 12000）+ 1-1 精化；独立 G0 观测门控（raw_holdout 50% + 固定目标 base skeleton + 源 mask object boundary 点 + DA3 深度）与 edge support ≥8；`eval_edgepx.py` 离线 GT 评测 IR/IN/FMR/IR_dir/IR_gtd/IN_gtd/FMR_gtd/RR/RRE/RTE/FPS，并验证 manifest/input/code 哈希。

## 文件与实验

- 代码目录：`experiments/freereg_edgepx/`
  - `dense_points.py`：稠密深度读取（空洞→+inf）、稠密法向图、稠密 B/C 结构边图、结构变化关键点采样、SAM3 轮廓转角采样、`collect_event_locations` 未截断结构事件集；
  - `mutual.py`：`StructureSide(use_events=True)` 结构事件吸附、双分支多轮互助优化、标签/调整记录；
  - `configs_dense.py`：v2 配置与消融；
  - `run_edgepx_dense.py`：spawn 隔离 worker（allowlist 无 GT 字段）、哈希校验、门控/互助/选择/输出；
  - `eval_edgepx.py`：原冻结评测。
- 流程图：`idea-stage/figures/edgepx_v2_pipeline.png`（由 `draw_edgepx_v2_pipeline.py` 生成）。
- 可视化：将生成 `idea-stage/edgepx_pair_vis_v2.ipynb`（按 `idea-stage/pilots/pipeline_flow.ipynb` 分阶段展示）：
  1. 稠密深度图（标注空洞=+inf 占比）+ 稠密法向图（源/目标）；
  2. 稠密 B/C 结构边与结构变化采样结果：源端 RGB 平面上标注所有 S# 点、目标点云投影到深度相机平面标注所有 T# 点，并放大展示平滑显示器下边缘只有结构转角点；
  3. 初版匹配对应：左 RGB 图像平面 ↔ 右目标点云深度相机平面，彩色连线连接对应 S#↔T#，附表给类型/来源/几何残差/真伪；
  4. 双分支互助调整前后：展示 R→T/T→R 吸附移动、新增 S+/T+ 结构事件、mutual pairs 与合并保留对应、候选位姿与 G0 门控分数/提交决定；
  5. 最终 accepted/top_gate 位姿与对应、指标汇总；3D 点云用 `plotly.graph_objects as go`。

### 代号映射
| 代号 | 含义 |
|---|---|
| `EDGEPX2_MAIN` | v2 主配置：稠密深度（空洞+inf）+法向+结构变化采样（SAM3 轮廓转角+稠密事件），双分支互助 rounds=2，冻结 G0 门控 |
| `EDGEPX2_NO_MUTUAL` | 消融：同稠密前端/匹配/门控，互助 rounds=0 |
| `EDGEPX2_ONE_ROUND` | 消融：互助 rounds=1 |
| `EDGEPX2_DENSE_ONLY` | 消融：源端只用稠密结构变化点（不含 SAM3 轮廓转角点） |

### 数据集与评测
- `dev24`（6 场景×4 相邻帧对）开发/消融；`test24`（6 未见场景×4 gap5 帧对）报告；test24 在 P0 之后已使用过，非完全盲测需披露；仅 ScanNet。
- 指标与 v1 相同且分开报告 accepted 与 top_gate/top_inl 诊断；identity baseline 同表；FPS 为在线 pair 时间口径，另列耗时分解。

## 需 Codex 评审的问题
1. 稠密深度空洞置 +inf、只用法向/结构变化采样是否忠实解决用户指出的问题？“仅结构变化处采样（角点/端点/T/类型切换/SAM3 简化转角≥45°）”是否会漏掉跨模态关键结构（例如平滑但语义重要的边）？如何在不回退到均匀采样的情况下验证？
2. 双分支互助：用稠密结构事件集（未截断）做吸附，是否会把采样点“滑”到错误的事件（例如平滑边上相邻角点）？9px 半径、类型兼容、切向≤30°、非退化门控规则是否合理？新增 S+/T+ 结构事件应如何验证其物理正确性（不能只看门控）？
3. 初始 seed 选择（accepted if exists else top_gate）+ 互助非退化提交 + 合并未被替换的初始对应，是否存在选择偏差/评测不公平/把互助收益混入口径的问题？应如何消融和报告才诚实？
4. 是否存在数据泄漏、哈希/隔离破坏、代码 bug（尤其事件吸附向量化/属性、标签、评测对应合并、top_gate/top_inl 口径）？

## 最终实现口径与 Codex 评审修复（2026-12-16）
- 输入协议最终版：源/目标均使用数据集提供稠密深度图（640×480，K=Kd，空洞=+inf，严格不得借邻域深度）；源端 RGB+SAM3 提供关键结构轮廓与语义，源稠密像素→RGB 像素用标定内参射线映射（非简单缩放）。目标稠密深度文件是数据集补全产物，raw_holdout 可能与补全输入重叠；冻结 G0 仅作为固定验收选择器，独立性局限在 sealed `gate_caveat`、结果文档、流程图与 notebook 中披露。流程图 `edgepx_v2_pipeline.png` 中“NO reconstructed depth”应为“使用数据集提供的稠密深度图（非 v1 raw_recon 重建）；空洞=+inf”；源端改为提供稠密深度协议而非 DA3（实际代码以 sealed `source_protocol` 为准）。
- 修复：闭环链/多类型切换/有向转角/sharp crease 检测（`test_edgepx_v2.py`）；严格空洞几何；对称 R→T+T→R 候选+往返闭环+两侧 1-1+稳健内点拟合（含重验 anchor）+状态推进；切向约定 `R·u_s vs u_t`；拟合失败拒绝；最终对应在 T_new 下重验合并；DENSE_ONLY 排除 SAM3；哈希封存扩展+evaluator 输入哈希校验；notebook 记录采样点/对应/互助调整。
- 正式结果与 12 项评审修复对照见 `idea-stage/EDGEPX_V2_RESULTS_20261216.md`；正式表见 `output/freereg_edgepx/formal_v2/tables_edgepx_v2.md`；可视化 `idea-stage/edgepx_pair_vis_v2.ipynb`（pair `scene0642_02:28->29`）。
