# EdgePX v2 结果与评审修复记录（2026-12-16）

## 研究动机（回应用户最新要求）
1. 不用 v1 目标 `raw_recon` 重建深度，直接使用每帧稠密深度图（`query/<frame>.dense.depth.png`，480×640 uint16 mm），空洞/无效像素定义为 `+inf` 并忽略；法向图用于结构折痕、二面角/侧法向、类型与描述子。
2. 关键结构点只在**结构变化处**采样（骨架端点/junction/RDP 有向转角 ≥35°/所有持续 B-C 类型切换；源端 SAM3 轮廓 `approxPolyDP(eps=10px)` 后仅保留有向转角 ≥45° 的顶点），平滑边中段不撒点（用户显示器下边缘例子）。
3. 双分支互助：在给定 seed 位姿下，R→T 将源结构点投影吸附到目标结构事件集，T→R 将目标点（含诱导点）投影回吸源结构事件集；闭环/类型/切向一致后稳健精化并更新采样状态，非退化 G0 提交。
4. 重新实验并重新绘图：新 notebook 逐阶段展示采样点 S#/T# 与图像侧↔点云侧对应、互助调整前后与新增事件。

## 实现与可视化产物
- 代码：`experiments/freereg_edgepx/{dense_points.py, mutual.py, configs_dense.py, run_edgepx_dense.py}`；评测 `eval_edgepx.py` 扩展输入哈希校验；测试 `test_edgepx.py` + `test_edgepx_v2.py`（15 passed）。
- 流程图：`idea-stage/figures/edgepx_v2_pipeline.png`（`draw_edgepx_v2_pipeline.py`）。
- 可视化：`idea-stage/edgepx_pair_vis_v2.ipynb`（19 cells，已执行，含稠密深度/法向、B/C 骨架、SAM3 轮廓转角保留/剔除、全部 S#/T# ID、初始/最终对应左右连线图、互助理双向投影箭头与 S+/T+ 新增事件、plotly 3D 对齐）；摘要图 `idea-stage/figures/edgepx_v2_pair_vis_summary.png`。选 pair `scene0642_02:28->29`（dev24，mutual 已提交且对应 GT 精度高：RRE 1.65°, RTE .043m, IR .973, IR_gtd .912）。
- 方案与代号表：`idea-stage/EDGEPX_V2_PLAN_20261216.md`；正式表：`output/freereg_edgepx/formal_v2/tables_edgepx_v2.md`；sealed/metrics 在 `output/freereg_edgepx/formal_v2/`。

## 正式结果（sealed，eval 哈希校验通过）
主表（accepted 为冻结 G0 门控+support≥8；top_gate/top_inl 为诊断；identity 同列）：

| split | selector | nPose | wrongAcc | IR | IN | FMR | IR_dir | IR_gtd | RR | RRE | RTE | FPS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dev24 | MAIN accepted | 9 | 0 | 0.277 | 10.21 | 0.292 | 0.249 | 0.318 | 0.375 | 5.26° | 0.131m | 0.138 |
| dev24 | MAIN top_gate | 24 | - | 0.638 | 20.38 | 0.750 | 0.535 | 0.746 | 0.875 | 19.95° | 0.274m | 0.138 |
| dev24 | MAIN top_inl | 24 | - | 0.598 | 20.17 | 0.750 | 0.509 | 0.769 | 0.875 | 16.03° | 0.335m | 0.138 |
| dev24 | identity | - | - | - | - | - | - | - | 0.917 | 9.86° | 0.204m | - |
| dev24 | NO_MUTUAL accepted | 9 | 0 | 0.277 | 9.50 | 0.292 | 0.250 | 0.318 | 0.375 | 5.18° | 0.131m | 0.154 |
| dev24 | NO_MUTUAL top_gate | 24 | - | 0.638 | 19.67 | 0.750 | 0.536 | 0.746 | 0.875 | 19.92° | 0.274m | 0.154 |
| dev24 | ONE_ROUND accepted | 9 | 0 | 0.277 | 10.17 | 0.292 | 0.249 | 0.318 | 0.375 | 5.25° | 0.131m | 0.139 |
| dev24 | DENSE_ONLY accepted | 7 | 0 | 0.246 | 8.71 | 0.292 | 0.220 | 0.262 | 0.292 | 3.84° | 0.153m | 0.138 |
| dev24 | DENSE_ONLY top_gate | 24 | - | 0.748 | 21.46 | 0.875 | 0.645 | 0.817 | 0.917 | 12.17° | 0.266m | 0.138 |
| test24 | MAIN accepted | 2 | 1 | 0.004 | 0.04 | 0.042 | 0.004 | 0.037 | 0.042 | 24.34° | 0.627m | 0.113 |
| test24 | MAIN top_gate | 24 | - | 0.044 | 1.12 | 0.083 | 0.029 | 0.073 | 0.083 | 93.18° | 1.602m | 0.113 |
| test24 | identity | - | - | - | - | - | - | - | 0.083 | 47.25° | 0.634m | - |

完整四配置 dev/test 表见 `output/freereg_edgepx/formal_v2/tables_edgepx_v2.md`。

### 结果解读（诚实）
- **dev24**：v2 稠密深度/法向+结构变化采样把 top_gate RR 提升到 0.875（24 对中 21 对 RRE<20°/RTE<.5m），top_gate IR .638、IR_gtd .746；accepted 9 对全部正确（wrongAcc=0），accepted RRE 5.26°/RTE .131m，accepted IR .277/IN 10.21。相对 v1（top_gate RR .750、IR .518）明显改善，但 accepted IR/RR 受 G0 门控与错误候选排除影响，且仍低于相邻帧 identity RR .917。
- **双分支互助**：dev24 14/24 对产生候选互助对；2 对在非退化 G0 规则下提交（`scene0642_02:28->29`, `scene0661_00:18->19`），新增结构事件 S+/T+ 被写入采样状态；NO_MUTUAL↔MAIN top_gate 指标相同，MAIN 多保留经过 T_new 重验一致的 anchor 对应（IN 9.50→10.21），accepted RR 不变、RRE 5.18→5.26° 略升，未证明互助带来整体位姿收益（多数候选因 G0 下降被拒绝是对的：离线 GT 诊断显示部分候选 RRE 变差）。
- **DENSE_ONLY 消融**：去掉源端 SAM3 轮廓角点后 dev top_gate RR .917/IR .748 优于 MAIN .875/.638；说明当前 SAM3 简化轮廓角点的跨视角稳定性仍弱于纯稠密结构事件，但它提供图像语义侧关键结构且被用户要求，保留在 MAIN；后续需要更好的跨模态轮廓点筛选/关联。
- **test24（gap5）**：严重失败。accepted 2 对中 1 对错误（G0 假阳性），RR .042 低于 identity .083；top_gate RR .083 与 identity 持平、RRE 93°–102° 表明 3 点描述子/RANSAC 在大视角差下几乎无法形成正确假设；且 test24 在 P0 后已使用过，不是完全盲测。当前方法只在相邻帧 dev 上有效，不能宣称解决 gap5 未见场景；下一步必须针对大基线（多尺度/局部区域匹配、结构段级描述子）而非调 G0 阈值。
- **速度**：FPS 约 0.11–0.15 pairs/s（并行 8 worker 在线口径，含输入加载/两侧稠密图法向边骨架/匹配/门控/互助；SAM3/DA3 离线不算）；主要耗时在两侧稠密法向+骨架（各 ~0.8–0.9s）与匹配（~1.65s），远低于实时要求，需要向量化/下采样/减少重复计算优化。

## Codex 设计评审（第一轮）与修复对照
评审文档/结论：研究动机合理，但 v1/v2 初版存在 blocking。已修复/处理：
1. **G0 holdout 独立性**：确认 `dense.depth.png` 由完整 raw 补全生成，raw_holdout 可能参与稠密生成；无法在不违背用户“用稠密深度”要求下恢复严格独立 holdout。已在 sealed `gate_caveat`、方法文档、流程图/notebook 与结果中明确披露；不再宣称独立 holdout，gate 仅作冻结验收选择器。
2. **源端输入协议**：先在源端尝试 DA3 深度导致匹配崩溃（dev top_gate RR 约 0；且分辨率/窗口不一致）；最终按用户“用稠密深度图”指示，源/目标均使用数据集提供的稠密深度图（640×480 Kd 网格，空洞=+inf），源 RGB+SAM3 提供关键结构轮廓；在 sealed/eval/docs 中披露该协议变化，所有消融共享同一协议。
3. **结构事件漏采**：修复 `_trace_chains` 闭环链（合成闭环得到 1 条 closed chain/4 角点）；`_type_changes` 枚举所有持续切换（测试 4 处）；转角公式去掉 abs 使用有向转角；新增 sharp normal win9/planarity .002 使理想 90° z=2+|x| 折痕产生 C 像素（测试通过）。
4. **空洞与真实 3D 点**：`D_geom` 使用未平滑有效稠密深度；`_pixel_ray_point` 严格要求像素有效，无效返回 None（测试空洞点无 3D、有效点坐标正确）；平滑深度仅用于法向。
5. **互助切向方向/覆盖**：新增 `tangent_angle_deg(R,u_s,u_t)` 正确比较 `R·u_source` vs `u_target`（30° 夹具测试通过）；新事件切向为 None 则跳过，不再把合法 z≈0 切向覆盖为 `[1,0,0]`。
6. **对称互助/闭环/状态**：R→T 与 T→R 独立提出候选；加入往返事件闭环验证、两侧 1-1 去重、真实子集稳健拟合（mutual + 重验 anchor）、提交后新事件合并进 cloud 进入下一轮；日志记录 candidate_T/correspondences/状态计数。
7. **拟合失败伪成功**：稳健拟合需至少一次有效更新、尺度合法、最终选中内点残差满足阈值，否则返回 `changed=False`（测试通过）。
8. **对应合并重验**：runner 对 mutual 和保留的 initial anchor 都在 T_new 下重新检查位置≤0.15m、无向方向≤25°、类型兼容，更新 dist/angle 并强制两侧 1-1；区分 `corr_origin=mutual/initial_kept`。
9. **DENSE_ONLY 泄漏 SAM3**：互助事件库对 DENSE_ONLY 不传 instances 并断言无 is_sam3 事件；StructureSide 接收 dense_cfg；消融配置统一。
10. **RGB↔深度像素转换**：改为标定内参射线映射 `K_rgb K_depth^-1`（非简单缩放）用于源稠密像素→RGB 像素输出/评测/可视化。
11. **哈希封存**：code_hashes 扩展到 dense_points 传递依赖（edge_depth_v2/depth_plane_target/baseline_fixes/eval_protocol/struct_match/eval_edgepx）；evaluator 校验 input_hashes（dev24 MAIN 216 项通过）；同一代码版本重跑全部 dev/test 配置。
12. **记录与图**：mutual 日志记录候选位姿、对应、状态计数；notebook 已生成并执行（19 cells，含采样点 ID/对应线/互助调整/文字披露）；n_new 区分 proposed/committed。

仍保留的局限：junction 多入射方向集合未显式建模（PCA 单一主方向）；G0 holdout 独立性只披露未根除；源/目标同用稠密深度输入协议需在正式论文口径中论证；test24 gap5 失败与 G0 假阳性；3D 三数据集（3DMatch/KITTI）未适配；FPS 低。
