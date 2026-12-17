# EdgePX-CoarsePose 结果（按用户确认的新流程，2026-12-16）

## 研究动机
用户纠正：图像侧不存在稠密深度，只有 DA3 预测深度；回到 `pipeline_flow.ipynb` 几何方法，但禁止 GT 位姿与人工标注，先做好自动对应与粗位姿；图像侧关键结构边缘采用此前子实验「GPT 关键结构边缘提示词 + SAM3 重绘：物体轮廓 B + wall/floor 区域边界 C 候选 + 角点 J」的方法；点云侧允许目标 dense 深度或 native/raw 稀疏点云，采用 pipeline_flow 原生结构方法。完成实验后按流程重绘 `idea-stage/pilots/pipeline_flow.ipynb`。

## 实现产物（`experiments/freereg_coarsepose/`，含复制自 `FreeReg/pipeline` 的 `pipeline/`）
- `prep_gpt_prompts.py`：对 dev24+test24 共 48 个源帧逐帧调用 GPT 视觉模型（`gpt-6-astra`，openai.sh 同款端点）问“图中能分割出什么关键结构边缘”，生成逐帧开放词表并缓存；48/48 ok，无 fallback。失败时不再写死旧词表（修复 Codex 评审）。
- `prep_sam3.py`：本地 SAM3 逐帧推理，按 IoU/包含率 >0.6 去重、面积≥200；缓存 `output/freereg_coarsepose/sam3/<scene>/<src>/`。
- `image_struct.py`：图像侧只用 RGB + DA3 预测深度；DA3 25px moment normals；SAM3 选中 mask 的外轮廓 B 候选、wall/floor 区域边界 C 候选、`approxPolyDP(eps=max(3px,0.025*perimeter))` 主顶点 J；DA3 法向/深度跳变/二面角验证类型（无几何证据归 P，不默认 B），严格有效 DA3 像素反投影 3D，轮廓局部 3D 切向/侧法向；输出 S# cloud + SAM3 边界 mask。
- `cloud_struct.py`：点云侧主配置用目标 dense 深度（空洞=+inf 忽略）；25px moment normals、归一化卷积逆深度 Canny B 边（双侧有效、骨架细化）、法向不连续 C 骨架、骨架端点/junction/格点采样、RANSAC 平面 + 双平面支撑 3D 交线采样；输出 T# cloud。
- `pair_match.py`：冻结描述子/3 点相似 RANSAC 匹配器；修复距离项 log(d) 重复乘 2.25 问题（权重只施加一次）。
- `run_coarsepose.py`：自动对应 + 无 GT 几何验证（forward DA3 dense sample→target dense depth；reverse target dense cloud→source DA3 depth；edge alignment 源 cloud→目标骨架 + 目标 cloud→SAM3 边界；覆盖/唯一像素/入画率阈值；val_score+0.001*support 排名；弃权）；冻结 G0 观测门控仅作诊断/CP_G0_SELECT 对照，且改用新 GPT+SAM3 masks 构造 witness；sealed code/input hashes 完整校验。
- `eval_coarsepose.py`：复用冻结离线评测协议（GT 仅离线；IR/IN/FMR/IR_dir/IR_gtd/RR/RRE/RTE/FPS）；要求 input_hash 键集精确且全部匹配、sealed pair 集与 manifest 一致。
- 测试 `test_coarsepose.py` 4 passed。
- 流程图/可视化：`idea-stage/figures/coarsepose_inference_flow.png`；重绘并执行 `idea-stage/pilots/pipeline_flow.ipynb`（15 cells，含 GPT 词表、SAM3 mask/轮廓/主顶点、DA3 深度/法向、点云骨架与平面交线、自动对应左右连线图、验证表、2D/plotly 3D 对齐、GT 仅离线诊断）；摘要图 `idea-stage/figures/coarsepose_pipeline_flow_summary.png`。正式表 `output/freereg_coarsepose/formal/tables_coarsepose.md`。

## 正式结果（sealed/eval 哈希校验通过）
| split | config/selector | nPose | wrongAcc | IR | IN | FMR | IR_dir | IR_gtd | RR | RRE | RTE | FPS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dev24 | CP_MAIN accepted | 11 | 0 | 0.244 | 4.75 | 0.458 | 0.140 | 0.314 | 0.458 | 5.98° | 0.258m | 0.122 |
| dev24 | CP_MAIN top_gate | 24 | - | 0.347 | 5.96 | 0.708 | 0.209 | 0.424 | 0.625 | 45.63° | 0.956m | 0.122 |
| dev24 | CP_G0_SELECT accepted | 5 | 0 | 0.093 | 1.50 | 0.208 | 0.049 | 0.130 | 0.208 | 5.56° | 0.227m | 0.122 |
| dev24 | identity | - | - | - | - | - | - | - | 0.917 | 9.86° | 0.204m | - |
| test24 | CP_MAIN accepted | 7 | 5 | 0.066 | 0.96 | 0.083 | 0.042 | 0.075 | 0.083 | 39.96° | 1.077m | 0.115 |
| test24 | CP_MAIN top_gate | 24 | - | 0.066 | 0.96 | 0.083 | 0.042 | 0.076 | 0.125 | 94.48° | 2.213m | 0.115 |
| test24 | CP_G0_SELECT accepted | 2 | 1 | 0.026 | 0.42 | 0.042 | 0.023 | 0.028 | 0.042 | 91.71° | 1.416m | 0.115 |
| test24 | identity | - | - | - | - | - | - | - | 0.083 | 47.25° | 0.634m | - |

### 解读（诚实）
- 新流程在 dev24 相邻帧上产出了可用的粗位姿与自动对应：accepted 11 对全部正确（wrongAcc=0），RR 0.458，RRE 5.98°，RTE 0.258m，IR 0.244，IN 4.75，IR_gtd 0.314；明显优于同前端仅用冻结 G0 选择的 `CP_G0_SELECT`（accepted 5 对、RR .208、IR .093），说明无 GT 几何验证（双向 dense depth consistency + 结构边对齐）是当前粗位姿选解的关键。
- top_gate 为所有假设中几何验证分最高者：dev RR .625/IR .347/IR_gtd .424，但均值 RRE 45.6°，说明仍有 180°/对称误配混入高分候选；accepted 通过阈值过滤掉这些，但召回从 15 对降到 11 对。
- test24 gap5 仍失败：accepted 7 对中 5 个误接受（RR .083 与 identity 持平），top_gate RR .125 但 RRE 94°；大基线未见场景下 3D 几何匹配/验证仍不可靠；test24 在 P0 之后已使用过，不是完全盲测。
- 点云侧 raw 稀疏深度（valid 仅 4–6%）与当前基于 dense 深度网格的骨架/法向算子不兼容（此前 `CP_RAW_CLOUD` 24 对中 21 对因 0 个目标结构点失败，已从正式配置移除）；用户允许 dense 或 raw，主配置使用目标 dense 深度；真正支持 raw 稀疏点云需要实现纯 3D kNN/平面原生的结构提取。
- FPS 约 0.12 pairs/s（8 worker 并行在线口径，含输入加载/图像侧 + 点云侧前端/匹配/40 假设几何验证/G0 诊断；GPT/SAM3/DA3 离线预计算不计）。

## Codex 代码评审（xhigh）与修复对照
评审结论：动机明确，未发现图像侧稠密深度/GT/人工标注进入主推理；指出 5 项问题，已处理：
1. **几何验收低覆盖误放行/支持权重过大**：增加 fwd/rev 入画率阈值（≥0.30/0.25）、唯一投影像素数阈值（≥80）与唯一比例记录；排名支持权重从 0.005*n_pairs 降为 0.001*n_pairs；保留弃权。仍未实现完整 z-buffer/自由空间冲突/候选聚类歧义检查（见局限）。
2. **封存哈希校验漏洞**：`eval_coarsepose.py` 改为强制精确 input_hash 键集（8 项：source_rgb/source_depth_da3/target_raw_depth/dense_tgt/rgb_calib/dpt_calib/sam3_key_masks/sam3_key_meta）且逐项校验，检查 sealed pair 集完整唯一；runner/evaluator 代码哈希补全 dense_points.py/self_pose.py 等执行依赖；所有正式结果在同一冻结代码哈希下重跑。
3. **法向丢失 + 距离项重复加权**：修复 `sample_normals_side` 在采到 1–2 个法向时返回空数组的 bug；pair_match 中 log(d) 权重只乘一次（去掉 feature 里重复 2.25）；`_classify` 无深度跳变/无折痕统一归 P。
4. **法向/空洞退化**：点云侧逆深度改用归一化卷积 + 双侧有效掩码、B 边骨架细化后再做 crossing number、闭运算后重新限制有效域、平面交线分别检查两平面支撑；kNN-14 原生 cldn/自动盒状角点/辅助 PnP 尚未完全落地（局限）。
5. **输入协议旁路/raw 模式**：GPT 预处理失败不再写固定词表；G0 witness 改用新的逐帧 GPT+SAM3 masks/meta（并修正 kept detections index）；raw 模式从正式配置移除并如实披露其失败原因；未读取旧 `output/freereg_arch/source_masks` 参与选解（旧缓存仅遗留 data_io 加载但不再用于 witness/匹配，需后续清理 data_io 依赖）。

## 剩余局限
1. 仍存在 180°/对称平面误配；高分候选聚类去重/歧义弃权、z-buffer 自由空间冲突验证未实现。
2. test24 gap5 失败且 accepted 有假阳性；未见大基线场景不可用。
3. 点云侧当前是 dense 深度网格上的法向不连续 + RANSAC 平面交线实现，不是纯 sparse/native kNN-14 + 自动盒角点 + PnP 路径；raw 稀疏深度输入尚不支持正式运行。
4. 源/目标匹配和验证耗时约 8s/pair（并行后 FPS ~0.12），尚未优化到实时；GPT/SAM3/DA3 为离线预处理缓存。
5. dev24 仍为相邻帧（identity RR .917），accepted RR .458 仍低于 identity；目前只完成粗位姿阶段，未做后续精化和 A/B/C 循环。
