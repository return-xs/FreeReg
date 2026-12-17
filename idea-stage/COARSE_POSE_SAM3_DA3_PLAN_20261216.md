# 修订版粗位姿流程（图像侧 SAM3 + DA3；点云侧 pipeline_flow 原生方法；纯推理无 GT/无人工标注）

## 研究动机
用户明确纠正：图像侧不存在稠密深度图，只有 DA3 预测深度；停止此前的“图像侧也用稠密深度”路线。回到 `idea-stage/pilots/pipeline_flow.ipynb` 的几何方法，但去掉其中的 GT 位姿投影与人工标注/oracle 节点，改用直接推理。图像侧关键结构边缘采用 `idea-stage/figures/sam3_keyedges_pair1_target.png` 对应的 SAM3 关键结构提示词方法；点云侧采用 pipeline_flow 的原生点云结构提取方法。本阶段只做“结构提取 → 自动匹配 → 粗位姿求解与验证”，不做后续精化/多轮循环，暂不跑实验。

## 输入协议（严格区分）
- 图像侧：RGB（1296×968）+ **DA3 预测深度** + 图像内参 `K_img`（不得读取 `dense.depth.png`、`raw_recon`、GT 位姿、人工标注）。
- 点云侧：目标帧原生点云/稀疏深度，**或**目标帧 dense 深度图（两条可选输入均允许；若用 dense 深度，空洞定义为 +inf 并在几何/结构中忽略），配 `K_cloud`；原生相机平面恒等投影 `T=I`（不得用 GT 位姿投影点云）。
- 输出粗位姿 `T: cloud/目标相机坐标系 → image/DA3 相机坐标系`（按项目统一坐标约定）；GT 仅在离线评测中使用。

## 流程

### ① 图像侧：SAM3 关键结构边缘（按 sam3_keyedges_pair1_target.png 方法）
1. **GPT 视觉判断补充开放词表**：调用 `/home/data/return/paper_exam/llm.py` + `/home/data/return/paper_exam/openai.sh` 的视觉模型（此前用 `gpt-6-astra`）对当前 RGB 问“图中有哪些关键结构边缘”，生成场景相关的开放提示词表（如 `table, wall, whiteboard, chair, computer desk, monitor, floor, water bottle`；不用细碎部件词）。这就是此前子实验「GPT“关键结构边缘”提示词+SAM3重绘：物体轮廓B+wall/floor区域边界C候选+角点J」的流程，不能写死提示词。
2. SAM3 多实例推理（用上述 GPT 返回的提示词表）→ 按 mask IoU/包含率 >0.6 去重、过滤小碎片/小面积 mask。
3. 物体类 mask 外轮廓 → 图像侧 B（遮挡/轮廓）边候选；wall/floor 区域 mask 边界 → C（折棱/墙面交线）候选。
4. 用图像侧 DA3 深度/法向（25px 局部法向、二面角、深度跳变、平面性/平面标签）对候选分类/验证：
   - 有深度跳变 → B；深度连续且两侧法向夹角明显 → C；平坦语义边界 → P/弱候选。
5. mask 轮廓 `approxPolyDP(eps=max(3 px, 0.025×周长))` 主顶点 → 候选角点 J（不人工点选；平滑直边中段不强行设角点）。
6. 有效 DA3 深度像素反投影给图像侧结构点/角点赋 3D；记录 prompt/instance/object-region、类型 B/C/P、切向/入射方向集合、两侧 DA3 法向、二面角、深度跳变、内角、邻域（端点/角点/T 交点）、支撑 mask 分数；DA3 深度无效处该点不生成 3D。
7. 不手画边、不读取目标深度或稠密深度。

### ② 点云侧：pipeline_flow.ipynb 原生点云结构（去掉 GT/人工标注）
0. 点云侧输入可选：(a) 目标帧原生点云/稀疏深度；或 (b) 目标帧 dense 深度图（无效/空洞=+inf，反投影成点云并忽略无效像素）。两种都不得用 GT 位姿投影。
1. 原生相机平面成图：`u=fx X/Z+cx, v=fy Y/Z+cy`（恒等投影，无 GT）。
2. 点云法向不连续 `cldn`：kNN（k=14）PCA 每点法向，邻域半球对齐后最大夹角 >40° 作为折棱候选。
3. 3D 平面交线 `cldp`：原生点云 RANSAC 平面（`max_planes=8, thr=0.02m, min_inl=400`），枚举法向夹角 >25° 的平面对，求交线；仅保留两平面共同支撑的连续段（点到交线 <6cm、到两平面 <3cm、相邻支撑点间隙 ≤10cm、段长/支撑阈值）；输出 3D 交线段。
4. 局部平面边界/面片 `cld2`：局部平面拟合/面片分割给边/角点提供平面归属与 B/C/P 支撑。
5. 关键结构角点/盒状结构（pipeline_flow 的 E65 原型算子）：自动平面分割/连通域检测物体候选 ROI（替换原 notebook 人工 ROI）；房间重力基；RANSAC 取最高水平顶面 → 顶面点 `minAreaRect`/rim 精修矩形 → 4 顶角 + 底平面投影 4 底角（可选锥度先验）；记录 3D 角点、面片法向/边长/邻接方向/支撑度。
6. 不使用 `N0.ann_cloud()/ann_image()`、人工元素标注或 GT 渲染投影；原 notebook 中 `[oracle]` 对照不进入推理。

### ③ 自动跨模态匹配（无人工元素标签）
1. 以“结构点/边段/面片/角点”为单位，构造跨模态几何属性：
   - 类型兼容（B/C/P 及置信度）、两侧法向/二面角关系、局部深度跳变/遮挡关系；
   - 切向/入射边方向集合、邻域拓扑（corner/endpoint/T）、边段长度比与方向；
   - 成对结构关系：角点内角、入射边夹角、结构间距离/尺度一致性（DA3 与点云均为米制，尺度约束接近 1）；
   - 所属 mask/region/面片语义仅作为弱兼容先验，不作为唯一身份。
2. 生成少量高置信候选对应（边点/角点/边段 ↔ 点云侧点/角点/交线/面片），避免依赖人工节点或唯一角点入口。

### ④ 粗位姿求解与验证
1. 两条等价候选路径：
   - 3 点相似/刚体 RANSAC：图像侧 DA3 3D 结构点 ↔ 点云侧 3D 对应 → Umeyama(s,R,t)，限制 `s` 接近米制范围，三角形状/尺度一致性检查；
   - 角点 PnP RANSAC：图像侧可见角点 2D ↔ 点云侧 3D 角点，自动匹配枚举/随机采样少量对应，`cv2.solvePnPRansac`，角点仅作辅助/验证入口之一。
2. 几何验证与选解（无 GT）：
   - 投影/重投影一致性、点云结构点投到图像侧与 SAM3 边/角点距离、法向/方向一致性、有效内点数与覆盖度、最小结构数/退化检查；
   - 多候选去重；若支持不足或出现歧义 → 明确弃权，不强行输出。
3. 本阶段仅输出粗位姿及自动匹配对应；后续精化/A-B-C 循环/独立门控按用户确认后再接入（保留已有独立观测验收门控，但不以其替代“产出正确对应与粗位姿”）。

## 明确禁止
- 图像侧稠密深度 `dense.depth.png`、`raw_recon` 重建深度；
- GT 位姿/GT 渲染/GT 投影调参或挑解；
- 人工标注节点/人工 ROI/人工选角点（含 pipeline_flow 的 oracle 部分）；
- 用 GT 或人工标注作为匹配身份。

## 用户最新确认（2026-12-16）
- 点云侧允许使用目标帧 dense 深度图，也允许使用目标帧原生点云/稀疏深度。
- 图像侧提示词表必须由 GPT 视觉模型（`llm.py` + `openai.sh`）对当前图像重新做视觉判断（“图中有哪些关键结构边缘”）生成开放词表，再喂给 SAM3；不得写死前一次的词表。
- 当前仍只讲流程，不跑实验；待对齐后再实现并可视化。

## 实现落地（2026-12-16，用户已确认按此流程做）
- 代码目录：`experiments/freereg_coarsepose/`（内含复制自 `FreeReg/pipeline` 的 `pipeline/`）。
- 预处理：
  - `prep_gpt_prompts.py`：对 dev24+test24 共 48 个源帧逐帧调用 GPT 视觉模型（`gpt-6-astra`，openai.sh/llm.py 同款 Responses API）问“图中有哪些关键结构边缘”，生成开放提示词 JSON；缓存 `output/freereg_coarsepose/gpt_prompts/<scene>/<src>.json`（48/48 ok）。
  - `prep_sam3.py`：用本地 `research/sam3` 与逐帧 GPT 词表跑 SAM3，按 IoU/包含率>0.6 去重、面积≥200；缓存 `output/freereg_coarsepose/sam3/<scene>/<src>/`（48/48 完成）。
- 图像侧：`image_struct.py`：只读 RGB + DA3 预测深度；DA3 25px normals（moment_normals_valid）；SAM3 选中 mask 的物体外轮廓 B 候选、wall/floor 区域边界 C 候选、`approxPolyDP(eps=max(3px,0.025*perimeter))` 主顶点 J；用 DA3 两侧法向/二面角/深度跳变分类 B/C/P，严格有效 DA3 像素反投影 3D（无效深度不生成点）；切向由局部轮廓 3D 点估计；输出源 cloud + SAM3 边界 mask。
- 点云侧：`cloud_struct.py`：支持目标 dense 深度图（空洞=+inf 忽略）或 raw sparse depth；25px normals、逆深度 Canny B 边、点云法向不连续 C 边（step3, >35°）+ 骨架端点/junction/格点采样；RANSAC 平面 + 两平面支撑 3D 交线段采样；输出目标 cloud。
- 匹配：`pair_match.py`（复用 EdgePX 冻结匹配器：base/full 法向 bank、pair descriptor、weighted votes、3 点相似 RANSAC proposal budget 12000、scale 0.82–1.18、点+无向方向精化 → top40 hypotheses）。
- 几何验证/选择（`run_coarsepose.py`）：无 GT；forward = 源 DA3 稠密采样点按 T 投到目标 dense depth 比较深度；reverse = 目标 dense 采样点按 T^-1 投到源 DA3 depth 比较深度；edge alignment = 源 cloud 投到目标结构骨架距离 + 目标 cloud 反投到 SAM3 边界距离；score = 0.70*base + 0.15*edge_f + 0.15*edge_r；acceptance 阈值 dev 冻结（base>=0.55, fwd_strict>=0.40, fwd_wide>=0.65, rev_strict>=0.55, edge_f/r>=0.12, n_ok_fwd>=15, n_ok_rev>=20, support>=8），passing 中按 score+0.005*n_pairs 选优，否则弃权。frozen G0 门控仅作诊断（top_gate/top_inl/CP_G0_SELECT 对照）。
- 代号表：
| 代号 | 含义 |
|---|---|
| `CP_MAIN` | 主配置：GPT+SAM3+DA3 图像侧；点云侧目标 dense depth；几何验证选择（geom validation + edge alignment） |
| `CP_G0_SELECT` | 消融：同前端/匹配，但 accepted 改由冻结 G0 观测门控选择 |
| `CP_RAW_CLOUD` | 消融：点云侧改用目标帧 raw 稀疏深度（替代 target dense depth） |
- 实际推理流程图：`idea-stage/figures/coarsepose_inference_flow.png`（本文件上方流程图的实现版）。
- 评测：`eval_coarsepose.py`（复用冻结边缘点评测协议，GT 仅离线读取；IR/IN/FMR/IR_dir/IR_gtd/RR/RRE/RTE/FPS；sealed code/input 哈希校验）。

## 结果与评审修复（2026-12-16）
- 正式结果/图表：`idea-stage/COARSEPOSE_RESULTS_20261216.md`、`output/freereg_coarsepose/formal/tables_coarsepose.md`
- 可视化：`idea-stage/pilots/pipeline_flow.ipynb`（已重绘并执行）、`idea-stage/figures/coarsepose_pipeline_flow_summary.png`、`idea-stage/figures/coarsepose_inference_flow.png`
- dev24 CP_MAIN accepted 11/24 全对（RR .458, RRE 5.98°, RTE .258m, IR .244, IR_gtd .314）；CP_G0_SELECT accepted 5/24（RR .208）；test24 gap5 accepted 7 对含 5 个误接受（RR .083 与 identity 持平）；raw 稀疏深度配置因 4-6% 有效点与网格算子不兼容失败并从正式配置移除；Codex 5 项评审已按结果文档修复/披露，剩余局限见结果文档。
