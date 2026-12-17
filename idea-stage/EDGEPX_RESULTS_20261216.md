# EdgePX 边缘点/像素级跨模态对应前端：实验记录（2026-12-16）

## 1. 目标与动机（重申）
上一轮 P0 把跨模态对应压在每个关键物体 mask 多边形顶点 + 目标深度角点的角点描述子上：源端约 9 个角点（6 个在视野内），test24 上 24/24 弃权。GT 诊断显示源 mask 轮廓点 61.7%（≤0.15m）/81.9%（≤0.25m）落在目标深度重建边附近；瓶颈不是后处理/门控，而是前端没有把关键结构边缘当作几何曲线建立点级对应（边上大量点/像素被丢弃，跨模态角点定义本身脆弱）。本轮按用户要求重构为**边缘点/像素级对应前端 EdgePX**：源端以 SAM3 关键结构实例组织关键结构边缘并记录边缘类型/切向/所属平面或物体/邻域结构（拐角/端点/T 型连接），目标端在深度重建 C/P/平面边缘采样并记录同类属性；以边点/边段几何描述子 + 类型/方向/尺度一致性产生少量可靠对应，用 3 点相似变换/RANSAC 直接解位姿；角点/邻域属性作辅助；保留 P0 独立观测验收门控防止错误位姿覆盖。训练无关、不读 GT、不用 FreeReg 分支/特征/缓存，研究问题不缩窄。

## 2. 实现与 Codex 评审闭环
代码：`experiments/freereg_edgepx/`（`edge_points.py`, `pair_match.py`, `configs.py`, `run_edgepx.py`, `eval_edgepx.py`, `test_edgepx.py`, `pipeline/` 只读拷贝）；设计/流程图：`idea-stage/EDGEPX_PLAN_20261216.md`、`idea-stage/figures/edgepx_pipeline.png`；单 pair 分阶段处理流程可视化（参考 `idea-stage/pilots/pipeline_flow.ipynb`，按真实中间量分阶段展示：①输入成图 ②边点采样属性 ③描述子/投票/RANSAC 假设表 ④左源RGB平面↔右目标深度相机平面点云彩色对应线 ⑤G0门控分量与位姿回投 ⑥归因/耗时/阶段状态）：`idea-stage/edgepx_pair_vis.ipynb`、`idea-stage/figures/edgepx_pair_vis_summary.png`。

- **源端**：SAM3 多实例组织（固定 `source_budget=500`，`sam3_budget=250` + `da3_budget=250`，按实例/边段确定性配额）；SAM3 轮廓点 3D 位置严格落在像素射线上（局部同侧 mask 内有效深度，非全实例中值）、切向来自同侧 3D 轮廓、两侧法向由同侧有效 3D 点局部平面拟合、类型统一为 B(jump>0.10)/C(无跳变且 dihedral≥25°)/P(平面/语义分界)；DA3 深度结构边点仅保留带 SAM3 显式关联（`inside_instance`/`boundary_band`/`near_boundary`）的补边，不再全局贴标签/无关联回退；每点记录 type、tangent、side normals、dihedral、jump、edge id/len/f、pix、SAM3 prompt/instance/relation、邻域 kind/nbr_deg/turn/corner_dist。
- **目标端**：只在 `raw_recon`（raw 深度 16×16 棋盘 50% 分块）重建 base edges 采样（`raw_holdout` 仅用于独立验收）；记录同类几何与邻域属性；不读 GT。
- **匹配与位姿**：边点对旋转不变几何描述子（`base=[2.25log d, |u_p·e|, |u_q·e|, |u_p·u_q|]` + `full` 五个无向法向项 abs）；缺失法向点保留并走独立 base 几何 bank 路径；目标双 bank KD-tree 检索（full + base）；同一物理四元组去重投票（含侧法向组合去重、绝对距离阈值）；3 点相似变换 RANSAC（vote²+均匀采样、源/目标索引互异、相对面积/三边尺度一致性、批量正确 Umeyama `R=V diag(1,1,det(VU^T))U^T`、一对 target 唯一命中 quick score、scale∈[0.8,1.25]）；2 点+切向仅作等 quick-score 预算消融（`EDGEPX_2PT/BOTH`，统一 `proposal_budget=8000` 个 quick-score 变换）；精化真实点估计尺度/平移 + 独立无向方向 Procrustes 项（`dir_weight=0.15`，零权重退化为纯点 Umeyama，不用伪点）。
- **门控/执行契约**：复用 P0 冻结 `acceptance.evaluate_gate(variant='full', cv=None)` 观测门控并显式叠加 edge support≥8（`G0_obs_full+G_support8`）；`accepted` 仅从通过者按 gate score 选，`top_gate/top_inl` 用独立字段诊断（top_gate 仍使用门控观测，不是纯前端指标）；worker 用 spawn + maxtasksperchild=1 每 pair 新进程、allowlist 行（无 GT 路径）、逐 pair 异常捕获、partial sealed 输出、manifest/input/code SHA-256 校验；计时含输入加载、target base、源结构/边点、witness、匹配/RANSAC/精化、门控。
- **Codex MCP 评审**：设计评审（thread `01a27d49-...`）后重写 batch Umeyama/源组织/描述子/门控分离；代码评审指出 6 项 blocking（局部同侧深度 uint8 索引 bug、缺失法向 bank 路径、SAM3 关联/预算静默绕过、NO_DIRREF 不更新旋转、3pt/2pt 预算不等、执行隔离/哈希契约）及若干 should-fix；上述全部修复并通过 8 项合成测试（`test_edgepx.py`：batch similarity 1e-13、法向符号/尺度权重、点+方向精化含 dir_weight=0、uint8 mask 深度、SAM3 类型/射线/预算、proportional budget、近共线/空云、缺失法向恢复）。Markdown 表来自 `report_edgepx.py`。

## 3. 正式结果（ScanNet dev24 / test24；GT 仅独立 evaluator 读取）
- 门控/选择字段：`accepted` = 通过 `G0_obs_full+G_support8` 的假设中 gate score 最高者（否则弃权）；`top_gate` = 所有评估假设中 gate score 最高者（即使未过阈值，诊断）；`top_inl` = 匹配内点数最高假设（诊断）。RR 全 manifest 24 pair 作分母（abstain/missing/error 计失败）；IR=输出 frozen 对应中 GT 刚体位置误差≤0.15m 的唯一物理对应比例（IN 为每对真对应数均值，FMR=IR>0.05）；IR_dir 为位置正确且无向切向≤15°（与 P0 多条有向入射边口径不同，不宣称同口径提升）；IR_gtd 为官方像素 gtd 0.3m 口径；RRE/RTE 为非弃权条件均值。
- **核心观察**：
  - **dev24（相邻帧）**：identity baseline RR=0.917（相邻帧很强）；`EDGEPX_MAIN accepted` 接受 10/24，10/10 正确（`n_wrong_accepted=0`），条件 RRE=4.36°/RTE=0.190m（24 pair 均值）、IR=0.242（accepted 条件 IR≈0.58、IN≈34.8、IR_gtd≈0.70）；相对 P0 dev accepted（1 个 pair，RR=0.04）显著提升。`top_gate` RR=0.750、IR=0.518、IN=30.33、IR_gtd=0.587；`top_inl` RR=0.667。前端确实能从边点产生正确对应和初始位姿，P0 冻结门控在 dev 上无误接受。
  - **test24（预注册未见 gap5）**：identity RR=0.083；`EDGEPX_MAIN accepted` 仅 4/24（1 正确、3 错误接受，RR=0.042），`top_gate` RR=0.083（23 个有位姿假设，IR=0.041）。=K按 GT 诊断，test24 源 DA3 深度结构边与目标 raw_recon 边的 GT 重叠率均值仅 6.2%（19/24 pair <10%，dev24 23.2%），多数 pair 在 gap5 大视角变化 + 稀疏 raw 重建下可匹配的物理结构边本身稀少；前端在 majority pair 未能召回正确对应/位姿。**当前 test24 结果与 dev24 差距极大：前端只在相邻/小基线场景成立，尚未解决 gap5 未见场景；A/B/C 架构对比仍不应继续，先解决跨视角结构边召回。**

（完整表见 `output/freereg_edgepx/formal/tables_edgepx.md`，并插入如下）

### dev24 identity baseline

- RR=0.917, strict_RR=0.167, RRE_mean=9.86°, RTE_mean=0.204m


| config | selector | nPose | IR | IN | FMR | IR_dir | IR_gtd | RR | RRE° | RTE m | FPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| EDGEPX_MAIN | accepted | 10 | 0.242 | 14.50 | 0.417 | 0.170 | 0.293 | 0.417 | 4.36 | 0.190 | 0.046 |
| EDGEPX_MAIN | top_gate | 24 | 0.518 | 30.33 | 0.792 | 0.377 | 0.587 | 0.750 | 18.30 | 0.462 | 0.046 |
| EDGEPX_MAIN | top_inl | 24 | 0.351 | 23.83 | 0.708 | 0.238 | 0.479 | 0.667 | 37.54 | 0.801 | 0.046 |
| EDGEPX_DA3ONLY | accepted | 8 | 0.230 | 18.62 | 0.333 | 0.182 | 0.232 | 0.292 | 3.97 | 0.186 | 0.049 |
| EDGEPX_DA3ONLY | top_gate | 24 | 0.601 | 44.83 | 0.875 | 0.453 | 0.673 | 0.875 | 9.88 | 0.339 | 0.049 |
| EDGEPX_DA3ONLY | top_inl | 24 | 0.436 | 36.88 | 0.750 | 0.317 | 0.632 | 0.792 | 12.27 | 0.439 | 0.049 |
| EDGEPX_SAM3ONLY | accepted | 5 | 0.143 | 4.08 | 0.167 | 0.081 | 0.099 | 0.167 | 37.33 | 1.096 | 0.122 |
| EDGEPX_SAM3ONLY | top_gate | 24 | 0.266 | 8.62 | 0.458 | 0.172 | 0.333 | 0.417 | 70.58 | 2.147 | 0.122 |
| EDGEPX_SAM3ONLY | top_inl | 24 | 0.109 | 4.67 | 0.292 | 0.066 | 0.273 | 0.292 | 88.05 | 2.382 | 0.122 |
| EDGEPX_2PT | accepted | 10 | 0.208 | 11.83 | 0.333 | 0.147 | 0.275 | 0.417 | 5.31 | 0.202 | 0.052 |
| EDGEPX_2PT | top_gate | 24 | 0.413 | 22.92 | 0.667 | 0.304 | 0.566 | 0.708 | 36.93 | 0.937 | 0.052 |
| EDGEPX_2PT | top_inl | 24 | 0.324 | 20.79 | 0.708 | 0.212 | 0.478 | 0.708 | 37.39 | 1.027 | 0.052 |
| EDGEPX_BOTH | accepted | 11 | 0.290 | 17.21 | 0.458 | 0.214 | 0.297 | 0.458 | 4.78 | 0.219 | 0.054 |
| EDGEPX_BOTH | top_gate | 24 | 0.545 | 31.42 | 0.792 | 0.408 | 0.578 | 0.750 | 18.03 | 0.556 | 0.054 |
| EDGEPX_BOTH | top_inl | 24 | 0.412 | 26.71 | 0.792 | 0.282 | 0.557 | 0.750 | 21.42 | 0.621 | 0.054 |
| EDGEPX_NONORM | accepted | 11 | 0.271 | 15.62 | 0.458 | 0.184 | 0.305 | 0.375 | 6.70 | 0.250 | 0.062 |
| EDGEPX_NONORM | top_gate | 24 | 0.520 | 28.96 | 0.750 | 0.372 | 0.583 | 0.750 | 24.27 | 0.505 | 0.062 |
| EDGEPX_NONORM | top_inl | 24 | 0.415 | 27.08 | 0.750 | 0.281 | 0.504 | 0.708 | 32.40 | 0.619 | 0.062 |
| EDGEPX_CONTEXT | accepted | 11 | 0.325 | 18.96 | 0.458 | 0.227 | 0.307 | 0.458 | 4.55 | 0.169 | 0.050 |
| EDGEPX_CONTEXT | top_gate | 24 | 0.548 | 32.92 | 0.833 | 0.390 | 0.587 | 0.792 | 24.36 | 0.541 | 0.050 |
| EDGEPX_CONTEXT | top_inl | 24 | 0.390 | 24.88 | 0.750 | 0.263 | 0.495 | 0.708 | 25.39 | 0.603 | 0.050 |
| EDGEPX_NO_DIRREF | accepted | 11 | 0.289 | 15.92 | 0.458 | 0.213 | 0.327 | 0.458 | 4.68 | 0.192 | 0.049 |
| EDGEPX_NO_DIRREF | top_gate | 24 | 0.543 | 30.58 | 0.833 | 0.407 | 0.603 | 0.833 | 18.99 | 0.594 | 0.049 |
| EDGEPX_NO_DIRREF | top_inl | 24 | 0.376 | 24.04 | 0.708 | 0.270 | 0.509 | 0.667 | 32.52 | 0.846 | 0.049 |

### test24 identity baseline

- RR=0.083, strict_RR=0.000, RRE_mean=47.25°, RTE_mean=0.634m


| config | selector | nPose | IR | IN | FMR | IR_dir | IR_gtd | RR | RRE° | RTE m | FPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| EDGEPX_MAIN | accepted | 4 | 0.041 | 3.46 | 0.042 | 0.032 | 0.037 | 0.042 | 53.38 | 1.774 | 0.066 |
| EDGEPX_MAIN | top_gate | 23 | 0.041 | 3.46 | 0.042 | 0.032 | 0.051 | 0.083 | 108.32 | 2.263 | 0.066 |
| EDGEPX_MAIN | top_inl | 23 | 0.040 | 3.50 | 0.042 | 0.031 | 0.058 | 0.042 | 108.35 | 1.880 | 0.066 |
| EDGEPX_DA3ONLY | accepted | 4 | 0.043 | 3.83 | 0.042 | 0.033 | 0.044 | 0.042 | 29.34 | 0.387 | 0.042 |
| EDGEPX_DA3ONLY | top_gate | 24 | 0.077 | 4.92 | 0.083 | 0.058 | 0.073 | 0.083 | 83.25 | 1.284 | 0.042 |
| EDGEPX_DA3ONLY | top_inl | 24 | 0.075 | 4.75 | 0.083 | 0.058 | 0.070 | 0.083 | 99.94 | 1.455 | 0.042 |
| EDGEPX_SAM3ONLY | accepted | 3 | 0.000 | 0.00 | 0.000 | 0.000 | 0.000 | 0.000 | 79.17 | 3.296 | 0.131 |
| EDGEPX_SAM3ONLY | top_gate | 23 | 0.036 | 1.46 | 0.042 | 0.028 | 0.044 | 0.042 | 114.67 | 3.353 | 0.131 |
| EDGEPX_SAM3ONLY | top_inl | 23 | 0.040 | 1.71 | 0.042 | 0.034 | 0.045 | 0.042 | 132.82 | 3.401 | 0.131 |
| EDGEPX_2PT | accepted | 4 | 0.041 | 3.25 | 0.042 | 0.032 | 0.040 | 0.042 | 78.90 | 2.821 | 0.045 |
| EDGEPX_2PT | top_gate | 23 | 0.058 | 3.75 | 0.083 | 0.045 | 0.068 | 0.042 | 109.77 | 2.377 | 0.045 |
| EDGEPX_2PT | top_inl | 23 | 0.057 | 3.92 | 0.083 | 0.044 | 0.066 | 0.083 | 101.64 | 2.459 | 0.045 |
| EDGEPX_BOTH | accepted | 3 | 0.041 | 3.46 | 0.042 | 0.032 | 0.037 | 0.042 | 65.60 | 1.714 | 0.047 |
| EDGEPX_BOTH | top_gate | 23 | 0.042 | 3.50 | 0.042 | 0.032 | 0.060 | 0.083 | 103.89 | 2.330 | 0.047 |
| EDGEPX_BOTH | top_inl | 23 | 0.041 | 3.54 | 0.042 | 0.031 | 0.060 | 0.042 | 111.64 | 1.976 | 0.047 |
| EDGEPX_NONORM | accepted | 6 | 0.041 | 3.42 | 0.042 | 0.033 | 0.037 | 0.083 | 38.54 | 1.346 | 0.052 |
| EDGEPX_NONORM | top_gate | 23 | 0.041 | 3.42 | 0.042 | 0.033 | 0.051 | 0.083 | 97.47 | 2.014 | 0.052 |
| EDGEPX_NONORM | top_inl | 23 | 0.040 | 3.38 | 0.042 | 0.032 | 0.050 | 0.042 | 119.89 | 2.516 | 0.052 |
| EDGEPX_CONTEXT | accepted | 4 | 0.041 | 3.42 | 0.042 | 0.033 | 0.038 | 0.042 | 50.92 | 1.705 | 0.042 |
| EDGEPX_CONTEXT | top_gate | 23 | 0.058 | 3.96 | 0.083 | 0.045 | 0.077 | 0.042 | 99.97 | 1.926 | 0.042 |
| EDGEPX_CONTEXT | top_inl | 23 | 0.058 | 4.04 | 0.083 | 0.045 | 0.072 | 0.042 | 108.00 | 1.495 | 0.042 |
| EDGEPX_NO_DIRREF | accepted | 3 | 0.041 | 3.38 | 0.042 | 0.032 | 0.036 | 0.042 | 42.31 | 2.136 | 0.042 |
| EDGEPX_NO_DIRREF | top_gate | 23 | 0.051 | 3.71 | 0.083 | 0.040 | 0.074 | 0.042 | 102.69 | 2.524 | 0.042 |
| EDGEPX_NO_DIRREF | top_inl | 23 | 0.034 | 2.25 | 0.083 | 0.028 | 0.071 | 0.042 | 104.98 | 1.976 | 0.042 |

### dev24 EDGEPX_MAIN timing breakdown (mean s over 24 records)

| component | mean s |
|---|---:|
| input_load_time_s | 3.455 |
| base_time_s | 3.375 |
| source_structure_time_s | 12.346 |
| source_sampling_time_s | 0.190 |
| target_sampling_time_s | 0.018 |
| witness_time_s | 0.060 |
| match_time_s | 5.030 |
| gate_eval_time_s | 0.279 |
| worker_total_time_s | 21.697 |

- errors=0, complete=True, isolation=spawn+maxtasksperchild=1, n_hyp mean=25.0, npass mean=5.04

### test24 EDGEPX_MAIN timing breakdown (mean s over 24 records)

| component | mean s |
|---|---:|
| input_load_time_s | 3.100 |
| base_time_s | 3.019 |
| source_structure_time_s | 6.850 |
| source_sampling_time_s | 0.151 |
| target_sampling_time_s | 0.017 |
| witness_time_s | 0.044 |
| match_time_s | 4.546 |
| gate_eval_time_s | 0.266 |
| worker_total_time_s | 15.204 |

- errors=0, complete=True, isolation=spawn+maxtasksperchild=1, n_hyp mean=24.0, npass mean=0.50


## 4. 消融与归因（dev24 / test24）
（下方表格包含全部 8 个配置；要点）
- **源端组织**：`EDGEPX_DA3ONLY` dev top_gate RR=0.875、IR=0.601，优于 `EDGEPX_MAIN` (da3+sam3) RR=0.750/IR=.518；`EDGEPX_SAM3ONLY` dev top_gate RR=0.417/IR=.266。说明 SAM3 轮廓原生采样虽按设计为主，但当前轮廓 3D 切向/法向/分段质量弱，DA3 关联补边反而承担主要可匹配几何；这是对用户“SAM3 边缘主体”的直接负结果，需改进 SAM3 轮廓拟合（直线段/光滑曲线拟合、mask 边界与 DA3 平面边界对齐）而非加大权重。
- **2 点+切向 vs 3 点**：等 quick-score 预算 8000 下，dev `EDGEPX_2PT` top_gate RR=.708/IR=.413 低于 3pt `.750/.518`（accepted RR相同 .417 但 RRE 5.31° vs 4.36°）；`BOTH` accepted RR=.458、IR=.290；test上所有变体均差（RR .042-.083），无法分出稳定优势。
- **法向/邻域/方向精化**：dev `NONORM` top_gate RR=.750/IR=.520、`CONTEXT` .792/.548、`NO_DIRREF` .833/.543，与 MAIN .750/.518 差异在单 seed 24 pair 波动范围内；无一致显著增益，方向项/法向/上下文不是主要矛盾。
- **test24**：全部配置 accepted RR 0–0.043、top_gate RR 0.042–0.083，且 accepted 存在错误接受（见局限性），消融无排序意义。

## 5. 计时/FPS 与契约
- 并行 16–24 workers 时（CPU 争用）dev worker_total≈21.7s、FPS≈0.046；顺序单 worker（`dev24_EDGEPX_MAIN_seq.json`）下计时见第 3 节表/`tables_edgepx.md`（顺序单 worker 实测 wall 329.15s、24 pair、FPS=0.074，指标与并行运行完全一致；组件均值：input_load=2.386s, base=2.312s, source_structure=5.732s, match=4.67s, gate_eval=0.243s；真实单 pair 在线 FPS 以顺序运行表为准；SAM3/DA3 深度为离线预计算输入，不计入在线时间，需报告摊销成本；线程 OMP/OPENBLAS/MKL=1）。
- 计时组成（并行均值）：输入加载 ~3.1–3.5s、target base ~3.0–3.4s、源结构重建 ~6.9–12.3s、匹配/RANSAC/精化 ~4.5–5.0s、门控观测 ~0.27s；FPS 远低于前馈配准目标，后续需优化源结构提取/描述子检索/共享前置。
- 封存校验：dev/test 全部 16 个 sealed 文件 `complete=True, errors=0`，`code_hash_ok=True`（evaluator 逐文件 SHA-256 校验），manifest md5 校验，每个 pair 记录输入文件 md5。

## 6. 局限与下一步（诚实）
1. **test24 gap5 基本失败**：源端深度结构边 vs 目标 raw_recon 边 GT 重叠低 + 大视角变化；不能把本轮 dev 收益外推到未见/大基线场景。
2. **SAM3 轮廓质量弱**：SAM3ONLY/MAIN 均不如 DA3ONLY top_gate；需要把 SAM3 边缘做几何拟合/对齐（mask 边界点拟合直线段/曲线、与 DA3 平面边界一致化、按关键词 prompt/平面角色筛选），而不是简单采样像素。
3. **独立门控误接受**：冻结 P0 G0 门控在 test24 接受了 3 个错误位姿（RRE 64–126°），说明 raw_holdout/固定 skeleton witness 在对称房间+稀疏 raw 下区别力不足；按 Codex 建议应保留 G0 历史结果，另立版本化 G1（如 raw_holdout 局部表面法向/点到平面残差、可见性/唯一覆盖、留出审计集）在 dev 冻结后重新盲测，不得回调 test 阈值。
4. **评测口径**：test24 已受 P0 后方向反思影响，非完全盲测；缺少新未见确认集；3DMatch/KITTI-DC 未适配；RRE/RTE 为有位姿条件均值，不是全 manifest 分母；IR_dir 与 P0 有向入射边不同口径；官方 gtd 指标有效深度覆盖率需同时报告。
5. **FPS** 仍低（~0.05–0.07 pairs/s @ 16 workers；顺序值见 seq 表），未达到前馈式要求；预算/seed 固定但单 seed 结果统计波动需多 seed/场景分组配对报告。
6. **交付物**：代码 `experiments/freereg_edgepx/`；结果 `output/freereg_edgepx/formal/`；设计 `idea-stage/EDGEPX_PLAN_20261216.md`；本文件；单 pair 可视化 `idea-stage/edgepx_pair_vis.ipynb` + `edgepx_pair_vis_summary.png`；流程图 `edgepx_pipeline.png`；实验树/总档案/IDEA_REPORT 已更新。
