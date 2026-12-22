# 文献检索记录（统一入口）

本文件是项目唯一的文献检索流水记录，随代码库一起保存。论文本身不入库：解析后的笔记在
`research-wiki/papers/*.md`，总索引在 `research-wiki/index.md`；PDF 只留在本机
`research-wiki/pdf-library/`（已忽略）。

## 记录规则

每次检索后追加一行，写清：日期、渠道、查询式、返回条数/筛选结果、落盘位置。
不写“某篇论文很重要”这类无法复核的结论；结论写进对应的论文笔记或 idea 文档。

## 渠道

| 渠道 | 用途 | 备注 |
|---|---|---|
| arXiv API | 标题/摘要检索、新预印本跟踪 | 原始结果曾落盘到 `.scratch_lit/arxiv_results.json`（草稿目录，不入库） |
| Semantic Scholar | 引用关系、会议/期刊信息 | 由 `research-lit` 等技能按可用性调用 |
| OpenAlex | 开放引用、机构/基金信息 | 同上 |
| Gemini / Exa / Firecrawl / AlphaXiv / DeepXiv | 宽覆盖发现、单篇速读 | 由对应技能调用；不可用时跳过，不阻塞 |

## 检索流水

日期为记录日期；早期检索未逐条留日期，统一标为“早于 2026-12-06”。

| 日期 | 渠道 | 查询式 | 结果与落盘 |
|---|---|---|---|
| 早于 2026-12-06 | arXiv API | `all:"2D-3D matching" OR all:"2D-3D registration"` | 见 `.scratch_lit/arxiv_results.json`；相关论文已收入 `research-wiki/papers/` |
| 早于 2026-12-06 | arXiv API | `all:"image-to-point cloud registration"` | 同上；I2P 主线论文（FreeReg、CA-I2P、Hg-I2P、RayI2P、SparseGraph-I2P 等） |
| 早于 2026-12-06 | arXiv API | `all:"local geometric descriptor" AND all:"point cloud"` | 同上；局部几何描述子与匹配相关工作 |
| 早于 2026-12-06 | arXiv API | `all:"density" AND all:"point cloud registration" AND all:"descriptor"` | 同上 |
| 早于 2026-12-06 | arXiv API | `all:"zero-shot point cloud registration"` | 同上；免训练/零样本配准相关工作 |
| 2026-12-05 | arXiv API + 人工核对 | Ex-Sim(3)-Reg 原文与其对比方法 | 笔记：`research-wiki/papers/an2026_exsim3_2d3d_pruning.md` |
| 2026-12-05 | 人工核对 | SC²-PCR、MAC（极大团）、RANSAC-P3P、SparseGraph-I2P | 笔记：`chen2022_sc2pcr_second_order.md`、`zhang2023_registration_maximal_cliques.md` 等 |
| 2026-12-06 | 人工核对 | 候选生成/描述子排序方向（多假设、验证器、图匹配） | 结论写入 `idea-stage/IDEA_REPORT_20261206_candidate_ranking.md`；相关笔记见 `research-wiki/papers/` |
| 2026-12-06 | OpenAlex API | 13 组主题检索（i2p_core、2d3d_reg、training_free、zero_shot_reg、feedforward_reg、survey_*、diss_* 等，每组前 50） | 原始 JSON `.scratch_lit/landscape/openalex_raw.json`；入选见 `research-wiki/lit/feedforward-i2p/README.md` |
| 2026-12-06 | OpenAlex API | 53 个精确标题检索（I2P 主线 18 篇、经典 8 篇、综述 6 篇） | `.scratch_lit/landscape/titles_raw.json`；DOI/venue 逐条核对 |
| 2026-12-06 | arXiv API | 16 个精确标题检索（FreeReg、DeepI2P、P2-Net、CorrI2P、DUSt3R、MASt3R、VGGT、RoMa、Buffer-X、UniCorrn 等） | `.scratch_lit/landscape/arxiv_raw.json` |
| 2026-12-06 | MedSci 国自然查询库 | “点云配准”“点云”“配准”“跨模态”“视觉定位”“激光点云”等 8 组 | 8 项 2021–2024 项目写入 `lit/feedforward-i2p/README.md` §8 |
| 2026-12-06 | 机构库 | UWA、TU Dresden (Qucosa)、NTU DR、theses.fr 学位论文 | 4 篇博士论文摘要写入 §9 |
| 2026-12-06 | Codex MCP | gpt-6-astra (max) 领域地图复核，thread `01a24acf-3dfe-7f93-a58b-be4229bb9d3f` | 复核意见并入 `lit/feedforward-i2p/README.md` §17 |
| 2026-12-06 | arXiv PDF / IJCAI proceedings / CVF Open Access | 下载并 `pdftotext` 7 篇全文：2104.03501、2103.01055、2207.05483、2312.04060、IJCAI 2025 #0076、CVPR2017 3DMatch、ICCV2019 FCGF | 本地 `research-wiki/pdf-library/new-20261206/`（不入 git）；笔记按全文重写 |
| 2026-12-06 | Unpaywall + Semantic Scholar | `10.1109/TIM.2025.3600725`（LDF-I2P）开放版本核查 | 均返回无 OA；笔记标注“全文未获取，不满足全文处理要求” |

## 当前规模

- 论文笔记：149 篇（`research-wiki/papers/`）
- idea 记录：12 条（`research-wiki/ideas/`）
- 实验记录：1 条（`research-wiki/experiments/`）
- 索引：`research-wiki/index.md`（由 `research_wiki.py rebuild_index` 重建）

## 新增检索时

1. 先在本表追加“日期 / 渠道 / 查询式 / 结果落盘”。
2. 每篇新论文在 `research-wiki/papers/` 建一个 Markdown 笔记（创新点、模块作用、未解决问题、失效场景、可借鉴点）。
3. 重建 `research-wiki/index.md`。

## 文献处理状态（2026-12-06 核对）

模板：`research-wiki/NOTE_TEMPLATE.md`（2026-12-04 版，仍在库内；`papers/` 下每篇按它写）。`papers/` 笔记中位长度约 10k 字符；本次重写的 7 篇为 4–5.5k 字符，模块、公式、消融与四类失效均已覆盖，但篇幅仍低于中位数。

| 论文 | 全文 | 笔记状态 |
|---|---|---|
| DeepI2P (CVPR 2021) | 13 页 PDF | 已按模板重写，含 Table 1 全表、视锥/网格标签公式、GN 求解、四类失效 |
| P2-Net (ICCV 2021) | 10 页 PDF | 已重写，含双分支/超宽感受野/P2-Loss 超参、7-Scenes 表、定位 68.8% |
| CorrI2P (TCSVT 2022) | 11 页 PDF | 已重写，含 Table I/II、采样与密度消融、训练配置 |
| VP2P (NeurIPS 2023) | 12 页 PDF | 已重写，含 Table 1/2/3：逐模块消融、0.19 s 推理、30.73 MB |
| Top-I2P (IJCAI 2025) | 10 页 PDF | 已重写，含拓扑构建、CTR/FTI、Table 1、与 FreeReg 的 12.1% 对照 |
| 3DMatch (CVPR 2017) | 10 页 PDF | 已重写，含 TDF/孪生网络、APC 61.0%/71.7%、2D 对照 38.5% |
| FCGF (ICCV 2019) | 9 页 PDF | 已重写，含 FMR 0.9242/0.9535、KITTI 体素消融、290× 速度 |
| LDF-I2P (TIM 2025) | **无开放全文** | 仅摘要；笔记首行已标注“不满足全文处理要求” |

## 2026-12-06 GSF（仿人眼 Focus–Sweep / 位姿空间）检索

- 渠道：arXiv API（导出 `export.arxiv.org`）；OpenAlex（429 限流，仅成功 0 组）；Semantic Scholar（429 限流）；Crossref（DepthI2P DOI 元数据）；本地 149 篇笔记。
- 查询式：
  - `all:"image-to-point cloud" AND (all:plane OR all:primitive OR all:line)`
  - `all:"focus-sweep" OR all:"focus sweep"`
  - `all:"plane" AND all:"camera localization" AND all:"point cloud"`
  - `all:"line" AND all:"2D-3D" AND all:"registration"`
  - `all:"overlap" AND all:"image-to-point cloud" AND all:"registration"`
  - `all:"registrability" OR all:"registrable" AND all:"localization"`
  - `all:"abstention" AND all:"registration"` / `all:"selective prediction" AND all:"pose estimation"`
  - `all:"training-free" AND all:"point cloud registration"` / `all:"correspondence-free" AND all:"registration"`
  - `all:"render-and-compare" AND all:"localization"` / `all:"global localization" AND all:"point cloud" AND all:"render"`
- 结果落盘：本报告 §2；新增/核对的最近工作：FS-I2P 2605.07607（PDF 已下载 `research-wiki/pdf-library/new-20261206/fsi2p_2605.07607.pdf`）、DepthI2P（TMM 2026, DOI 10.1109/TMM.2026.3733556，仅摘要级）、MaFreeI2P 2408.02392、Render-and-Compare 2302.06287、LoC-IN 2511.16349、GRIP 2609.25966、Rendering-Enhanced I2P 2404.05164、Line-based 2D-3D 1912.05013、LiDAR-Map→Visual 2609.27363、UTOPIC 2208.02712。
- 未完成：DepthI2P 全文（IEEE 付费墙）；KITTI 相关近期工作未逐篇精读；GSF 的负样本检索未做 Google Scholar 全量。

## 2026-12-06 IVR（实例-顶点）方向补充

- 渠道：arXiv / 本地 7Scenes 元数据 / Codex 查新（gpt-6-astra）。
- 关键最近工作：OpenIns3D（ECCV 2024, arXiv 2309.00616）、CNOS（ICCV 2023 Workshop, arXiv 2307.11067）、SceneGraphLoc（ECCV 2024, arXiv 2404.00469）、Top-I2P（IJCAI 2025, DOI 10.24963/ijcai.2025/76）、Semantic guided image-to-point localization（JVCIR 2026, DOI 10.1016/j.jvcir.2026.104918）。
- 7Scenes 人工可配准元数据：`/home/data/return/paper_exam/UniCorrn/research/curated_eval/metadata/matchable_20261021`；不可配准/排除：同名 `_excluded.csv` + `/home/data/return/paper_exam/datasets/7Scenes/metadata/*-full.pkl`。
- 结论：单看“实例分割 + 冻结特征 + 匹配”已有先例；IVR 必须把新颖性放在“无色、无 CAD、无预建地图、无跨模态训练 + 实例布局消歧 + 可见顶点 + 可配准性”。
- 2026-12-09：检索“平面/法向约束平移 + 深度尺度自校准”。渠道：WebSearch（无实时访问）、WebFetch（域名校验失败）、OpenAlex（无 key 当日额度耗尽）、Semantic Scholar（429）、DBLP（bot 校验）、arXiv API（经 127.0.0.1:7898 代理仍空）。结果：**未获得可引用文献**；已写方法族与待核实清单到 `research-wiki/PLANE_DEPTH_SCALE_PLAN.md`，不冒充结论。
- 2026-12-09：补检索成功（渠道：`source http_proxy.sh` → curl `arxiv.org/search` HTML；`export.arxiv.org` API 仍 000）。查询式：plane-based registration point cloud / monocular depth scale calibration / normal consistency image-to-point-cloud / plane SLAM indoor / point-to-plane ICP / pose hypothesis verification。落盘 6 篇笔记：`glass-2d3d-2026.md`、`pinnet-plane-descriptor-2026.md`、`floorplan-slam-2026.md`、`geom-bidirectional-pcr-2026.md`、`zil-zero-shot-i2lidar-2026.md`、`hac-scale-calibration-2024.md`；要点并入 `PLANE_DEPTH_SCALE_PLAN.md` §9。
- 2026-12-10 | arXiv API + abs 页面（http_proxy） | `all:"amodal completion"`、`all:"shape completion" AND all:"symmetry"`、`all:"3D cuboid" AND all:"occlusion"`、`all:"amodal" AND all:"3D object detection"`、`all:"object shape" AND all:"occlusion" AND all:"single view"` | 7 篇落盘：deep-sliding-shapes-2015、frustum-convnet-amodal-2019、pcn-point-completion-2018、symmetry-planes-partial-2021、partial-symmetry-contrastive-2023、modal-completion-2026、amodal-mate-2026（未单独建卡）
- 2026-12-11 | WebSearch | "DIFT diffusion intermediate features semantic correspondence paper" | 命中 DIFT (arXiv 2306.03881, NeurIPS 2023)，落盘 `research-wiki/dift-2023.md`
- 2026-12-11 | WebSearch | "diffusion features RGB-D 2D-3D correspondence registration training-free 2024 2025" | 无有效返回（未落盘）
- 2026-12-11 | WebSearch | "DINOv2 visual foundation features 2D-3D correspondence point cloud registration" | 无有效返回（未落盘）
- 2026-12-11 | arXiv API (curl, proxy) | "diffusion features" AND correspondence | 无返回（代理下失败）
- 2026-12-11 | WebSearch | "diffusion model features 2D-3D correspondence RGB-D registration zero-shot" | 无有效返回（工具未返回结果，未落盘）
- 2026-12-12 | arXiv API (curl + proxy, -L) | all:"line correspondences" AND all:pose | 命中 10 篇（Line-PnP/DLT/CvxPnPL），落盘 `papers/cvxpnpl2019_point_line_pose.md`
- 2026-12-12 | arXiv API (curl + proxy) | all:"depth discontinuity" AND all:edge | 命中 DepthCut (1705.07844)，落盘 `papers/depthcut2017_multi_channel_depth_edges.md`
- 2026-12-12 | arXiv API (curl + proxy) | all:"vanishing point" AND all:Manhattan | 命中 VP 凸松弛 (2505.04788)，落盘 `papers/vp_convex2025_soft_association.md`
- 2026-12-12 | arXiv API (curl + proxy) | all:"multi-model fitting" AND all:robust | 命中 CONSAC (2001.02643)，落盘 `papers/consac2019_multi_model_fitting.md`
- 2026-12-12 | arXiv API (curl + proxy) | all:"structural regularization" AND all:reconstruction | 命中 RGB-D SLAM with Structural Regularities (2010.07997)，落盘 `papers/rgbdslam_struct_reg2020.md`
- 2026-12-12 | arXiv API (curl + proxy) | all:uncertainty AND all:"edge detection" | 命中 UAED (2303.11828)，落盘 `papers/uaed2023_uncertainty_edge_fusion.md`
- 2026-12-12 | arXiv API (curl + proxy) | all:edge AND all:vanishing point line detection | 命中 DeepLSD (2212.07766)、UV-SLAM、PAPL-SLAM（未单独落盘，作为背景）
- 2026-12-12 | WebSearch | 多个查询 | 工具返回异常（无有效结果），改用 arXiv API
- 2026-12-14 | arXiv HTML search（http_proxy，`arxiv.org/search` 可用；`export.arxiv.org` API 报 Rate exceeded） | `image-to-point-cloud registration`、`edge image-to-point-cloud registration`、`line correspondence 2D-3D registration`、`structural plane registration monocular depth`、`vanishing point camera pose point cloud structured`、`monocular depth point cloud registration scale`、`image LiDAR registration edge feature training-free`、`Manhattan world registration image point cloud` | 命中并落盘 3 篇新笔记：`papers/edgeregnet2025_edge_multimodal.md`（EdgeRegNet, 2503.15284）、`papers/eepnet2024_edge_pixel.md`（EEPNet, 2409.19305）、`papers/linepose2019_line_based.md`（Line-based camera pose, 1912.05013）。结论：训练式边缘 I2P 已有（EdgeRegNet/EEPNet），training-free 的线/消失点路线可追溯到 2019；本项目不能把“边缘匹配”当首创，应把主张放在“结构锚定 + 无 GT/标注 + 尺度一致弃配”。
- 2026-12-14 | Crossref API | `query.bibliographic=Retraining-Free Camera Localization in Indoor Point Clouds Using Edges and Normals` | 命中 DOI 10.1109/TIM.2025.3597621（IEEE TIM 2025）；仅元数据，全文未取（出版社页面不可达）；笔记 `papers/tim2025_edges_normals.md`
- 2026-12-14 | OpenAlex API（http_proxy） | `structural graph matching image point cloud registration`、`plane correspondence image point cloud registration`、`training-free camera localization planar primitives`、`floorplan graph matching`、`degeneracy-aware registration`、`symmetry ambiguity point cloud`、`minimal solver plane pose` | 关键命中：**PlanaReLoc (CVPR 2026, arXiv 2603.20818)** 平面基元跨模态重定位（学习式匹配器，最接近）、**Z-FLoc (2606.04788)** 零样本 BEV 线/圆基元 + 最小解算器、**PadLoc (2611.05172)** training-free 楼层平面稀疏几何匹配、**SG-Reg (T-RO 2025, DOI 10.1109/TRO.2025.3577020)** 学习式场景图配准；另命中退化感知配准 (TFR 2025, 10.1109/TFR.2025.3576053)、对称/颜色歧义 (C&G 2026, 10.1016/j.cag.2026.104696)。结论：平面/基元跨模态配准并非空白，**真正的空白是 training-free 的 3D 结构元素图对应 + 可辨识性/歧义理论**；落盘 `papers/planareloc2026_planar_relocalization.md`、`zfloc2026_geometric_primitives.md`、`padloc2026_sparse_geometric.md`、`sg_reg2025_scene_graph.md`、`degeneracy2025_field_analysis.md`、`symmetry2026_color.md`。
- 2026-12-14 | Crossref API（http_proxy） | `Decomposition of geometric constraint systems survey`、`On graphs and rigidity of plane skeletal structures`、`fixturing flexible assembly reconfigurable fixtures`、`protein structure comparison distance matrices`、`TM-align`、`pharmacophore clique`、`cellular sheaves` | 跨学科方法学落盘：`papers/jermann2006_constraint_decomposition.md`（DOI 10.1142/S0218195906002105）、`laman1970_rigidity.md`（10.1007/BF01534980）、`asada1985_fixturing_kinematics.md`（10.1109/JRA.1985.1087007）、`holm1993_dali.md`（10.1006/jmbi.1993.1489）、`pharmacophore1997_clique.md`（10.1016/S1093-3263(97)00089-2）、`hansen2019_sheaf.md`（10.1007/s41468-019-00038-7）。用途：约束系统 DOF/rank、3-2-1 定位、刚性 matroid、蛋白结构对齐、药效团 clique、sheaf 一致性。
- 2026-12-14 | arXiv HTML 全文（http_proxy） | 核对 PlanaReLoc（2603.20818v1） | 确认：单目平面恢复（MoGe-2+顺序 RANSAC）、学习式匹配允许**一对多/过分割**、两平面对最小解 RANSAC、**Eq.7 联合估 (t,s)**、Fig.14 重复结构失败、评测规模 7,735 ScanNet + 1,023 12Scenes；修正笔记 `papers/planareloc2026_planar_relocalization.md` 的旧表述（“无尺度问题”作废）。同时核对项目 `experiments/freereg_da3/precompute_da3.py` 使用 `DA3METRIC-LARGE` 米制输出，方案主分支改 SE(3)。
- 2026-12-15 | arXiv API（http_proxy，export.arxiv.org 可用） | `"line intersection" AND "point cloud"`、`"junction" AND "point cloud"`、`"3D line" AND registration`、`"line" AND "plane" AND "graph matching"`、`"image-to-point-cloud" AND edge`、`"structural line" AND matching` | 新落盘 3 篇笔记：`papers/graffmatch2022_lines_planes_graph.md`（GraffMatch 2212.12745，3D 线/面 affine Grassmannian 不变距离 + CLIPPER 最大团 + 线面最小二乘，同模态 LiDAR）、`papers/hg_i2p2026_heterogeneous_graph.md`（Hg-I2P 2603.27969，学习式 2D/3D 异构图 + 投影一致性剪枝）、`papers/strlpose2024_dual_graph.md`（Str-L Pose 2408.15750，点+结构化线双图学习）；另核对 2004.00740（单目相机在 LiDAR 地图中用 2D-3D 线对应定位，需 VIO 粗初值）、PC2WF 2103.02766（点云线框重建，学习式）、Ranade 1906.05888（线交点约束稀疏 3D 配准最小解）。结论：几何线/面图匹配与线交点约束已有先例（GraffMatch/线交点最小解/PC2WF），本项目不能把“线/面图匹配”当首创；可主张的是 training-free、跨模态部分观测+相干偏差下的**结构边交点图（角点=边交点）**与可辨识性/多模态输出，且需与 GraffMatch 同模态假设区分。PDF 存 `research-wiki/pdf-library/new-20261215/`。
- 2026-12-15 | arXiv API（http_proxy，export.arxiv.org） | `"depth"+"guided"+"edge detection"`、`"RGB-D"+"boundary detection"`、`"occlusion boundary"+"depth"`、`"RGB-D"+"edge detection"`、`"depth"+"edge"+"completion"`、`"image"+"point cloud"+"edge"+"registration"` | 新落盘 3 篇笔记：`papers/modot2025_occlusion_boundary_depth.md`（MoDOT 2505.21231，遮挡边界与深度互相增强，学习式）、`papers/twinsurface2021_occlusion_depth_completion.md`（2104.02253，遮挡边界双表面外推深度补全，警示 inpaint 跨边拖影）、`papers/deepdepthcompletion2018_rgbd.md`（1803.09326，RGB 预测法向+遮挡边界引导深度补全）；另核对其摘要：Occlusion Edge Detection RGB-D 1412.7007（CNN，学习式）、Occlusion Boundary Sharpening 2002.12730。结论：深度↔遮挡边界双向增强/RGB 引导深度边缘已有学习式先例；本项目空白是 **training-free、跨模态双向（target 几何→RGB 边；RGB+DA3→target 深度边）结构边提取 + 不确定性感知合并**，不把“深度+法向/边缘融合”本身当首创（TIM 2025 已用 edges+normals 无重训定位）。
- 2026-12-16 | 本地 research-wiki + 方法学综合（无联网检索） | 自适应阈值 5 方向子调研（局部噪声尺度、区域鲁棒合并、边缘软分类、匹配自归一化、门控置换校准） | 落盘 `research-wiki/ADAPTIVE_THRESHOLD_SURVEY_20261216.md`
- 2026-12-18 | arXiv API + arXiv abs 页面（http_proxy） | "point cloud registration" AND (robust/outlier/overlap; degeneracy/ambiguity/repetitive; visibility/free space/occlusion; mixture/Welsch/Geman-McClure/GNC; global registration; hypothesis/consistency) | 新落盘 8 篇摘要级笔记：`papers/gou2026_idw_degeneracy_point.md`（2612.03804，逆密度方向权重平衡信息矩阵病态）、`papers/sparsegraph2026_i2p_hypothesis.md`（2611.04591，I2P 假设图/一致性选择与单目深度校准）、`papers/mutual_observation2026_multirobot.md`（2611.26276，互观测一致性拒绝不可行位姿）、`papers/fracgm2024_geman_mcclure.md`（2409.13978，分数规划 Geman-McClure 鲁棒估计）、`papers/gmm_local_consistency2024.md`（2407.17183，局部一致 GMM 配准）、`papers/parte2026_plane_assisted.md`（2609.25375，平面上下文辅助兼容图全局配准）、`papers/pesto2026_limited_overlap.md`（2609.18082，有限重叠结构元与形式正确性）、`papers/cab2026_correspondence_budgets.md`（2612.27150，对应预算自适应与校准风险）。结论：稳健估计/退化/可见性/平面辅助/多假设选择均是成熟方向；可直接借鉴到 D4/D5 的是**逆密度/方向归一化、连续局部一致的混合模型、双向一致性可行性检查、归一化鲁棒核/GNC**，而非把单数据集调参或训练式门控搬入。
- 2026-12-18 | arXiv API（export.arxiv.org，sortBy=submittedDate） | `all:"training-free" AND all:"image-to-point"`、`all:"training-free" AND all:"point cloud registration"`、`all:"image-to-point-cloud"` 2025-2026、`all:"2D-3D" AND all:"registration" AND all:"point cloud"`、`all:"training-free" AND all:"localization" AND all:"point cloud"`、`all:"generative" AND all:"point cloud registration"`、`all:"geometry-to-image"`、`all:"depth-conditioned" AND all:"correspondence"`、`all:"relative pose" AND all:"foundation model"` | 新检索/核对重点：GPCR 2512.09407（depth/LiDAR Match-ControlNet 生成式点云配准，需训练）、C-GenReg 2604.16680（training-free depth video→Cosmos→MASt3R）、PointVGGT 2610.11612（zero-shot multiview RGB-D + VGGT）、VGGT-CD 2605.16859（training-free VGGT 跨时间配准）、CamTrace 2612.22282（training-free image-to-3D 生成器 cross-attention 恢复 pose）、B2TFPose 2609.06726（DINOv3 training-free 物体位姿）、DRS-VPT 2609.12557（训练式 image-to-scan 基础模型）、LiV3R 2612.07129（训练式统一 LiDAR/vision transformer）、π² 2612.14862（训练式坐标回归）、ReFineR 2611.16583（粗位姿后像素级点溅射精配准）。新落盘 5 篇笔记：`papers/jiang2025_gpcr_geometry_to_image.md`、`tarimofu2026_drs_vpt.md`、`rafiaei2026_b2tfpose.md`、`breiner2026_camtrace.md`、`zhang2026_vggt_cd.md`。
- 2026-12-18 | arXiv API（id_list + 摘要核对） | GPCR 2512.09407、DSINE 2403.00712、AnyCalib 2503.12701、DeCo 2612.24222、MapAnything 2509.13414、Marigold 2312.02145、Diff²I2P 2507.06651、1AC-shift 2612.19920、Robust3R 2612.06591、RoMa v2 2511.15706 | 元数据/摘要核对；新增 5 篇简报：`papers/bae2024_dsine_surface_normal.md`、`papers/dillen2026_deco_depth_basis.md`、`papers/keetha2025_mapanything.md`、`papers/hruby2026_one_affine_correspondence.md`、`papers/khafizov2026_robust3r.md`。要点：1AC-shift 为单仿射+单目深度相对位姿闭式解但无公开代码/跨模态未验证；DeCo 为免训练低维深度基图但可能被错误位姿吸收；MapAnything/Robust3R 为训练式基础模型且无图视图/权重可得性有缺口；DSINE 可作独立 RGB 法向先验但需下载权重；RoMa v2/GPCR 为匹配/生成相关对照。

- 2026-12-18 | arXiv API（http_proxy） | `"cross-view consistency" AND "point cloud"`; `"view consistency" AND registration`; `"render-and-compare" AND registration`; `"bidirectional" AND "point cloud registration"`; `"visibility" AND "point cloud registration"` | 命中但未发现可直接替代 SwapView-TF 的新论文；相关已有笔记：GPCR(2512.09407)、C-GenReg(2604.16680)、mutual_observation2026_multirobot(2611.26276)；无新增单独落盘（不凭标题精读）。
- 2026-12-20 | arXiv API (export.arxiv.org, 无proxy) + 本地 research-wiki | 查询式：`all:"instance" AND all:"image-to-point-cloud"`、`all:"object" AND all:"image-to-point-cloud" AND all:"registration"`、`all:"instance" AND all:"point cloud registration"`、`all:"SAM" AND all:"point cloud registration"`、`all:"instance-aware" AND all:"registration"`、`all:"open-vocabulary" AND all:"point cloud" AND all:"registration"`、`all:"segmentation" AND all:"image-to-point-cloud"`、`all:"object-level" AND all:"image-to-point"`、`all:"semantic" AND all:"image-to-point-cloud" AND all:"registration"`、`all:"SAM 3" OR all:"Segment Anything with Concepts"`、`all:"instance field"`、`all:"image-to-point-cloud"` 2026 等 | 新落盘 11 篇笔记：`carion2025_sam3_concepts.md`、`jiao2026_g2ia_instance_aware.md`、`chen2026_prose_trainingfree.md`、`wang2024_zeroreg.md`、`yu2024_miret.md`、`zhang2024_3dfmnet.md`、`warrier2026_crossweave.md`、`wu2025_consistent_instance_field.md`、`xie2024_sg_pgm.md`、`chen2026_opensga.md`、`wu2026_sam3_concept_maps.md`（均为摘要+元数据级，未抄未核对全文数字；arXiv 搜索原始结果 `output/freereg_instfield/lit/arxiv_search.json`）。结论：实例/对象级跨模态检索与场景图配准/多实例 3D 配准已有学习式先例；`instance field` 作为连续概率表示已有动态场景工作但非配准；training-free、单帧 RGB→无色点云、结构与实例场互补的连续场仍是空白候选。- 2026-12-20 | arXiv API (export.arxiv.org, 无proxy) + 本地 research-wiki | 查询式：`all:"instance" AND all:"image-to-point-cloud"`、`all:"object" AND all:"image-to-point-cloud" AND all:"registration"`、`all:"instance" AND all:"point cloud registration"`、`all:"SAM" AND all:"point cloud registration"`、`all:"instance-aware" AND all:"registration"`、`all:"open-vocabulary" AND all:"point cloud" AND all:"registration"`、`all:"segmentation" AND all:"image-to-point-cloud"`、`all:"object-level" AND all:"image-to-point"`、`all:"semantic" AND all:"image-to-point-cloud" AND all:"registration"`、`all:"SAM 3" OR all:"Segment Anything with Concepts"`、`all:"instance field"`、`all:"image-to-point-cloud"` 2026 等 | 新落盘 11 篇笔记：`carion2025_sam3_concepts.md`、`jiao2026_g2ia_instance_aware.md`、`chen2026_prose_trainingfree.md`、`wang2024_zeroreg.md`、`yu2024_miret.md`、`zhang2024_3dfmnet.md`、`warrier2026_crossweave.md`、`wu2025_consistent_instance_field.md`、`xie2024_sg_pgm.md`、`chen2026_opensga.md`、`wu2026_sam3_concept_maps.md`（均为摘要+元数据级，未抄未核对全文数字；arXiv 搜索原始结果 `output/freereg_instfield/lit/arxiv_search.json`）。结论：实例/对象级跨模态检索与场景图配准/多实例 3D 配准已有学习式先例；`instance field` 作为连续概率表示已有动态场景工作但非配准；training-free、单帧 RGB→无色点云、结构与实例场互补的连续场仍是空白候选。- 2026-12-20 | arXiv API (export.arxiv.org, 无proxy) + 本地 research-wiki | 查询式：instance/image-to-point-cloud、object/image-to-point-cloud/registration、instance/point-cloud-registration、SAM/point-cloud-registration、instance-aware/registration、segmentation/image-to-point-cloud、object-level/image-to-point、semantic/image-to-point-cloud/registration、SAM 3/Segment Anything with Concepts、instance field、image-to-point-cloud 2026 等 | 新落盘 11 篇摘要级笔记：`carion2025_sam3_concepts.md`、`jiao2026_g2ia_instance_aware.md`、`chen2026_prose_trainingfree.md`、`wang2024_zeroreg.md`、`yu2024_miret.md`、`zhang2024_3dfmnet.md`、`warrier2026_crossweave.md`、`wu2025_consistent_instance_field.md`、`xie2024_sg_pgm.md`、`chen2026_opensga.md`、`wu2026_sam3_concept_maps.md`（摘要+元数据级，未抄未核对全文数字；arXiv 原始结果 `output/freereg_instfield/lit/arxiv_search.json`）。结论：实例/对象级跨模态检索与场景图配准/多实例 3D 配准已有学习式先例；`instance field` 作为连续概率表示已有动态场景工作但非配准；training-free、单帧 RGB→无色点云、结构与实例场互补的连续场仍是空白候选。- 2026-12-20 | arXiv API metadata + novelty-check 外部评审引用（gpt-6-astra max，thread `01a293d5-ba28-7a23-a411-96fabce06191`）+ 本地 SAM3 接口核对 | 对标链：directed occlusion/instance boundary calibration (Rotter 2022; Calib-Anything 2306.02656; EdgeCalib 2310.16629; PHOSA; P2ORM)、SAM pose verification (SAM-6D 2311.15707; FoundationPose 2312.08344; FreeZe 2312.00947; MoDGS 2406.00434)、depth correlation (DepthCov CVPR2023; COMO 2404.03531; DeepFactors 2001.05049)、relation matching (Spectral GW) | 新落盘 13 篇对标笔记：`rotter2022_instance_boundary_depth_calib.md`、`calib_anything2023.md`、`edgecalib2023.md`、`phosa2020.md`、`p2orm2020.md`、`sam6d2023.md`、`foundationpose2023.md`、`freeze2023.md`、`modgs2024.md`、`depthcov2023.md`、`como2024.md`、`deepfactors2020.md`、`spectral_gw_memoli.md`（部分为 reviewer 二次引用，未独立全文核对，已标明 evidence_level；arXiv metadata 来自 `output/freereg_instfield/lit/novelty_refs_arxiv.json`）。结论：directed instance-boundary depth/pose 与 mask-projection verification 已有重要先例；不能宣称首次，需聚焦 training-free 单帧无色完整 SE(3) 的严格增量对照。- 2026-12-20 | arXiv API (export.arxiv.org) 定向 novelty queries | `SAM+pose+point cloud`, `instance mask+registration`, `silhouette+point cloud registration`, `free space+registration+image`, `object mask+pose+point cloud`, `occlusion boundary+registration`, `depth discontinuity+pose`, `instance-aware+pose estimation`, `mask+6D pose+depth`, `continuous field+registration`, `instance+pose verification`, `render+image-to-point-cloud`, `occlusion+pose estimation+mask`, `mask+consistency+pose+depth` | 多数命中既有/非同任务（SAMPro3D/SAM3D、3DFMNet/MIRETR、Pose/6D对象等）；未检索到与 directed instance-boundary ownership verification 完全同设的 training-free 单帧 RGB→无色点云全局 6DoF 工作；部分查询 429/timeout 未成功（仅能说未检索到，不等于不存在）；原始结果 `output/freereg_instfield/lit/arxiv_search.json`；Novelty-check 补充了 Rotter 2022/Calib-Anything/EdgeCalib/PHOSA/P2ORM/SAM-6D/FoundationPose/FreeZe/MoDGS/DepthCov/COMO/DeepFactors/SpectralGW 等直接对标笔记。
- 2026-12-21 | Crossref API（http_proxy）+ 本地 research-wiki 综述 | 查询式：`scene graph image to point cloud registration`、`support relation 3D scene point cloud objects`、`object-centric RGB-D registration training-free`、`human visual attention object correspondence point cloud`、`occlusion reasoning 3D scene graph registration`（原始元数据 `output/instance_observation_rethink/crossref_queries.json`） | 新元数据笔记 2 篇：`papers/vizor2026_viewpoint_invariant_scene_graph.md`（WACV 2026, DOI 10.1109/wacv61042.2026.00828）、`papers/rah3dsg2026_relationship_hierarchical_scene_graph.md`（ICRA 2026, DOI 10.1109/icra57385.2026.11696439）；同时复核本地既有：`chen2026_prose_trainingfree.md`（training-free object-level scene graph，但两侧 RGB）、`wang2024_zeroreg.md`（对象场景图消歧，但多视图彩色点云）、`sg_reg2025_scene_graph.md`/`xie2024_sg_pgm.md`（学习式场景图+语义）、`an2026_hgi2p_bridging_modalities.md`（学习式 2D/3D 区域异构图）、`jiao2026_g2ia_instance_aware.md`、`sam6d2023.md`、`foundationpose2023.md`、`freeze2023.md`。结论：场景图/对象关系/实例验证已有大量学习式或双侧 RGB 先例；未找到直接同设的 training-free、单帧 RGB→无色点云、人类观察流程架构；不能宣称首创，需以“无色目标不对称 + 架构观察流 + 解释式验证 + 严格对照”定位。
