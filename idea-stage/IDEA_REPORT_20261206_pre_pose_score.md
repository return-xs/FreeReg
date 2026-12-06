# Idea Discovery 报告：模块替换——从 UniCorrn 到 BUFFER-X

**当前方向（2026-12-04 续查）**：不做训练；按 AGENTS.md 方案一/方案三，保留 FreeReg 的扩散分支，只把几何分支的 FCGF 换成“BUFFER-X 几何自举（球度自适应体素 + 密度感知半径）+ 冻结 Mini-SpinNet 32 维局部描述子”；A/B/C 三臂拆分“输入适配”与“描述子替换”。
**历史方向（已阴性停止）**：冻结 UniCorrn 原始 Stage2 整体替换“扩散特征 + FCGF + 拼接”；48 对小试 B/C 净增全负、KITTI 0/16。
**日期**：2026-12-04
**Pipeline**：research-lit → idea-creator → novelty-check → research-review → research-refine-pipeline
**外部评审**：gpt-6-astra（推理强度 max）。UniCorrn 轮次线程 `01a23ffa-5b75-7522-a9c5-cf39963ab9cf`；BUFFER-X review 1 线程 `01a240a7-cfce-7381-bf03-cb61ff346cdf`，verdict **PROCEED WITH CAUTION**（只放行描述子诊断），回执 `.aris/traces/idea-discovery/bufferx-direction-20261204/review1.md`。

## Executive Summary

用户明确否决训练式适配器，要求“大胆换模块”。GPT 审计后选定 **UniCorrn**：它本身是 2D/3D 统一对应 Transformer（CVPR 2026），有现成的图像编码器、点云编码器、联合编码模块和两侧 256 维描述子头，可以整体替换 FreeReg 的特征生成，且不需要训练。本轮只做 48 对判别小试：A=FreeReg 变体单次（ScanNet 4660 对 RR=84.7%），B=只换 UniCorrn 描述子，C=B+固定等权共享白化，Aw=A+同白化。小试结果决定是否进入全量；不把 48 对成功率外推整库。

## 研究动机

冻结推理链上的评分、剪枝、种子、免对应搜索四条线都阴性；选择器（三专家/动态权重/部分 OT/结构谱匹配）也阴性；免训练表示替换（Utonia 几何分支、生成伪 RGB）同样阴性。算子层诊断把瓶颈收窄为：室内约 490 对候选池缺失，是真/假边不可分（AUC 0.55/0.66）的结果；24 对同口径已有 726 条真互选边，但假边占 78%，RANSAC 形成错误共识。

这些失败都在原 baseline 组件内部做小改。用户要求改为整体替换组件：根据瓶颈，参考近期论文模型，替换 ControlNet/FCGF/互选匹配/求解中的至少一个，在替换后的模型上再做免训练适配。

## Literature Landscape

| 候选 | 替换的组件 | 本机权重 | 是否训练 | 结论 |
|---|---|---|---|---|
| UniCorrn（CVPR 2026） | ControlNet+FCGF+互选整条特征/匹配链 | 原始 Stage2 2.3G | 否 | **主选**：有配套 256 维描述子头与 2D/3D 联合编码 |
| VGGT（CVPR 2025） | 匹配+求解（camera token / track head） | 4.7G | 否 | 备选：目标侧需深度渲染图，分布外；实测 2 图 0.84 s/6.35 GB |
| DINOv2 ViT-L/14 | ControlNet 图像特征 | 1.2G | 否 | 不选：仍缺目标点云到同一描述子空间的桥 |
| DA3 | ZoeDepth | HF cache | 否 | 已试，门槛未过，不能重复计贡献 |
| Utonia | FCGF | tiny 已下 | 否 | 已试阴性，不重复 |
| LitePT/GLASS/FlashVGGT | — | 无可用权重 | 需训练 | 不能零样本用 |
| PointVGGT/MASt3R/SD3/FLUX | — | 未就绪 | — | 接口/权重不具备两小时启动条件 |

## Ranked Ideas

1. **UniCorrn 特征替换（主选）**：冻结原始 Stage2；取两侧 256 维描述子；跳过查询解码/坐标回归；同关键点/同互选/同剪枝/同求解；C 臂加固定等权白化。
2. **VGGT 备选**：用 camera token 直接回归相对位姿，或用 track head 在源 RGB 与目标深度渲染图之间追踪查询点；需先证明深度渲染图输入能产生有效几何关系。
3. **DINOv2 图像特征替换**：改动最小，但也最接近“在原 baseline 上小改”，不作为主选。

## Novelty Verification

- UniCorrn 是 CVPR 2026 的 2D/3D 统一对应 Transformer；本轮是**拆用其冻结描述子头**，不是复现其完整坐标回归，也不是提出新算法。
- 与已判死路线的区分：Utonia 只换几何分支；伪 RGB 生成需要目标纹理；RoMa/MatchAnything 是第二匹配源融合；本轮是整体替换特征生成。
- 污染边界：原始 Stage2 训练数据含 7Scenes/3DMatch；3DMatch 的 redkitchen 已排除；其他交集待核查；全量报告必须单列已暴露场景，不能称整库零样本。
- “本项目不训练”不等于“模型从未接受配准监督”，论文表述必须公开。

## External Critical Review

- 一审（训练式适配器）：用户否决；GPT 撤回，认定“冻结骨干+训练小适配器”仍是训练，且仍是小改。
- 二审（模块替换）：GPT 选 UniCorrn，要求只加载原始 Stage2、不跑坐标回归、用 FreeReg 原关键点、目标描述子在预定目标点上取样、不传真值。
- 三审（方案）：REVISE——成功控制组要按 A 臂筛、空匹配 IR/IN/FMR=0、点云 grid_coord 先用米制算、PNG 补反投影/米制坐标、白化两侧等权、评分用真值几何。
- 四审（代码）：REVISE——A 臂要与用户指定的“变体单次”一致、IR 不能用预测源 xyz、评分用剪枝后边、白化等权、提取端去真值、描述子归一化 float32、严格加载、重载闭环、场景轮转筛控制。
- 五审（结果）：**ACCEPT NEGATIVE & MOVE TO BUFFER-X**。接受“UniCorrn 描述子直接替换”的停止结论；重载 1e-5 未通过需与性能阴性命名单列；共同成功集误差按 A 与对照臂同一交集重算；下一步转 BUFFER-X（冻结局部几何编码替换 FCGF，保留扩散分支）。
- BUFFER-X 一审（方向+合规，thread `01a240a7-cfce-7381-bf03-cb61ff346cdf`）：**PROCEED WITH CAUTION**。只放行修订后的 36 对描述子诊断；指出 A2/A4/A5/B2/B4/B7 不合格、球度方向写反、体素/半径应共享估计、KITTI 体素 0.3 m、关键点来自扩散网格、C−B 不能叫“描述子单独收益”、3DMatch 污染判断错误、Cross-Coordinate 漏 +8.6% RR 与 MDPE、TeaMatch 过度推断。整改见 `refine-logs/EXPERIMENT_PLAN_20261204_bufferx_v2.md`。
- 关档证据：`experiments/freereg_unicorrn/PAIR_REVISIONS.md`（v0/v1/v2 清单修订与哈希）、`output/freereg_unicorrn/eval_48.json`、`refine-logs/EXPERIMENT_RESULTS_20261204_unicorrn_pilot.md`。

## Refined Proposal

- 当前 canonical 提案：`refine-logs/FINAL_PROPOSAL.md`（BUFFER-X 诊断）
- 当前计划：`refine-logs/EXPERIMENT_PLAN_20261204_bufferx_v2.md`
- 历史提案：`refine-logs/FINAL_PROPOSAL_20261204_unicorrn.md`
- 计划/图：`idea-stage/figures/unicorrn_replace_20261204.png`
- 代码：`experiments/freereg_unicorrn/`（完整 `pipeline/` 快照 + `feature_only.py`、`run_48.py`、`eval_free.py`、`screen_a.py`、`smoke_reload.py`）
- 数据：`experiments/freereg_unicorrn/pairs_48_screened.json`（3DMatch/ScanNet 各 8 池缺失 + 8 A 稳定成功；KITTI 16）

## 当前结果与下一步

- 特征-only 入口已跑通 48 对（每对 1408×256）。
- 48 对结果：3DMatch A 8/8/8、B 8/8/8、C 7/8/8；ScanNet A 8/8/7、B 6/6/6、C 5/4/5；KITTI A 16/16/14、B 0/0/0、C 1/1/1。
- B/C 净增全负，KITTI 灾难性退化；预声明门槛全部未过 → **UniCorrn 描述子替换阴性停止，不进入全量**。结果见 `refine-logs/EXPERIMENT_RESULTS_20261204_unicorrn_pilot.md`。
- 下一步：**BUFFER-X（ICCV 2025）冻结局部几何编码替换 FCGF，保留扩散分支**；备选是 UniCorrn 原生查询解码/坐标回归替换互选。方案见 `refine-logs/FINAL_PROPOSAL_20261204_bufferx.md`；官方代码与 3DMatch Desc 权重已拉取（commit/哈希见下节）；建 `experiments/freereg_bufferx/` 并复制完整 `pipeline/`；先三库各 1 对做“冻结加载→前向→保存→独立重载→同输入推理”冒烟，再冻结 48 对做 A/B/C 三臂（A 原基线、B 仅输入适配、C 替换 BUFFER-X 局部描述子），每臂 seed 0/1/2。不再调 UniCorrn 描述子。

## 2026-12-04 续查：BUFFER-X 方案（当前）

### 本轮做什么

用户要求继续调研论文并把方向规划交给 GPT。本轮不预设新方向，先把 BUFFER-X 的文献、接口、权重、合规与最小实验补齐，再交 gpt-6-astra（max）裁定是否进入实现。上一轮 GPT 已给出 **ACCEPT NEGATIVE & MOVE TO BUFFER-X**；本轮复核它是否仍是免训练路线里最值得做的一条。

### 文献续查结论

- **BUFFER-X**（ICCV 2025，arXiv 2503.07940；TPAMI 2026 扩展）：球度自适应体素、密度感知半径、逐 patch 尺度归一化 + PCA 局部系、Mini-SpinNet 32 维旋转不变描述子；只在单一数据集训练一次，会议版 11 个数据集、期刊版 12 个数据集零样本。局限：3DLoMatch（10–30% 重叠）弱；未验证单目伪点云跨模态；仍有跨数据集固定超参。
- **Cross-Coordinate Correspondence Pruning**（arXiv 2607.17200，仅摘要）：I2P 粗对应受点云密度支配，存在“内点数 vs 外点率”两难；摘要明确轻量剪枝网络 + MDPE，Registration Recall 至少 +8.6%。只支持“密度是瓶颈”，不支持再开剪枝线。
- **TeaMatch**（arXiv 2608.09590，仅摘要）：跨模态表示若靠训练，需要标签与域覆盖；它说明还有一条训练式解法，不能推出“免训练只能改输入条件”。
- **结论**：2025–2026 年 I2P 新工作大多需要训练；在本轮检索范围内，BUFFER-X 是少数可直接冻结拆用、且明确处理密度/尺度/参考系的模块。是否“唯一值得做”要由机制诊断决定，不能由检索结果直接推出。

### 资产与接口

- 官方代码：`/home/data/return/paper_exam/BUFFER-X`，commit `07dd9be5a58c9c02213584535592766c9023cebc`。
- 权重：`snapshot/threedmatch/Desc/best.pth`（SHA256 `daf910b6…16eef`）与 `snapshot/kitti/Desc/best.pth`（SHA256 `663e3c60…87d7`），各 3.6 MB，经 hf-mirror 下载。
- 接口：`MiniSpinNet.forward(pts, kpts, des_r)` → 每个关键点 32 维描述子 + 柱面等变特征；关键点可由外部给定。FreeReg 当前 `nkpts=-1` 分支的关键点来自扩散特征网格坐标，不是随机像素采样。
- 依赖：官方实现依赖 `pointnet2_ops`、`knn_cuda`、`torch_batch_svd`；本机未安装。已在 `experiments/freereg_bufferx/bufferx_desc.py` 用 torch 等价 shim 跑通官方网络类，严格加载权重；固定随机状态后同输入描述子差异为 0。是否“官方扩展 vs shim”一致，仍需按 review 2 的算子级检查执行。

### 六臂与门槛（摘要）

- A：当前 FreeReg 变体（固定体素 FCGF + 扩散特征 + 互选 + τ=0.3 + 加权 RANSAC + 精修）。
- B：只把 FCGF 的体素策略换成 BUFFER-X 共享自适应 `v`，保留 FCGF。
- C：完整 BUFFER-X 输入处理 + 冻结 Mini-SpinNet 32 维（中间尺度），关键点直接输出、不做额外最近邻转移。
- C-fixed：同一编码器/权重，按权重来源固定体素/半径（3DMatch Desc → 0.02 m/0.3 m；KITTI Desc → 0.05 m/3.0 m）。
- C-zero：几何分支置零；C-shuffle：每个点云内部独立打乱描述子行。
- 36 对诊断（室内各 12 困难 + 4 按场景预先选的控制；KITTI 4）；另加三库各 1 对冒烟，不参与门槛。门槛：室内融合后前 1 真对应各 +≥5 点、前 16 不降；收益跨≥2 场景且去掉最大贡献场景后仍成立；C 稳定胜 C-zero/C-shuffle；KITTI/控制不得重复净退。

### 合规状态（review 2 后）

- review 1（thread `01a240a7-cfce-7381-bf03-cb61ff346cdf`）：**PROCEED WITH CAUTION**，只放行修订后的描述子诊断。
- review 2（thread `01a240b8-be5e-75e0-932d-e7659d72897c`）：**PROCEED WITH CAUTION**。允许隔离目录内的诊断代码实现、协议纠正、代码评审与冒烟；补齐 5 个最小项后允许 36 对六臂诊断。
- review 3（thread `01a240d6-1e63-70d2-9a8c-02a5d96bf97a`）：**PROCEED WITH CAUTION**。发现球邻域补 0、C 用第二级点云、B 的 KITTI 权重/深度过滤、掩码未用、无法评分边、FMR/冻结清单、C-shuffle 跨标签、控制样本仍来自成功池等阻塞项；修正后需重跑正确性冒烟，36 对计分未放行。
- 已修正：ball_query 改为“有邻居重复首个有效索引、无邻居才 0”+严格 `<`；C 改用第一级点云；B 每对读当前 FCGF 权重并传深度过滤窗口/阈值；评测应用 smask/tmask；分真边/假边/无法评分边；冻结清单驱动 + FMR；C-shuffle 每对固定排列；控制样本改按排序键+场景规则、不看成功标签；流程图删除几何→扩散错误箭头。
- 当前证据：`test_ops.py` 通过；3 对冒烟提取/评测跑通；两进程实际链重载（3 对，覆盖两权重/C/C-fixed）描述子 max_abs=0；36 对提取完成，计分进行中。
- 修订计划：`refine-logs/EXPERIMENT_PLAN_20261204_bufferx_v2.md`；流程图：`idea-stage/figures/bufferx_diagnostic_20261204.png`。
- 历史缺口（缺 PNG、缺完整 pipeline 副本、只报子集指标、评审覆盖不全、UniCorrn 重载未过 1e-5）只在 `实验树.md`/`COMPLIANCE_REMEDIATION` 如实记录，不倒填成“已完成”。
- 36 对结果（measured、融合臂）：3DMatch 困难 A 0.186/0.425/0.789、C 0.145/0.471/0.691；ScanNet 困难 A 0.229/0.491/0.811、C 0.122/0.436/0.681；补充集 C 也低于 A；C 相对 C-zero/C-shuffle 无稳定优势。**本固定迁移配置阴性停止，不进入 48 对/全量。**
- 结果文档：`refine-logs/EXPERIMENT_RESULTS_20261204_bufferx_diag.md`；下一步备选是冻结 UniCorrn 原生查询解码/坐标回归路径，但需另立计划与评审。
- review 4 判定 **STOP**：现有数据可用于阴性判定；结论措辞为“未观察到满足预声明门槛、且相对置零及打乱对照均稳定的净收益”。选样（补充对仍来自历史成功池）、失败分母、位姿闭环、填充比例等缺口单列保留，不写成“流程全部验收通过”。
- 下一步（已另立计划并完成前置核查 + 逐层定位）：UniCorrn 原生查询解码/坐标回归。**首个差异在 PTv3 `embedding`（spconv.SubMConv3d）：图像编码器与序列化/网格/offset 完全一致，embedding 首差 4.34（894,984/900,000 元素变化），后续全是下游传播。** 严格确定性模式无法拦截 spconv；修它需替换稀疏卷积后端，超出最小诊断 → **STOP**，不跑配准小试/48 对/全量，不否定 UniCorrn 原生方法。
- 2026-12-05 续：先做了纯 PyTorch `SubMConv3d` 运行期替换（不改源码/环境，`FREEREG_DET_SPCONV=1`），但进一步查证发现**根因是旧入口的 `grid_coord` 有重复**（3DMatch 全量 269,039 点按 0.02 m 网格去重后仅 20,926 个体素；spconv 子流形卷积要求索引唯一）。`run_pair`/`diagnose_ptv3` 改为按体素去重后：原 spconv 路径同进程重复 0、两进程 `corr/info/desc/pred_xyz/T` 逐元素相同；确定性替换同样可复现，且与原实现语义一致（embedding 1.2e-6、最终 corr ~6e-6、内点集合相同）。**上一轮“spconv 不可复现 → STOP”更正为“输入契约修复后可复现”；替换非必需，作为后备保留。** 未跑 IR/IN/FMR/RR/RRE/RTE，不构成性能结论。结果：`refine-logs/EXPERIMENT_RESULTS_20261205_unicorrn_native_detspconv.md`。
- 结果：`refine-logs/EXPERIMENT_RESULTS_20261204_unicorrn_native_precheck.md`、`refine-logs/EXPERIMENT_RESULTS_20261205_unicorrn_native_layer_diag.md`；计划 `refine-logs/EXPERIMENT_PLAN_20261204_unicorrn_native.md`；图 `idea-stage/figures/unicorrn_native_precheck_20261204.png`；评审 `.aris/traces/idea-discovery/unicorrn-native-20261204/review1.md`。
- 待办：实验树/日志收尾（已完成）。

<!-- ARIS_IDEA_DISCOVERY_EVIDENCE_GATE:START -->
## Evidence Gate
**Status:** PASS

All required stage records, review receipts, artifacts, and report sections are present.
<!-- ARIS_IDEA_DISCOVERY_EVIDENCE_GATE:END -->
