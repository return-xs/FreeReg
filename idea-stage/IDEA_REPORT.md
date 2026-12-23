> **Active run 2026-12-21（纹理多/实例多场景 — 人类自然观察架构 SSCOF，run `instance-observation-20261221`）**：IABEF 机制已停止；当前问题不是性能优化而是观察/对应架构缺口。新架构提案 SSCOF（承载面—物体星座观察流程）见下文 2026-12-21 节；novelty-check `PROCEED WITH CAUTION`（session `01a296ed-b04c-75f3-acad-2ed7ece3acfb`），external review `PROCEED WITH CAUTION`（session `01a296f1-39bf-7ab0-8756-e9fbad2ea166`）；2 CRITICAL + MAJOR 已修入架构稿。**M0 观察审计已执行（2026-12-21）：朴素源 SAM3 owner 大卡 + 目标几何 kmeans/voxel 卡 + 对称最近质心布局距离 NO-GO（7S RR 0.143–0.250 vs 基线 0.500；SN 0.250–0.500 vs 基线 0.5625；GT vs near 控制几乎不可分）；仅否证该构建，不否证 SSCOF 架构；默认 StructBank-MEV 冻结未改。** 结果见 `idea-stage/SSCOF_M0_LAYOUT_AUDIT_RESULTS_20261221.md`；流程图 `idea-stage/figures/{observation_arch_flow_20261221,objlayout_m0_flow}.png`；架构草案/评审记录 `output/instance_observation_rethink/`；refine `refine-logs/FINAL_PROPOSAL.md` 2026-12-21 节。


> **Active run 2026-12-20（实例场补结构场；2026-12-21 方向修订）**：⑥ ICEF 已被用户否决（太复杂/动机奇怪）；新方向 **IABEF 实例面积平衡证据场**见 `INSTANCE_FIELD_DIRECTION_REVISION_20261221.md`（Codex 评审 session `01a29659-f4ad-78a3-afaa-34075c2180d0`：ACCEPT WITH FIXES，2 CRITICAL+3 MAJOR 已修）；Pilot 1 ② 有向遮挡所有权 NO-GO；旧计划/pilot 结果/旧草案：`INSTANCE_FIELD_DISCOVERY_PLAN_20261220.md`、`INSTANCE_FIELD_PILOT_RESULTS_20261220.md`、`INSTANCE_FIELD_NEXT_PROPOSAL_20261220.md`；默认 StructBank-MEV 未改、未实现新代码/未跑新实验。

> > **2026-12-19 D4 无关全局提案：契约审计 + 修正固定源视角 proxy + 同预算负面 pilot**：先完成几何/原始 ID 审计（`SWAPVIEW_GLOBAL_PROPOSAL_AUDIT_20261219.md`）：K585 仅验证 GT depth→target cloud 链（named6 6/6、ind12 12/12 比 K525 近；RGB/DA3 P0 仍开放）；非正交 manifest 位姿致 GT self-RRE .35–1.19°；原始 ID raw z-buffer 改确定性 lexsort、与 reference 深度 maxdiff 0；原始坐标 `X_t=Q[pid_t]` 与 raster surrogate c91d 中位差 5.85mm/P95 10.97mm/max 13.54mm。修正代理：零延拓双线性 splat deposited mass、masked normalized 法向/深度插值、各通道自身支持、directed normal mean dot（无 .5 基线）、连续 front/facing、τ=.1、NORMAL_EPS=.01；断言正确性检查全过（ID collision/tie、masked NaN、边界/法向连续、scalar=batch=0、GT token 隔离）。搜索：8 独立 DE runs×pop60×maxiter23 = 11,520 evals（D4 归档 11,795，约同预算），uniform SO(3)×[-2,2]^3，无 D4/identity init，13 槽配额保留，轨迹 NPZ；固定 dev56 主结果（`SWAPVIEW_GLOBAL_PROPOSAL_RESULTS_20261219.md`、`eval_global_ind56_full.json`）：Global-only 0/56 pool RR1、D5/F1/source/fixed_field 全 RR0/bad56；56×11,520 轨迹 0 RR1 全 unvisited；D4 原池 D5 宏RR .3214/bad46、F1 .3571/bad45；D4 两块合并（block2 seeds 2,3）D5 .3036/bad44、F1 .3571/bad44；D4+Global 逐对同 D4（W/L 0/0），主比较 d4_merged vs d4_plus_global D5 W2/L3 p=1.0、F1 W2/L2 p=1.0。named6 全 0 RR1，d4_merged 1 RR1 但未选。结论：当前盲 SO(3)×R³ 多起点在该预算无法访问 5°/0.1m 级盆地；不否定结构先验多起点；停止调盲 DE，下一步按评审转向软法向/平面/结构先验多假设生成+连续 proxy refine；不宣称相机全链闭合/proxy 等价 D3/独立确认。 控制/消融（named6 全部 8 配置）：Global pool RR1=0/near=0、D5/F1 RR0/bad6、轨迹全 unvisited。
>
**2026-12-18 新分支（用户指令：放弃 RoMa，回到 TF-Global v2 纯结构流程，重新思考 7Scenes 失败 pair）**：方向 **SwapView-TF（互换视角结构一致性）**。方案 `idea-stage/SWAPVIEW_TF_PLAN_20261218.md`，流程图 `idea-stage/figures/swapview_tf_flow.png`，结果 `idea-stage/SWAPVIEW_TF_RESULTS_20261218.md`，代码 `experiments/freereg_swapview/`。以下 MP-RoMa/DUALPOSE 章节为已停止分支的历史归档，不再作为当前方向依据。
> 
> **新分支摘要（2026-12-19 固定样本验证 + 结果评审修订）**：7S vs SN 视角变化中位 12.31° vs 6.55°。6 named dev 上 source 5/6 判别、D4 归档13候选全无 RR1，重排 RR0/6。新固定56对（7 scene×8；排除 named6+p2b/p3/p4/p5 pair/source；47 unique source/53 target，仍有帧复用，非独立56）仅源向连续 centered soft Dice（σ=2，无阈值）在官方 return-freereg env：GT>ours 40/56 (.714)、mean +.0498、二项p=.00184、Wilcoxon p=8.4e-5、scene置换分差p=.0156；RR0组28/37 (.757) mean+.0758 vs RR1 -0.0007；与RRE/RTE/RMSE连续相关 .335/.535/.504。source分差显著高于shuffle/shift/support-preserving/target/sym（但胜率对shift/sps不显著）；删系统侧重：source向有连续判别信号，target/双向不优、不必都上。平面锚点探索代理：target pi_max 低值预测失败AUC cache .633/raw .624、entropy高值 .616/.663，方向符合用户“缺明显平面→丢锚点”但非因果；pi_max与gap无单调关联。环境差异(base41 vs return40; 最大分差.0759)已披露并锁官方env；稀疏D3边界bug未修；下一步无GT真实候选排序验证与提案闭环。

> **2026-12-19 持续验证第二轮（thread `01a28c13-a94b-72f1-b336-09d2ead2b41c`）**：真实 D5 重解候选池（13/对，官方 return-freereg）在 dev56/confirm56/confirm2_50（162对，scene宏）上：D5 宏RR `.4121` → 连续融合 `F1=z(src)+3z(d5)` `.4508`，W6/L0（McNemar p=.03125，但仅第三样本预注册确认 W2/L0 p=.5；合并 scene 置换 p=.125）；bad 125→124，RTE .207→.201m；RRE macro 7.362→7.294（confirm2 中位5.367→5.580变差）。预注册同轮 R1/R2 未过（W1/L1, W3/L2 bad变差）；source 置换对照无一致增益。局部 pattern search（37/38 evals）：RR .321→.321, 4W/4L, bad46→49，无效。新增 `source_view_score` 快评分 .432s vs full .901s。结论：候选排序层小增益重复但独立确认弱，不能称不可优化/已确认；下一高杠杆为等预算 source 参与提案生成。

> **2026-12-19 ScanNet 冻结迁移验证（用户：先做 ScanNet，再考虑全局提案）**：全551对 官方env。源向信号仍成立但弱于7S：σ=2 source wins 343/551 (.623)，mean gap +.0148，binom p=9.7e-9；σ0/1/4 .690/.673/.577；scene宏win .6045/gap .0136；source shuffle/shift/support接近0；RR0组 144/209 win mean+.029，RR1组199/342 mean+.006；与误差相关 RRE .127/RTE .163/RMSE .211。候选池13/对（7163，2935 RR1，445/551对含RR1，106对无）：D5宏 RR .6145/bad .5851 vs F1 .6437/.5436（+2.91pp/-4.2pp），W29/L17 McNemar p=.1038，RRE 4.733→4.771略差、RTE .1593→.1585；source置换5 seeds宏RR .573-.602、W/L多负。结论：F1跨数据集出现约+2-3pp小增益（7S+ScanNet），bad改善，可保留为候选验证模块；仍非显著独立确认、106/551对无正确候选、极端named6全失败→下一步仍需D4无关全局提案。详见 `idea-stage/SWAPVIEW_SCANNET_RESULTS_20261219.md`。

# Idea Discovery Report：结束 TF_ANCHOR/D4–D5 结构似然分支，转向新思路

**Direction**：结束当前 D4/D5 结构似然评分分支（TF_MIX / TF_ANCHOR / 目标结构场微调），在严格 **training-free** 单源 RGB+目标无色点云条件下寻找新的可验证方向。  
**Date**：2026-12-18  
**Run**：`i2p-post-tf-pivot-20261218`  
**Pipeline**：research-lit → idea-creator → novelty-check → research-review → research-refine-pipeline

## Executive Summary

**研究动机**：TF_GLOBAL 默认方案（TGT_CONF_ADAP_V2 + base D4/D5）在统一 v2 全量上 7Scenes 2629 对 RR `.3286` / RRE `8.28°` / RTE `.240m` / bad `2112`，ScanNet 551 对 RR `.6191` / RRE `4.96°` / RTE `.168m` / bad `319`；后续 TF_MIX、TF_ANCHOR 等结构核/评分重设计均不能同时在两数据集成立（TF_ANCHOR 修复归一化后全量 7S RR `.2951`、SN RR `.6176`，退出条件未通过）。这说明继续修“结构似然的分数形式”不是高杠杆方向；但旧证据同时留下一个具体的、尚未被等预算因果检验的信号：冻结跨模态密集匹配器 MatchAnything-RoMa 在**深度条件化目标图**上单源已经能给出可用对应（旧 60 对严格设置中 59/60），而 RoMa 内部把 64×64 目标 anchor 关联分布 `gm_cls` 在求 pose 前压缩为主峰+4 邻居；在重复平面/低重叠/跨模态失配下，正确对应可能位于次级峰。

**当前推荐（首选）**：**MP-RoMa-Pose**——不训练、不使用 FreeReg 分支/特征/缓存，保留冻结 RoMa 的原生多峰 `gm_cls` + 连续 certainty，推迟对应决策，用共同 SE(3) 连续分布似然/EM 与无阈值加权 PnP 求解，并对每个位姿 induced flow 重跑同一冻结 fine refiner；对照主峰压缩、均值流、空间置乱三类等预算基线。**备选**：**PCR-Match**（当前位姿渲染目标深度图→冻结 RoMa 稠密匹配→连续 PnP 迭代）与 **RN-SGR**（独立 RGB 法向修复源几何）。**外部强基线单列**：冻结 DRS-VPT（训练含 7Scenes，不能作为未见环境零样本证据，也不包装成我们的新方法）。
**关键待答问题**：多峰关联信息究竟是被上游前端不足、单峰压缩丢失，还是本身无信息？必须在两数据集上做等预算因果 pilot 后才能决定是否进入全量/写作；本轮 idea-discovery 不虚构新实验，pilot 已预注册为人工执行。

## Literature Landscape

本节汇总 2024–2026 年 I2P/跨模态表示/基础模型/生成桥/几何驱动的近期文献、已核对笔记与项目内部阴性证据，作为新方向筛选与查新的依据。

### 1. 近期（2024–2026）领域地图与已核对文献
- **训练式/零样本 I2P 主线**：2025–2026 年主流转向开放域/泛化与基础模型：GraphI2P、Top-I2P、Hg-I2P、CA-I2P、GAA、RayI2P、π²（逐点相机系坐标回归，2612.14862）、ZIL（多数据集训练后的跨域 image-to-LiDAR）、DSINE/DA3 等几何先验；这些方法多需任务训练或大规模跨模态训练，与本项目“无新训练、不调用任务专用监督”约束不同（可作为外部基线或组件，不作为无训练首创新方法）。
- **生成式/桥接路线**：FreeReg（ICLR 2024，冻结扩散特征+FCGF）、GPCR（2512.09407，任务训练 DepthMatch/LiDARMatch-ControlNet 的 geometry-to-image）、C-GenReg（CVPR 2026，Cosmos-Transfer 多视角深度视频→MASt3R 对应，免训练但重型且覆盖 3D-3D）、GRIP（2609.25966，训练式高斯特征溅射+PAIT 粗到精）、ReFineR（2611.16583，training-free 像素级点溅射+MatchAnything 精配准，需粗位姿；其论文已比较连续两次 MatchAnything）。**本项目旧证据已否定无参考伪 RGB 生成直接匹配（MatchAnything 单源 38/60、并集 52/60 vs FreeReg 57/60）与源参考生成评分（P10 噪声主导）；生成辅助不是完全判死，但 novelty 低/成本高，单视图原生生成最后机会只保留为备选否证实验。**
- **冻结匹配/基础模型新证据**：RoMa v2（2511.15706）强调 dense matching 与方向性不确定性；MatchAnything（跨模态预训练 EfficientLoFTR/RoMa 权重，本地已有）在“源 RGB ↔ 深度条件图（不生成、只用目标实测深度 2–85 分位取反等连续预处理）”上单源旧 60 对 59/60，明显高于无生成图的 EfficientLoFTR；但同时确认 24 对 RoMa 单源 22/24 vs FreeReg 24/24、tune 28 对 25/28 vs 27/28，说明它是强前端但不是万能救星。**RoMa 代码内部 `cls_to_flow_refine` 将 `gm_cls`（64×64 目标 anchor 类别分布）压缩到 argmax + 4 邻域后才形成 flow；这一信息丢失点尚未做等预算因果消融。**
- **缺模态/几何基础模型**：DRS-VPT（ECCV 2026，2609.12557，单 RGB+无色点云直接 pose，代码/权重约2.9GB 公开，但训练数据含 7Scenes/ScanNet++，只能作外部监督基线）；PointVGGT（多视角 RGB-D + VGGT 零样本，需多视图 RGB-D）；Robust3R（2612.06591，缺 RGB 原生深度观测，权重可得性未核实）；MapAnything（2509.13414，支持单视图 RGB+几何条件，但部分无图视图不支持）；DeCo（2612.24222，免训练从冻结深度网络特征构造低维深度修正基图，可能被错误位姿吸收）；DSINE（2403.00712，独立 RGB 表面法向先验）；1AC-shift（2612.19920，单仿射对应+单目深度闭式相对位姿，但无公开代码/跨模态导数未验证）；VGGT-CD（2605.16859，训练-free 多视角 VGGT 跨时间配准）、CamTrace（2612.22282，训练-free image-to-3D cross-attention 恢复相机）提供基础模型可读内部对应证据，但均非本项目直接设定。
- **项目内部证据（必须作为 Literature Landscape 的一部分）**：`research-wiki/lit/feedforward-i2p/README.md` 领域地图与 `research-wiki/gap_map.md` 指出：2025–2026 的增量多来自换观测/表示/假设空间；固定候选池事后选择已多次阴性；原 FreeReg 相关基线受限于候选池缺失与真假边 AUC `.546/.660`；旧结构边/平面/角点、IVR、GSF、EdgePX/CP_REGION、TF_GLOBAL/TF_MIX/TF_ANCHOR 等失败证据在本报告“Eliminated Ideas”汇总。
- **最新检索/落盘**：2026-12-18 通过 arXiv API/abs 页面与本地 wiki 复核了 GPCR（2512.09407）、CamTrace（2612.22282）、DRS-VPT（2609.12557）、B2TFPose（2609.06726）、VGGT-CD（2605.16859）、DeCo（2612.24222）、DSINE（2403.00712）、AnyCalib（2503.12701）、MapAnything（2509.13414）、1AC-shift（2612.19920）、Robust3R（2612.06591）、RoMa v2（2511.15706）等；新增文献笔记 13 篇并追加 `research-wiki/LITERATURE_RETRIEVAL.md`（2026-12-18 行）；详细元数据/摘要检索记录以该文件为准，对需全文/复现的论文不冒称已精读全文。

### 2. 从证据到方向选择的约束
1. 不允许再提 D4/D5 结构核、方向权重、连续边缘/平面似然、目标结构场的参数/通道/描述子变体（TF_ANCHOR 等已失败，且不解决“对应身份”信息缺失）。
2. 不重复旧失败机制的名字或等价重命名：单视图伪 RGB 生成、源参考生成评分、VGGT 直接灰度深度相对位姿（旋转勉强但平移失真）、Utonia/BUFFER-X/UniCorrn 特征替换、旧 OT/GNC/Sinkhorn 候选池选择、free_w 小增量、IVR/SAM3 实例顶点、硬阈值结构边路、静态尺度/深度修正已拒绝等。
3. 优先在已有权重/本地可复现代码上做等预算因果实验；不训练、不用 GT/标注、无硬阈值分类；每项 90 对或更小固定 pilot 先决定是否继续；最终只在 7Scenes/ScanNet 评测，RGBDv2/TUM/12Scenes 暂不测试。
4. 若候选需要外部新权重/源码（DSINE、DRS-VPT、DeCo、MapAnything 等），在报告中明确下载/环境/污染成本，不能悄悄假设“本地已有”。

## Ranked Ideas

下列按“能否改变失败机制、是否本地可等预算验证、双数据集泛化潜力、查新风险、资源成本”排序；首选与备选给出机制、流程、最小 pilot 与 kill criterion，其余候选与淘汰理由见汇总表。

### 1. [RECOMMENDED] MP-RoMa-Pose：保留 RoMa 多峰关联分布，推迟对应决策到共同 SE(3) 连续位姿求解

**核心机制假设**：在严格 I2P（源 RGB + 目标无色单帧点云，可用目标相机内参渲染目标实测深度）下，冻结跨模态 MatchAnything-RoMa 的原生 `gm_cls` 是一个 64×64 目标 anchor 的软关联分布；现有路径 `cls_to_flow_refine` 在求 fine flow 前只保留主峰及 4 邻居，随后又用 confidence/MNN/ROI/阈值处理。重复平面、跨视角、低重叠和跨模态失配会使正确目标 anchor 分布在次级峰；如果推迟对应决策，让共同 SE(3) 投影几何约束解释**完整多峰分布**，就可能恢复被单峰压缩丢弃的全局一致对应并改善位姿，同时无需训练/新生成模型。

**实际推理流程（全部基于严格输入；无 FreeReg 分支/特征/缓存）**：
1. 目标 cloud → 在目标相机系用已知 Kt 渲染原生深度图，维护像素→原始目标 3D 点索引；按固定连续映射生成深度条件化目标图（不使用目标 RGB、GT、目标语义）。
2. 源 RGB + 目标深度条件图 → 冻结 MatchAnything-RoMa 前向，**绕开 `match/sample` 的阈值后处理**，读取原始 `gm_cls` + 连续 `gm_certainty`（保留未压缩多峰分布；固定分辨率/维度）。
3. 固定预算从每行关联分布采样/保留多峰 anchor（固定 M/点预算，非阈值筛选；空/出界 anchor 显式处理），把目标 anchor 映射到目标深度渲染像素并抬升为原始目标 3D 点 Q_a。
4. 从采样峰生成固定预算 P3P/加权 Kabsch 位姿提案（保留父候选；不按硬阈值去重）；对每个位姿在完整关联分布上计算连续几何一致性：
   `L(T) = Σ_i w_i log((1-c_i)U + c_i Σ_a p_i(a) K( π(Ks T Q_a) - u_i ))`（或等价 EM 软对应 `q_ia ∝ p_i(a)K(reproj)` + 加权 PnP；温度/null/ certainty 固定预注册，不靠调大不确定性解释错姿，不在候选间做 min-max）。
5. 对每个位姿诱导 flow 分别重跑同一冻结 fine refiner（不能把主峰路径 fine 残差搬到别的峰）；连续加权 PnP/SE(3) 更新固定轮数；输出单一 T（cloud→image）及可选连续 correspondences/多峰后验。结构图见 `idea-stage/figures/mproma_flow.png`（脚本 `idea-stage/figures/draw_mproma_flow.py`）。

**跨数据集泛化理由**：方法只依赖冻结跨模态匹配器、相机投影几何和连续分布，无场景类别/数据集几何阈值；目标深度可视化按固定连续归一化，随深度尺度自适应；提案/求解预算固定；若在多峰关联上成立，可延续到不同传感器/分辨率（后续 RGBDv2/TUM/12Scenes 统一重跑，不在本轮测试）。

**最接近工作与 novelty 边界**：RoMa/CVPR 2024 已提出多峰关联/概率匹配，NRE（CVPR 2021）已直接提出在三维点投影位置读取匹配概率图优化位姿（含 P3P 初始化），SurfEmb（CVPR 2022）已从对应分布采样/评分/细化姿态；**不能声称首次多峰匹配/首次让位姿约束裁决对应歧义/首次用完整概率图求 pose/首次从分布采样姿态**。本项目只能表述为：在严格单图↔无色点云 I2P 中，检验冻结跨模态匹配器的原生多峰分布是否含被默认解码（主峰+4 邻域）丢弃的有效空间信息，并通过等预算因果消融验证延迟对应决策的收益；与 RoMa v2 的协方差加权残差不同，这里保留全局多模式；与 NRE/SurfEmb 不同在无参考 RGB/无训练物体经验/严格室内未知场景与目标单帧点云。novelty 风险：若完整分布不优于主峰压缩/均值，或只靠增加提案/精修预算，贡献可能退化为负结果/工程对照；正式 verdict 见下节。

**最小 2h pilot（预注册，尚未执行；待人工 pilot）**：
- 样本：代码审查后固定 hash 抽样，7Scenes 每 scene 4 对共 28，ScanNet 每 scene 2 对共 62，共 **90 对**，预先分成两个互斥 45 对块（不做 GT/成败挑选；两库 scene 宏平均；记录配对 lost/gain）。
- 臂：A 现有 `cls_to_flow_refine` 主峰压缩 + 同 solver；B 均值对应/坐标期望 + 同 solver；C 完整分布 EM/SE3 连续求解（本方法）；D 空间打乱 anchor 控制（保持每行概率质量/熵/预算，打乱 anchor 空间位置后走 C）；所有臂同源前向、同 certainty/null/温度、同提案数、同 fine refiner 预算；C 中每个位姿都重跑 fine refiner。源/目标内参分别读取或冻结标定，不能默认相同。
- 指标：统一 v2 协议 `eval_ours_pair`：7Scenes/ScanNet macro RR、RRE、RTE、bad_pose、净救回/弄丢、IR/FMR（若输出对应，按 FreeReg 口径单列）与端到端耗时/显存；不删除失败 pair。
- Kill criterion：C 在两固定块/两数据集均无相对 A/B 的可重复净收益；D 与 C 接近（收益不来自正确空间多峰）；只有增加提案/精修预算才赢；C 持续增加 bad_pose 或耗时不可接受。若满足任何 kill，停止主线并保留为负结果，不调温度/阈值追分。
- 其他风险：RoMa/MatchAnything 预训练数据与评测集重叠风险需披露；源 K/target K 接口、内存张量形状；旧主峰运行已用阈值/MNN，必须绕过；C 的连续似然可能出现错误峰同样高一致（真正对称时无解）。

### 2. [BACKUP] PCR-Match：位姿条件化的渲染–冻结稠密匹配闭环

**核心机制**：one-shot 跨视角 RoMa 匹配可能因视角/遮挡/外观域差失配；若先在 one-shot 初姿附近把目标点云渲染到源相机（已知 Ks、维护可见性与目标 3D 索引），目标深度条件图与源 RGB 在同视角下匹配，再由匹配像素反查原始目标 3D 点做连续加权 PnP/SE(3) 更新，固定轮数循环；每轮对同一冻结 RoMa fine refiner 与新渲染 flow 重跑，保留父候选/残差自检。无生成模型、无训练、无硬阈值；与 GRIP（训练式）和 ReFineR（同为 training-free 的像素级精配准、已比较两次 MatchAnything；本项目差异在严格单帧点云+端到端全局自举+共同固定证据评测+无阈值连续求解，不能主张“首次免训练重渲染匹配”）和 GSF/render-verify（人工评分、池缺失）区分；作为 MP-RoMa-Pose 失败/或初姿需修正时的备选。
- 最小 pilot：同一 90 对或先 28 对（7S 14/SN 14）；臂：one-shot 深度条件图 RoMa；+1/2 轮位姿渲染匹配连续更新；扰动初姿曲线（离线诊断）验证局部收敛盆地；kill：循环自证/发散、渲染图 RoMa 域外、两库 RR 不改善或 bad 增加；若只改善精度不改善 RR 则记录为精化模块候选而非粗配准主线。
- 风险：初始位姿差时错误渲染诱导错误匹配；渲染深度空洞/遮挡/可见性泄漏；与旧 GRIP/ReFineR 概念邻近，novelty 中低。

### 3. [BACKUP] RN-SGR：独立 RGB 法向修复源几何（暂缓，需 DSINE 权重）

**核心机制**：DA3 单一深度预测的局部表面误差可能与深度微分共享偏差；冻结独立 RGB 表面法向模型（DSINE）通过明暗/透视/邻域相对旋转给出不同方向证据，用射线-法向正交连续残差与 DA3 深度锚定修复源几何，但**必须让修正后的几何进入实际 pose 计算后端**（若后端只固定使用原 2D-3D 对应，修深度不会改变 pose）。需要下载 DSINE 权重/适配，当前 local 不可零样本立即跑；Codex 复盘后将其移出 top-2，仅在 F/P 失败或在源几何误差有独立证据时重开。
- 最小 pilot：2h 配额先下载适配并跑通 1-2 对；28 对等预算四臂：DA3 原深度、DA3 自导法向同积分器、DSINE 法向积分、空间打乱法向；固定同一后端与预算；kill：DSINE 不优于 DA3 自导、只降法向残差不改善 pose RR/RRE/RTE/bad、或下载/接口超时记工程阻塞。
- 风险：反光/透明/弱纹理法向失败；独立法向不解决重复平面对称；实现/下载成本；旧 P9a 证明法向目标会拉坏好位姿，不能直接当评分。

### 4. 其他候选与淘汰理由（12 idea 汇总）

| 排名/状态 | 想法 | 机制 | 结论/淘汰理由 |
|---|---|---|---|
| 4 | **DRS-VPT 冻结监督基线** | 直接 image-to-scan 基础模型（2.9GB，公开代码） | 只作外部强基线单列；训练数据含 7Scenes/ScanNet++，不是未见环境零样本，不能包装为新方法；不列入原创 top3，部署成本高 |
| 5 | **Local-affine differential pose（1AC-shift 式）** | 由单个局部仿射对应+深度求 pose | 数学新但无公开代码、跨模态目标非对称式需自推导/数值验证，导数噪声大；Codex 复盘后延后 |
| 6 | **Joint pose + DeCo 低维深度基图** | 冻结深度网络特征构造 basis，与 pose 联合估计 | 旧深度修正已阴性，basis 可能吸收错误位姿；无本地权重/代码；延后 |
| 7 | **MapAnything 稀疏深度条件反馈** | 在源 RGB 视图给当前位姿投影的稀疏目标深度，模型补全并留出点更新 pose | 需要新权重；无图视图限制；易自证；留出点/打乱 RGB 控制复杂；不做即时 pilot |
| 8 | **Robust3R 缺 RGB 基础模型** | 原生深度观测做两帧非对称推断 | 权重可得性未核实、训练式、序列/长基线未证；仅远期外部基线 |
| 9 | **Adaptive resolution / pose-ambiguity crop** | 按候选分歧分配固定高分辨率计算 | 系统小创新，无证据分辨率是当前瓶颈；延后 |
| 10 | **Visibility/free-space/TSDF 主目标** | 目标点 splat + 源深度不确定性/自由空间作为主连续目标 | 与 GSF/free_w 近，不能普遍消除重复平面等价解；单帧无完整表面；放弃作为独立主线 |
| 11 | **Native 3D descriptors / Sinkhorn-CPD / FPFH** | 源 DA3 云与目标云直接 3D 配准 | BUFFER-X/Utonia/OT 旧负证据；纯几何重复平面/DA3 非刚性偏差；放弃新分支，仅保留作为对照 |
| 12 | **Source-semantic / 生成式伪 RGB / C-GenReg 式多视角** | SAM3 语义、ControlNet 生成或深度视频生成桥 | 源语义不能给目标无色点云身份（IVR/ECP失败）；单伪RGB/源参考生成已阴性；C-GenReg 重型且 novelty 低；仅 A 的“目标原生视角生成→RoMa 对应”留作一次有完整负对照的否证，不列入主线 |
| — | **纯评分/结构核新变体（TF_ANCHOR 后继）** | D4/D5 核/通道/权重/描述子微调 | 已结束本分支；用户明确不再继续；绝不重新包装 |

## 代号映射（2026-12-18，idea-discovery 新分支）

| 代号 | 含义 |
|---|---|
| `MP-RoMa-Pose` / `F` | 主候选：保留冻结 MatchAnything-RoMa 原生 `gm_cls` 64×64 target-anchor 多峰分布 + certainty，绕开 `cls_to_flow_refine` 主峰+4邻域压缩，固定预算采样/提案 + 共同 SE(3) 连续分布似然/EM + 情景重跑 fine refiner；无训练/无阈值/无 FreeReg 分支 |
| `PCR-Match` / `P` | 备选：one-shot RoMa 初姿后在当前位姿将目标点云渲染到源相机为深度条件图，再冻结 RoMa 匹配 + 连续 PnP/SE3 固定轮循环（无生成/无训练） |
| `RN-SGR` / `R` | 备选（暂缓）：独立 RGB 法向（DSINE 等）连续约束修复源几何，须让修正几何进入实际 pose 后端；需新权重下载 |
| `DRS-VPT` / `B` | 外部冻结监督基线（非本方法）：单图+无色点云直接 image-to-scan，训练含 7Scenes/ScanNet++，只作对比/污染审计 |
| `F00` | F 因子臂：主峰邻域提案 + 主峰对应证据 |
| `F10` | F 因子臂：完整分布提案 + 主峰对应证据 |
| `F01` | F 因子臂：主峰邻域提案 + 完整分布证据 |
| `F11` | F 因子臂：完整分布提案 + 完整分布证据（本方法） |
| `F-shuffle` | F 对照：保留主峰邻域/certainty/每行概率质量与熵，打乱非主峰空间位置后走 F11 |
| `P0 / P-fixed / P-update / P-last` | P 对照：合法 one-shot 初姿 / 固定 T0 渲染同预算重复匹配 / 两轮更新渲染→重匹配→求解 / 直接输出最后一轮不经父子选择器；共同固定证据比较 |
| `B0 / B1` | 90 对固定样本的两个互斥 45 对预登记块（7Scenes 每 scene 4 对按 pair_id hash 交替各2，ScanNet 每 scene 2 对各1；两块各覆盖全部 38 scene） |
| `M0–M3` | 接口审计→90对 pilot→消融→条件全量 7S2629/SN551；本阶段均待人工 pilot/实现 |

## Novelty Verification

**正式 verdict（gpt-6-astra max，thread `01a28799-550b-7602-823c-e8de61a495bc`，2026-12-18）**：
- **F（MP-RoMa-Pose）：PROCEED WITH CAUTION（可进入人工 pilot）**。核心原理已有直接先例：RoMa 本身用原生 anchor 概率表达多模态对应；NRE（CVPR 2021, arXiv 2103.07153）避免过早构造单点对应、在三维点投影位置读取匹配概率图优化位姿并含 P3P 初始化/粗到细求解；SurfEmb（CVPR 2022, arXiv 2111.13489）从对应分布采样/评分/细化姿态处理歧义；RoMa v2 用预测协方差加权残差。**必须撤回**“首次保留多峰对应/首次位姿约束裁决对应/首次完整概率图求 pose/首次分布采样姿态”等主张。可保留的表述：*在严格单图—单帧无色点云配准中，检验冻结跨模态匹配器的原生多峰分布是否包含被默认解码丢弃的有效空间信息，并通过等预算实验验证延迟对应决策的收益*；这是概率配准思想向冻结跨模态关联分布的工程迁移，当前不能认定已形成方法创新。不属于 TF_GLOBAL/TF_ANCHOR/TF_MIX 结构核重命名，也不因旧 Sinkhorn/GNC 都是软对应就被否定；最大同机制风险是错误结构产生跨点一致的高概率模式，求解器更坚定选错。
- **P（PCR-Match）：PROCEED WITH CAUTION（备选一次工程迁移 pilot）**。核查修正：**ReFineR 是 training-free，不能以“需要训练”区分**；其论文 §5.1/5.2/5.4 包含渲染图→MatchAnything→原始三维点→PnP，并在 Table 3(VI) 比较连续两次 MatchAnything；GRIP 已明确姿态条件化渲染+对应精修且有自身粗配准。P 的剩余差异仅严格单帧点云（非预重建地图）、允许输入下端到端全局自举、冻结 RGB—深度匹配器+连续求解+无阈值、以及检验视角变化是否改善同一冻结匹配器；属于适用条件与工程实现差异，不是新算法机制。旧 GSF 未直接执行“更新位姿→重跑跨模态匹配器→产生新对应”的循环，不能据 GSF 判定其已失败；但 P 需要修正源内参契约和共同固定证据判定。
- 推荐顺序 **F > P**；两者无 pilot 前不认证性能或创新成立；R 暂缓；B 单列冻结监督基线。

## External Critical Review

**正式 verdict（同一 thread `01a28799-550b-7602-823c-e8de61a495bc`；完整评审审计存档 `.aris/traces/idea-discovery/i2p-post-tf-pivot-20261218/formal_novelty_and_review.md`）**：**PROCEED WITH CAUTION**——F 优先进入人工 pilot；P 在修正源内参契约与共同固定证据判定后保留一次备选 pilot；撤回“首次多峰概率求姿态”“首次免训练重渲染匹配”“不退化保证”等主张。此前迭代中 Codex 亦指出：旧判断“RGB 法向第一”证据不足；1AC-shift 无公开代码、DeCo 可能吸收错误位姿；本地 P10 已做源参考生成评分（失败）但未测目标原生视角生成后直接建立对应求位姿；DRS-VPT 训练含 7Scenes，不能作未见环境零样本证据；源语义不能给无色目标点云身份。我们接受上述修正并据此将 F 排首、P 退为备选、生成桥仅保留一次否证可能而不进主线。

**对 F 的最强反驳与必须修正契约**：
1. 保留分布不等于保留有效信息：次峰可能来自模态差异/粗网格量化/系统性重复结构；共同 SE(3) 只能排除不一致模式，不能排除另一组同样刚性的错误模式；固定预算采样下有效模式少数峰不一定被 P3P 提案抽到，邻近像素高度相关不能当大量独立证据。若 kill 结果出现，记录“证据不足，停止扩大该版本”，不写“理论上所有次峰无用”。
2. **明确分布方向**：固定源 RGB 为 query（image0）、目标深度条件图为 key（image1）：query 像素绑定源图坐标 u_i；64×64 类别轴位于目标 anchor（或如实现包装相反则显式转置并重写公式），每个 anchor 通过目标深度渲染图与原始点索引绑定原始目标 3D 点 Q_a；目标查询像素才绑定目标点。禁止用 splat 混合插值深度反投影冒充新实测 3D 点；必须保留原始点索引或原始贡献点的混合关系。
3. **certainty 不是原生 null 类**：本地 RoMa 解码器将输出拆成 4096 anchor logits 与独立 certainty（`transformer/__init__.py:30`）；不能把额外通道解释为已训练 unmatched 类。pilot 中温度、null 构造、certainty 转换全部预注册冻结；不得让错误 pose 通过提高 null/展宽分布/降低困难点权重获得更低代价；称“复合匹配似然代理”，不宣称已校准 pose posterior。
4. 粗分布不能冒充精确像素分布；替代峰的 fine refiner 必须重新运行且固定调用预算；不能之后只用一组新单峰对应完成最终选择，必须报告精修前后结果并证明收益不是来自另一套机制。
5. 必须绕开本地 RoMa 包装层的 certainty 阈值、`cert_clamp`、MNN/ROI 后处理；仅设 `match_thresh=0` 不足以证明无阈值；原始无效采样/相机定义域/最近表面成像关系不是手工阈值，但“深度差小于某值才可见”“certainty 超阈值才匹配”必须排除。有限候选取 argmin 是优化选择；额外“改善超过经验容差才接受”需重新审查。

**对 P 的最强反驳与必须修正契约**：
- 循环残差下降可完全不依赖正确图像对应：若人为令 u_i=π(Ks T_k q_i)，用这些对应 PnP 反得 T_k 零残差；因此“从当前渲染建立对应再拟合好”不能证明配准改善；各轮对应/可见点/certainty 变化使不同轮次残差不可直接横比；重跑冻结模型不是独立证据；重渲染不能恢复单帧未观测表面。
- 必须候选产生可更新、候选比较使用**共同固定证据**：例如固定原目标视角一次匹配分布、固定原始点集合、归一化和固定 null 规则评价父子候选；同时单独报告“直接输出最后一轮 P-last”，避免选择器掩盖反馈本身；另做恒等投影对应自证审计（仅诊断，非性能基线/oracle）。若坚持“各轮残差可比/父候选保留保证不退化”版本则 **ABANDON**。
- 源内参契约：当前严格输入只明确 Kt；F 的 P3P 与 P 的源视角渲染都需要 Ks。若协议未提供源标定，则用冻结模型从源 RGB 预测 Ks 且全臂固定；不能暗用数据集源标定或默认 Ks=Kt。P-fixed 对照固定 T0 渲染但使用相同匹配调用/求解预算；P-update 固定两轮；P-last 不经父子选择；P 与 ReFineR 相同结构需明确标注，若已有基线等价则合并不造两个方法名。
- 计算风险：F 保留粗关联体按投影查询，避免展开全分辨率×4096 anchors；fine 调用数固定否则精修成为主要成本；P 每轮渲染+跨模态匹配端到端计时，不只报末端 PnP FPS；两小时含接线/准备，未接通记工程未就绪，不写机制阴性。

**修订后的 pilot 设计与共同条件**：90 对固定样本；7Scenes 每 scene 4 对（28）按场景内 pair_id hash 交替分 B0/B1 各2对，ScanNet 每 scene 2 对（62）各1对到 B0/B1；两块各覆盖全部38场景、各45对；不按旧成败/GT挑样本；GT 仅输出锁定后统一 v2 评测。报告逐库 scene 宏平均 RR、全部有效 pose RRE/RTE、bad_pose、无效数、净救回/弄丢、完整端到端耗时；两库分开结论。F 采用因子消融 F00（主峰提案+主峰证据）、F10（完整分布提案+主峰证据）、F01（主峰提案+完整分布证据）、F11（完整分布提案+完整分布证据）、F-shuffle（保留主峰邻域/certainty/每行概率质量与熵，打乱非主峰位置）；全部固定点集/提案数/种子/优化步数/fine 调用预算；继续条件：F11 在两库均同向净收益且对照能归因于非主峰空间信息；kill：等预算 F11 不胜 F00、两固定块不可重复、打乱后收益相近、只某库改善另一库持续退化、需反复调温度/null/筛选规则。P 采用 P0/P-fixed/P-update/P-last 与恒等诊断；继续条件 P-update 在完整90对同时优于 P0 与 P-fixed 且收益在 v2 pose 指标而非内部残差；kill：更新视角不优于固定视角重复调用、内部残差降但 RR/bad 恶化、收益依赖变化支持集/fresh certainty/孔洞填充点、只有按 GT 挑初姿好子集才成立（不得缩窄原问题）。

**研究动机重述**：当前需区分三种瓶颈：匹配器无有效证据；有效对应分散在多峰却在求姿态前被压缩；输入本身几何歧义。F 针对第二种，让共同 SE(3) 参与对应决策；P 改变同一目标几何投影视角，检验输入变化能否让冻结匹配器读出原先不可用对应。两者未增加真实观测，不承诺解决所有重复平面/低重叠，合理动机是减少证据丢失/改善证据呈现。
## Eliminated Ideas

1. **全部 D4/D5 结构似然评分变体**：TF_MIX（固定模板 log-mixture 高覆盖偏置，7S RR `.121/.179` vs `.3286`，SN `.237/.387` vs `.6129`）；TF_ANCHOR（方向均衡核+局部关系通道，初版尺度失配作废；修复后全量 7S `.2951/8.50/.242/bad2173`、SN `.6176/5.14/.157/bad319`，退出未通过）；TGT 结构场 CLOUD_TGT/多候选只在单数据集好或反转，V2 默认已固定，不再继续调变体。
2. **GSF 多视角渲染深度搜索**：pilot 池缺失 2/16，oracle 初始化/评分双瓶颈；渲染验证/自由空间小增量未稳定改善；不再作为独立路线。
3. **IVR/实例-顶点/SAM3/SNAP/目标分割布局**：几何簇≠语义实例、目标稀疏、顶点不足；用户后续已转结构边再转连续全局路线；源语义不能给目标无色点云身份。
4. **硬阈值结构边/平面/角点/双向跨模态循环/CP_REGION/EdgePX**：test24 大基线失败/误接受，阈值路线被用户明确拒绝；所有硬阈值分类不满足约束。
5. **UniCorrn/BUFFER-X/Utonia 冻结特征替换**：特征-only 阴性（UniCorrn 48 对净增负数、KITTI 崩塌；BUFFER-X diag 阴性；Utonia 24/0、60/1）；不能换名字重做。
6. **单视图伪 RGB 生成/源参考生成评分/VGGT 灰度深度直接姿态**：严格 60 对 ControlNet 生成图 MatchAnything 38/60、并集 52/60 低于不生成条件图/RoMa（59/60）与 FreeReg（57/60）；P10 IP-Adapter 源参考生成评分 3 seed 噪声主导；VGGT 旋转勉强但平移失真、track 跨 RGB↔深度模态失败；C-GenReg 式多视角生成重且 C-GenReg 已覆盖；不再重复。
7. **旧 OT/GNC/Sinkhorn/选择器/动态权重/三专家融合**：固定候选池事后选择多次阴性，真假边 AUC 低；不能把 Sinkhorn-CPD 等换名重做。
8. **旧深度修正/尺度自由度/逐点仿射精修/剪枝回退分支**：既有 FreeReg 负证据（校正不救回、scale 评测无效、局部仿射精修阴性）；新的 DeCo basis/affine solver 若重开必须带来独立 bearing/留出证据与等维随机对照，不进入当前 top3。

## Refined Proposal

- 提案：`refine-logs/FINAL_PROPOSAL.md`（MP-RoMa-Pose；含 Problem Anchor、方法公式、对照/kill、通用化与风险、候选 fallback）
- 实验计划：`refine-logs/EXPERIMENT_PLAN.md`（等预算 90 对/两固定块 pilot → 消融 → 受控全量/两库 v2；不测 RGBDv2/TUM/12Scenes）
- 流程图：`idea-stage/figures/mproma_flow.png`（脚本 `idea-stage/figures/draw_mproma_flow.py`）
- 跟踪：`refine-logs/EXPERIMENT_TRACKER.md` 追加 idea-discovery 阶段记录；`实验树.md` 追加新分支“MP-RoMa-Pose（待 pilot）”与旧分支结束标记
- 代码目录约定：若获准实现，先复制 `FreeReg/pipeline` 到 `experiments/freereg_mproma/`，再修改；目前本轮未启动新实验代码/未跑新 pilot

## Next Steps

- [ ] 人工执行 MP-RoMa-Pose 的等预算 90 对 pilot（先接口/张量冒烟；同 B0/B1 固定块、F00/F10/F01/F11/F-shuffle 五臂与固定预算；按 kill criterion 决策）
- [ ] 若 pilot 过：按 `/experiment-bridge` 实现、Codex 代码审查、7Scenes/ScanNet v2 全量对照；不通过则保留负结果，不调阈值
- [ ] 若 MP-RoMa-Pose 阴性：按顺序考虑 PCR-Match（90 对/28 对）、RN-SGR（需 DSINE 权重下载与用户确认）或停止训练-free 粗位姿方向；不测试 RGBDv2/TUM/12Scenes
- [ ] 所有外部权重下载/训练污染审计、统一 v2 评测协议与实验树/IDEA_REPORT 代号映射补齐



## 7Scenes RR 低于 FreeReg raw 的离线诊断（2026-12-18，不改默认/无新训练）

**动机**：定位统一 v2 下 7Scenes TF_GLOBAL RR `.3286` 低于 FreeReg raw `.3978` 的真实瓶颈，检验“7S 平面更完整/破碎更少”假设并观察失败 pair。报告：`idea-stage/7SCENES_RR_DIAGNOSIS_20261218.md`；notebook：`idea-stage/pilots/7scenes_failure_diag_20261218.ipynb`；数据：`output/freereg_coarsepose/7scenes/failure_modes_diag.json`、`diag_da3_vs_gtdepth_pairs.json`、`diag_selected_structure_20261218.json`、`diag_selected_pairs_poses_20261218.json`。

**代号映射（本轮诊断）**

| 代号 | 含义 |
|---|---|
| ours | TF_GLOBAL 默认方法（`TGT_CONF_ADAP_V2` target 结构场 + base D4/D5 连续目标），输出 image→cloud `T`，评测取 `inv(T)` |
| raw | FreeReg raw 对应（pps_raw + feat_raw/feat_target）经 PnP-RANSAC(SOLVEPNP_P3P,50000,8px) 还原位姿 |
| rawonly / both / oursonly / neither | 按 (raw_RR, ours_RR) 四象限：(1,0)/(1,1)/(0,1)/(0,0) |
| sel / search / comp | D4/D5 评分的三个输出：selected-pose score / search-phase score / D5 composite `sel+0.05*search` |
| wfrac10 | source 结构点按位姿变换到 target 结构点后，加权最近邻距离 `<0.10m` 的比例（`ov.gt/ours/raw.wfrac10`） |
| DA3 ratio / mae / mae_rel / affine_s / corr | 离线用 GT 深度计算的源 DA3 深度偏差：中位比值、MAE(m)、相对 MAE、仿射尺度、相关系数 |
| target tr_med / lam_top / dir_ratio / w_mean | target 结构场切向残差中位、法向集中度、方向比、边权均值 |
| pair 短名 | `c91d/55d/698/be727/cf3b/0b88/8071` 分别对应 `pair_c91d4984432b707a10e2ba56`、`pair_55d58e2b3d7148e951dbb0a9`、`pair_698034788292ca6efe14467b`、`pair_be727188231b449cb025af91`、`pair_cf3b829139d15150eaf92128`、`pair_0b88beee9b95a9b70944da30`、`pair_8071b110b6080dfd40d3c606` |

**核心结果**：raw-only 712 对中 50.4% RRE<5°（低旋转误差、平移错位组，待分解法向/切向，不直接命名沿表面滑移）；最终错误姿态 D5 composite 在 696/712（97.8%）高于精确 GT，精确 GT 压过最终姿态仅 16/712（2.2%，sel 11/712=1.5%）；不能外推为搜索失败占比（search 分用默认 sg=.15，Stage1 实际 .20/.12，且搜索与目标失配可同时存在）。7S 目标表面比 ScanNet 仅略平滑（target tr50 .00443 vs .00557）；7S 内部所选目标结构摘要几乎不区分 raw-only vs both（w_mean AUC .505、lam_top .461、dir_ratio .483、tr_med .611 反向略粗糙），raw-only target cloud 更密更大（n 18,395 vs 14,153）；不能据此排除平面连通/重复结构交互，“完整平面是放大器”待验证。最强相关信号是源 DA3 vs GT 深度误差（MedAE AUC .865、meanAE .875、相对 MedAE .843；raw-only 中位 ratio .939/MedAE .143m vs both 1.001/.053m；fire/redkitchen scene 内 AUC .883/.935），但条件于 raw 成功、pair 加权、113/507 source 交叉且相机/深度坐标链未闭环，只能定为优先验证机制而非已证主因。GT 无权重最近邻中位距离 AUC .860/反向 .857 支持真实几何失配（wfrac10 有姿态耦合，仅离线描述）。FreeReg raw 特征来自 ZoeDepth 派生 FCGF，但位姿用 2D-3D 对应+PnP-RANSAC，不直接把源单目深度当 3D 点云对齐；ours D4/D5 直接对齐源 DA3 3D 结构点云，对深度尺度/形状误差更敏感。默认/缓存未改动；未测 RGBDv2/TUM/12Scenes。



## DUALPOSE 双路/分阶段方向调研与 P1/P2 pilot（2026-12-18，进行中）

**研究动机**：用户提出失败 pair 共性是“可靠结构太少/难提取”（c91d/55d 物体多、698 结构突变不明显）+ DA3 尺度偏差；询问能否分阶段处理（阶段一粗位姿、阶段二兜底、阶段三小偏移精修，但差 pair 无可靠粗位姿），并建议两路分支（D1-D5 结构路 + 物体实例多/线段少路），两路各输出 best T 再分数比较。要求调研、方案、评审、试验尝试。方案 `idea-stage/DUALPOSE_RESEARCH_PLAN_20261218.md`（§6 评审修订）；流程 `idea-stage/figures/dualpose_pilot_flow.png`；结果 `idea-stage/DUALPOSE_P1P2_RESULTS_20261218.md`。Codex gpt-6-astra(max) thread `01a2888d-33c4-7782-b606-5148d8bd63fa` 结论 **PROCEED WITH CAUTION**。

**代号映射（新增）**

| 代号 | 含义 |
|---|---|
| A / Branch A | 现有 TF_GLOBAL 默认结构分支（TGT_CONF_ADAP_V2 + base D4/D5），输出 image→cloud，评测取逆为 cloud→image |
| B / Branch B | 冻结 MatchAnything-RoMa 跨模态分支：源 RGB ↔ 目标 cloud 渲染 depth；P2 诊断版用 wrapper 主峰+RANSAC，P2b 为阈值-free dense main-peak+原始点 ID+连续鲁棒 solver；输出统一 cloud→image |
| P1 / P1a / P1b | 离线结构可靠性/plane mixture 诊断（`p1_structure_diag.py`）；P1b 历史 union 仅作背景（不当 B 上界） |
| P2 | 固定 20 对 pilot：6 点名失败（c91d/55d/698/be727/cf3b/0b88）+14 对每 scene 2 对 md5 hash 对照（非总体估计）；P2a 诊断基线（带阈值/填充深度反投影，不进方法）；P2b 阈值-free 修正；P2c A/B 候选 score 诊断 |
| S_match / S_struct | P2c 中连续 Cauchy 重投影损失（用 P2b 同一份对应）与 D4/D5 selected 目标分；仅诊断，不作推理阈值/权重 |
| ID-anchor | target cloud z-buffer 渲染的原始点索引（支持像素绑定原始点，空洞/null 不支持） |

**P1 结果**：当前模型摘要未形成跨场景一致、可直接用于选择的结构可靠性证据（pooled AUC .44–.65；scene 内 redkitchen src tr_q90 .826/tr_med .777 等存在残差相关但机制未验；rawonly tr_med 反而略高，不能反证结构更少；valid_frac 均为 1 未测原始支持稀缺；聚类未完成）；6 点名 pair 无统一低结构模式；历史 union macro .5493 仅背景（不是 A+RoMa 上界）。代码审计指出 K 为均值、报告不得过度概括，已修正。

**P2 结果（小样本、诊断性；经过代码审计修复）**：P2a（探索对照，含 wrapper 阈值+PnP-RANSAC 8px+填充深度反投影；不满足方法契约，仅参考）micro RR 14/20=.700/scene macro .655，named6 5/6，hash14 9/14；与 P2b 同时改变采样/渲染/锚点/solver，差距不能归因 solver。P2b 修正版（`p2b_roma_tf_fixed.json`；两遍 min-depth z-buffer+最小 ID 平局；固定分母+连续负深度软惩罚；raw dense main-peak 固定预算 5000 概率采样+P3P 256 提案+768 子集 Cauchy top8+Adam250；原始点 ID 锚点；无内点阈值）micro RR 12/20=.600/scene macro .5833，named6 3/6（c91d/cf3b/0b88 恢复；55d/698/be727 失败），hash14 9/14=.643；RRE宏平均 7.685°/RTE .204m/bad16/20；IR(valid) micro .4978/scene macro .4815/all-corr .4459/FMR1.0；RR成功中8/12仍bad_pose；GPU RoMa fwd .244s+CPU solver1.938s+离线评测总2.263s/pair；旧缺陷 P2b 输出已弃用。P2c（修正版）：A/B固定集 B-only9/both3/A-only0/neither8；S_match 全选B（selectedRR .60=oracle union .60，无选择增益，且自洽偏置/sigma不一致）；S_struct 选A18/20（.25）→ 两路简单用现有分数选择不可行，需留出/交叉证据验证。默认方法与缓存未改；未测 RGBDv2/TUM/12Scenes；下一步 90 对 B0/B1（注意7S28已含14对pilot，B0/B1共享部分source/target）、raw gm_cls/无cert阈值契约、Stage3留出锚点对照（未实现）。



### DUALPOSE P3：RoMa 两侧结构边缘深度图对应 pilot（2026-12-18）
- 用户观察：重叠区域源/target 结构边缘权重不对称（一侧不完整），但两侧边缘深度图仍可人工找对应；询问是否能助优化、RoMa 能否直接匹配两侧边缘图。
- 实现：`experiments/freereg_dualpose/prep_edge_maps_pilot.py` + `p3_roma_edge_pilot.py`；输出 `output/freereg_dualpose/p3_roma_edge_pilot.json` 等；方案/结果 `idea-stage/DUALPOSE_P3_EDGE_ROMA_20261218.md`。
- 方法：源 DA3 深度与 target cloud 渲染深度各做 D1–D3 `edge_score` → 0–255 灰度三通道 → 冻结 RoMa dense 主峰 A→B → 固定预算 5000 采样 → 原始点 ID anchor → 与 P2b fixed 相同 threshold-free 连续 Cauchy solver。
- 结果（20 对固定样本）：P3 edge-map RoMa micro RR 9/20=.450、scene macro .4524（named6 2/6：55d/698；hash14 7/14），RRE宏 10.23°/RTE .265m/bad16/20，IR(valid).299/FMR.95；P2b fixed RGB↔depth RR 12/20=.60；R∪E union 15/20=.75（R-only 6、E-only 3、overlap 6；E-only 含 55d/698/0ed）；raw∪R∪E 18/20=.90。说明两侧边缘图确实可做跨侧对应且与 RGB↔depth 分支互补；但 E 单独精度较低，0b88 可配错 138°；仍需 raw gm_cls/相机链/90 对等验证。



### DUALPOSE 流程接入位置审视 + P4 集成 pilot（2026-12-18，评审 thread `01a28916-7fe3-75b3-b1e8-314a59107951`）
- 用户要求：继续深入边缘图跨侧对应，可增补候选位姿/给额外对应；全面审视当前流程找到合理接入位置。方案/结果：`idea-stage/DUALPOSE_INTEGRATION_20261218.md`；流程 `idea-stage/figures/dualpose_integration_flow.png`；代码/数据 `experiments/freereg_dualpose/p4_integration_pilot.py` → `output/freereg_dualpose/p4_integration_pilot.json`。
- 审计要点：当前 `solve_continuous` 返回 `uniq=scored[:n_cand_top]` 未去重、默认仅约13候选、无 provenance/父子；run 只保存 best_T；Stage2 是完整 translation DE 非局部精修、seed依排名；obj_sel 用平方权重，obj_search/refine_icp 用 (0.3+0.7w) 乘积，D5组合；E 为 stride2 重算边缘图（共享D1-D3算子但非A的stride4/final场）。
- P4（固定20对诊断；A已存TF_GLOBAL位姿未重跑DE，B=P2b fixed RGB↔depth RoMa，E=P3 edge-map RoMa）：A/B/E RR 3/12/9；B/E交集6/B-only6/E-only3，A独有0；oracle A/B/E union 15；现有 `obj_search.refine_icp` 后 A 3→2、B 12→3（保3丢9新0）、E 9→3（保1丢8新2）；Fused B+E对应重解10/20（相对B新救2:698/cdb、丢4；cdb RMSE .0979/RRE7.27/RTE.245仍bad，增量信息为待验证假设）；D4/D5选A/B/E 5/20；自身match loss总选自身（B12/E9）；cross 9/20；uniform avg 11/20。P4未保存refined/fused完整位姿/ID/子集，下一轮修复。
- 评审结论 PROCEED WITH CAUTION：保留边缘对应；放弃“外部候选被现有 refine_icp 直接覆盖再由原 D5 单独裁决”；H4（联合软对应目标 `E_fit=λg E_struct(T^-1)+λc L_corr(T;C_fit)`，source pixel–原始target 3D 重投影，不再乘双侧边缘权重，固定 λ/尺度/优化预算）与 Interface II（共同验证：先分组后生成提案、跨分支按query/target ID分组、同验证函数/无候选删点/null固定、观测数非可信度、验证不回流、称robust energy）并列核心；Interface I 可执行（导出A全候选/provenance/父候选）；Interface III 后置且需先定义深度进入3D/ray约束及fit/verification划分。下一步修 P0/P1 契约后在原20对复验并进90对 B0/B1 核心四行对照。

### DUALPOSE P5：固定 90 对最终架构对比（2026-12-18，架构定稿候选）
- 方案/结果/复现：`idea-stage/DUALPOSE_P5_FINAL_20261218.md`；代码 `experiments/freereg_dualpose/p5_{common,edge_prep,gen_corr,run_candidates,refine_children,eval_arch_full}.py`；输出 `output/freereg_dualpose/p5_{pairs90,candidates,children,architecture_full,architecture_results}.json`、`p5_corr/`、`p5_edge_maps.npz`。最终架构：**ABC_verify_top3 = A（已存 TF_GLOBAL 位姿）+ B（RGB↔目标渲染深度冻结 RoMa）+ C（源/目标 D1–D3 边缘图冻结 RoMa）；B/C fit-only top3；共同 sealed verification 能量选最小**。
- 评审/契约：raw dense forward 绕过 wrapper 阈值/采样/attenuate/clamp；两遍 z-buffer 原始 target ID；先并查集分组（按 source query grid id + original target ID）再提案，整组不拆；固定预算 5000；P3P 无 cheirality 过滤；固定分母 Cauchy σ=16px + 负深度 softplus 软惩罚；A 位姿取逆为 cloud→image；无阈值、无训练、无 GT/标注/ROI 推理、不使用 FreeReg 分支/特征/缓存。
- 固定 90 对（7S28 B0/B1=14/14 + SN62=31/31；7S 中 14 对与旧 pilot 重合、不称全新独立确认）。主要结果（scene macro RR；bad=RRE≥5°或RTE≥0.1m或invalid）：raw 7S .3571/SN .5161；A .25/.5806；B_top1 .6071/.6290；C_top1 .5/.6452；F_top1 .6071/.6935；BC_verify .6429/.6935；**ABC_verify .6429/.6935**（bad 21/28、31/62；RRE mean 6.89°/3.60°；RTE .1845/.1315m；B0/B1 7S .5/.7857、SN .7419/.6452）；ABCF_verify .6071/.7097；ABC+corr children .5714/.7097（不一致不纳入）；oracle ABC .6429/.8548。
- 选择统计：7S {B17,C10,A1}；SN {B31,C30,A1}；相对 A 胜/负 7S 11/0、SN 14/7；相对 B0 1/0、5/1；相对 C0 4/0、6/3。分支 IR/FMR（all sampled valid，macro）：7S B .4822/.9286、C .3682/.9286；SN B .5282/.9032、C .4689/.9516；最终选择不输出统一对应 → 最终 IR/FMR=N/A（协议）。
- 结论：P5 确定推荐架构 ABC_verify_top3；F/children 不纳入（7S 下降）；选择器相对 oracle 仍有大空间（SN .694 vs .855），共同验证依赖同一冻结 matcher 存在相关误差；90 对子集非全量，未改默认、未测 RGBDv2/TUM/12Scenes；全量 7S2629/SN551 未在 P5 重跑。

- **Codex 评审（thread `01a28957-fb24-76f3-a012-876b25a688e6`，gpt-6-astra max，只读复核）**：raw readout 绕过后处理/目标 ID 绑定/损失方向/energy 复算/90 对指标均核对通过；指出 P0 相机链未闭合（7S 585 vs RGB 525/depth→RGB 外参；SN manifest 内参需真实尺寸核验）、去重阈值 `<1e-4` 违约（已移除并重跑，结果数值不变）、跨 fold 可共享原图像素（matcher 内部留出非独立验证）、H4 joint 未实现（children 仅对应项）、F/children 并非更差（保留）、A 有尾部误差收益但成本高、5000 为有效域过滤前预算（7S B 最少 163 有效，最大连通组 600）、oracle 差距不能断言唯一瓶颈。状态：继续推进 ABC＋共同验证作为下一轮主方案；正式定稿前仍需相机契约、等预算 B-only、真正 H4 joint、完整延迟与隔离确认。

### DUALPOSE P5 follow-up：A+C 与 B-only 对照（2026-12-18，用户质疑 B 分支）
- 动机：用户担心 B（冻结 RoMa RGB↔目标渲染深度）被审稿人质疑“为何不直接用 B，又快又好”；C 在自有 D1–D3 结构边缘图上可接受；要求对比 A+C。
- 实现/结果：`experiments/freereg_dualpose/p5_eval_ac.py` → `output/freereg_dualpose/p5_ac_ablation.json`；报告 `idea-stage/DUALPOSE_P5_AC_ABLATION_20261218.md`。复用固定 90 对候选/对应；AC 用 C-only verification；AB/B-only 用 B-only verification；无阈值、无 GT 推理、0 invalid。
- **A+C_verify_top3**：7S RR .5000/bad22/RRE14.42/RTE.4281；SN .6452/bad35/RRE6.62/RTE.1737；C-only 验证中 A 被选 0/90；oracle_AC RR上界仅 7S .5714（<B_top1 .6071）/SN .8387；A 实际单独救回（A成功且全部C失败）7S 2/28、SN 12/62，oracle 返回 A 19/46 含全失败回退，不等于救回。**B-only**：B_top1 7S .6071/SN .6290；B_verify_top3 7S .6071(20,8.75,.2375)/SN .6129(34,5.91,.2176)；AB_verify 与 B-only 同值（A 0 次入选）。
- 评审（thread `01a2898b...`）：fold 来自 B+C 联合图，AC 属缓存条件消融非纯删 B；oracle row RRE/RTE非最优界；交叉候选池×证据已补（`p5_eval_pool_verif.py`）：AB__vC SN .7419、AC__vB SN .7581（7S .5714/.5357），事后探索不可选架构，说明选择器敏感。结论：当前 A+C+C-only 不宜主方案但不淘汰 A+C 方向；ABC 暂保留，C 仅作补充结构证据，不能称三分支缺一不可；B-only 更强不成立（SN AC高1对）/更简单成立但速度未测。正式定稿前需清洁分支fold重解、真正H4 joint/同预算B-only、相机链闭合与独立确认。

### SwapView 结构先验多起点提案 v2 冻结结果（2026-12-19）

- 动机：上一轮固定源视角 proxy + 盲 DE 在 dev56/named6 0 RR1/全 unvisited；转为利用输入结构生成旋转（软法向分布对齐）与平移（法向条件化 3D 密度互相关 FFT）多假设，仅用固定 proxy refine，评测固定 D5/固定参照 F1。
- 冻结实现/审计：`SWAPVIEW_STRUCTURAL_PRIOR_PLAN_20261219.md`、`SWAPVIEW_STRUCTURAL_PRIOR_RESULTS_20261219.md`、`SWAPVIEW_STRUCTURAL_PRIOR_AUDIT_20261219.md`；`structural_prior_proposal.py`、`run_structural_prior.py`；图 `figures/structural_prior_flow.png`；断言测试 `correctness_structural_prior.json`/`correctness_global_proposal.json` 全过。
- named6 sanity：Structural-only pool 3/6 RR1、D5/F1 .125、fixed/source .375；D4 0/6。
- dev56 固定主实验：Structural-only D5 .3214/bad48、F1 .3393/bad47、fixed .3929/bad45、source .3571/bad46，pool RR1 28/56；D4 D5 .3214/F1 .3571，pool29/56；D4 merged D5 .3036/F1 .3571，pool33/56；D4+Structural D5 .3214/bad45、F1 .3929/bad43、source .375/bad44，pool38/56。D4+Struct vs D4 F1 W2/L0 p=.5、D5 0/0；vs merged D5 W3/L2 p=1.0、F1 W4/L2 p=.6875（数值小幅正增益、不显著；dev56 7 scene×8 对，宏RR=总体RR）；Structural-only vs D4 D5 W7/L7、F1 W8/L9。
- 轨迹归因：初始候选 RR1 14/56、refine 轨迹访问 38/56、最终 refined 26/56、initial∪refined 29/56、最终池 28/56（10 个 visited_but_not_pooled 中 9 个在终点已不存在、仅 1 个池压缩丢失）；combined F1 选中 Structural 3（RR1 3）/D4 53（RR1 19）；记录成本 mean32.74s/pair、proxy eval mean2627.9，vs D4 block2 归档 12.05s/pair 约 2.7×（计时边界不同、非受控成本匹配；未测端到端 FPS）；消融 no-rot/no-trans pool 4/56、no-refine 12/56（改变保留策略，非纯关闭 refine）；weight_perm 是有效置换干预（保留坐标/法向/源结构，仅打乱目标边权-位置关联），F1 W7/L4 vs 主版、D5 W4/L6，未支持该关联特异收益。
- 结论：结构先验在开发集恢复候选覆盖（named6 pool 3/6，dev56 pool 28/56、联合 38/56）；固定选择器数值增益较小（F1 .3929 vs D4 .3571/W2-L0，vs merged W4-L2 p=.6875；D5 相对 D4 持平、相对 merged W3-L2 p=1.0），尚不足以支持可靠改进，记录耗时较高。停止 v2 冻结版、不调参、不替换默认；该结果不证明方法无效，也非同成本对照下的否定结论；相机链 P0/非独立 dev56/proxy≠D3 caveat 保留。

### RRE-first 粗位姿 + 平移-only 精化探索（2026-12-19）

- 动机：按用户架构，TF-Global 粗位姿以结构/旋转对齐（低 RRE）为目标，RTE 交精位姿；在冻结 dev56 D4/Structural/D4+Structural 候选池验证旋转优先选择器和固定预算平移-only 精化（旋转固定，上限49 eval，冻结固定源视角 proxy）。
- 产物：`RRE_COARSE_TRANSLATION_{PLAN,RESULTS,AUDIT}_20261219.md`、`figures/rre_coarse_translation_flow.png`、`eval_rre_coarse_fine.py`、`rre_coarse_fine_ind56_v2.json`。评审 thread `01a28d71...` 修订：异常隔离、同池基线补齐、输入/槽位/索引/平移盒断言、固定低RRE子集统计、scene宏RR/bad、连续误差仅有效pose、p探索性未校正、fine上限说明、语义说明。
- 粗选择（dev56）：无新选择器满足严格RRE-first成功判据。`d4:rot_dist_J` 将 RRE<5 从 .500 提到 .607（34/56；vs d4_f1 W11/L5 p=.210）、连续 RRE mean/median 5.31/4.94 优于5.78/5.37，但 RRE<10 .911 vs .929（W2/L3略低1对）；`plus:rot_edge_normal` RRE<5 .571 vs .518 但 mean RRE 11.41/RRE<10 .875 退化；`plus:rot_normal_term` coarse RR .500 但 RRE mean10.23。p 为探索性未校正，不挑最优。
- 平移精化：旋转严格不变（RRE maxdiff 9.36e-13）；plus_d5 RR .3214→.4821（W13/L4 p=.049，bad45→42，RTE .213→.197），plus_f1 .3929→.5000（W10/L4 p=.180，bad43→41，RTE .198→.182）；`coarse RRE<5 & RR=0` 子集 n=14/12 → fine 转化 9/14、8/12（loss 0），RTE/RMSE 明显下降（RTE .191→.144/.180→.122，RMSE .162→.101/.163→.090）；结构/旋转选择器同类子集 3/8–8/18 转化 loss0。但 plus:rot_edge_normal fine .5714 vs plus_f1 fine .5000 仅 W10/L6 p=.454，RRE<10 更差；全56 RTE mean 并非所有配置下降。
- 结论：低 RRE 粗位姿的剩余平移偏差可被固定预算精化部分消化，机制方向获初步支持；但无严格粗选择器成功或端到端显著改进，不调参/不挑最优/不替换默认。限制：相机链 P0、proxy≠D3、固定 dev56 非独立、p 未校正、无端到端 FPS。

### RRE-only 粗位姿旋转候选共识选择（2026-12-19，第三轮）

- 动机与范围：用户明确 TF-Global 粗位姿阶段只降低 RRE，平移偏差留后续精位姿；不做平移精化、不按 RR/RTE 反调。诊断：plus 26 槽池 oracle min RRE<5 覆盖 51/56，plus_f1 选中仅 29/56，27 个 RRE≥5 对中 22 个池内已有 <5 候选。第二轮两个选择器未达判据（`RRE_SELECTION_RESULTS_20261219.md`）。
- 方法与产物：冻结 plus 26 候选旋转两两 SO(3) 角，固定 σ=10° Gaussian 核共识 `S_cons(R_i)=Σ_j exp(-0.5(theta_ij/σ)^2)`，top1；纯旋转/无GT/无训练/无阈值/无平移精化。`RRE_CONSENSUS_SELECTION_{PLAN,RESULTS,AUDIT}_20261219.md`、`figures/rre_consensus_flow.png`、`eval_rre_cluster_selection.py`、`rre_cluster_selection_ind56_v1.json`。
- 结果（dev56 56对，0 error）：RRE<5 **35/56(.625)** vs plus_d5/plus_f1 29/56(.518)；RRE<10 **54/56(.964)** vs 52/56(.929)；RRE mean **4.953°** vs 5.717/5.678，median **4.373°** vs 5.258/5.197；配对 RRE<5 W13/L7 p=.263、RRE<10 W3/L1 p=.625（探索性未校正）。固定高27对（plus_f1 RRE≥5）：**21/27 RRE 下降**，13/27 降到<5、26/27 降到<10；pooled mean 8.244→5.991、median 7.742→5.430；scene宏 mean 7.804→5.097、median 7.476→4.511。预注册粗阶段成功判据全部通过；更强目标（高27过半<5°）13/27 差1对未达。
- 披露：次要指标 RR .3393 低于 plus_f1 .3929（W7/L10）、bad48 vs43、RTE .220 vs.198；只声称 RRE 改善，不声称 RR/RTE/bad 改善；dev56 探索非独立确认、p 未校正、σ=10 固定不调；相机链 P0/proxy≠D3 限制保留。

### D3 缓存输入改造 dev56 验证（2026-12-19）

- 用户要求停旧口径、改用 TF-Global D3 缓存（`structural_cache/src`、`tgt_conf_adap_v2` 的 P/NP/wP）并在 dev56 验证。旧全量后台任务已终止（无 full JSON）。
- 实现/产物：`experiments/freereg_swapview/d3cache_proposal.py`、`run_structural_prior.py --input-mode d3cache`、`structural_ind56_v3_d3cache.json`、`validate_d3cache_dev56_v1.json`、`idea-stage/D3CACHE_INPUT_VALIDATION_20261219.md`；版本 `structural_prior_v3_d3cache_20261219`。
- dev56 结果（56对，0 error；耗时 mean23.95s vs旧32.74s）：池 oracle min RRE mean 3.235→3.024，n<5 51→50，n<10 55→55；`rot_cluster10` 选择后 RRE<5 35→36(.643)，RRE<10 54→50(.893)，RRE mean4.953→10.189，median4.373→4.493，RTE .220→.229，RR .339→.321，bad48→48；配对 W/L（新vs旧）RRE<5 6/5、RRE<10 1/5；高27 mean/med 5.99/5.43→13.23/5.86，<10 26→22，<5 13→11（离群 6e2d 6→178.6°、25d3 4.4→121.5°、1c7e 4→20°）。
- 结论：D3缓存输入可用且更快，但目标缓存填洞/raster点云与旧raw目标场不同，导致部分对结构低RRE候选丢失/旋转簇改变，与旧池开发的共识选择头失配，尾部退化明显；当前未重启全量，待确认接口（如缓存提案+旧proxy/重新评审选择头）后推进。


### 结构场系统拆分：统一 D1–D3 + 多 representation（2026-12-19，正式实验前映射）

**研究动机**：D3-cache 直接替换 SPv2 输入造成 dev56 退化；根因是同一 D1–D3 被固化到 D4/D5 专用 2500 点缓存而丢失 SPv2 所需的 dense 源网格/raw 目标场语义。拆分为统一 core + 显式 representation，各分支按需读取，并在固定 dev56 上做 representation 矩阵比较；不再用同一 D4/D5 `.npz` 强塞所有分支。

**代号映射表（所有结果文件/矩阵表统一使用）**
| 代号 | 含义（条件/表示） |
|---|---|
| `d1d3_core` | 唯一 D1–D3 实现：`local_features(stride4) → plane_mixture(kmax6) → continuous_edge_field` raw edge |
| `dense_source_grid` | 源 DA3 depth 全部有效粗格点（dev56 19200 点），`E_s=max(raw_edge*conf,0)`，`vc_s=vc*conf` |
| `point_cache_2500` | 同源 dense D1–D3 场确定性采样 `maxpts=2500, seed=1`（排序索引），单位法向，`wP=raw_edge/max(raw_edge_valid)`，float32 缓存约定 |
| `raw_target_field` | raw z-buffer 可见区（不填洞），目标点原始点云 `X_t=Q[pid_t]`，`w_t=max(raw_edge*conf_t,0)` |
| `filled_target_field` | `tgt_conf_adap_v2` 语义：最近邻填洞渲染→D1–D3→2500 采样，raster 点 `P`，`wP=max((raw_edge/max)*(0.5+0.5*conf),0)` |
| `source_proxy_contract=representation` | 历史主路径：dense 源用 raw dense proxy；point_cache 源用其历史 `edge/max` dense proxy |
| `source_proxy_contract=fixed_dense_raw` | 固定 proxy 控制：point_cache 仍作源 proposal 点，但 proxy dense 源固定为 dense_source_grid raw 场 |
| `rng_mode=independent` | 本次正式矩阵固定：source 法向采样、target 法向采样、rotation 起点三个独立 `RandomState(0)` 流；legacy 单流仅供历史复现 |
| `dense_grid+raw` | `dense_source_grid` + `raw_target_field`（历史主配置语义；rng independent 新版本） |
| `dense_grid+filled` | `dense_source_grid` + `filled_target_field` |
| `point2500+raw` | `point_cache_2500` + `raw_target_field`（历史 proxy contract） |
| `point2500+filled` | `point_cache_2500` + `filled_target_field`（历史 proxy contract） |
| `point2500+raw|fixed_dense_raw_proxy` | 固定 raw dense proxy 的 point2500+raw 控制 |
| `point2500+filled|fixed_dense_raw_proxy` | 固定 raw dense proxy 的 point2500+filled 控制 |
| `rot_cluster10` | 冻结选择头：D4 13 + SP 13=26 槽，所有 26 槽有效才选；两两旋转角、σ=10° Gaussian 核槽位共识 top1；无 GT/无训练/无阈值分类/不读取平移评分 |

**实验计划**：固定 `dev56`（56 对，7 scene×8；非独立确认），6 组合；D4/D5 baseline 为冻结 `tf_candidates_ind56.json` 的 `best_T`（同环境/同评测器重算）；统一的 `rot_cluster10` 选择器；先 QA/命名6 sanity 再全 56×6；锁定 Python3.8.5 环境；分析输出 `representation_matrix_dev56_v1.json`；不调参、不挑组合、不重启全量。相关计划/图：`STRUCTURE_REPRESENTATION_SPLIT_PLAN_20261219.md`、`figures/structure_rep_split_flow.png`。


### 结构场系统拆分正式结果（2026-12-19，dev56 六组合）

- 产物：`output/freereg_swapview/representation_matrix_dev56_v1.json`（`evaluation_complete=True`, 0 eval error, 0 contract failure; 56 对固定分母）；`validate_representation_equivalence_v2.json` passed=true；6 组合 named6 sanity 0 error；legacy fixed/d3cache pair0 候选 maxT=0。
- 主表（scene-macro, RRE<5/<10 计数, mean/median°, RR, bad, RTE mean m）：TF-Global V2 D5 top1 28/52, 5.770/5.435, .321, 46, .216；`dense_grid+raw` 36/54, 4.944/4.430, .357, 46, .225；`dense_grid+filled` 38/55, 4.804/4.192, .214, 49, .220（1 对合法 12 槽 underfill，25 有效候选，已记录）；`point2500+raw` 39/54, 7.655/4.187, .375, 45, .236；`point2500+filled` 37/52, 6.202/4.474, .196, 49, .249；`point2500+raw|fixed_dense_raw_proxy` 与主组 RRE<5/<10 逐对完全一致（RR .357, 45）；`point2500+filled|fixed_dense_raw_proxy` 同样 RRE 逐对一致（RR .179, 50）。oracle n<5：dense raw 47、dense filled 52、point raw 49、point filled 52；oracle min RRE mean 3.329/3.014/3.192/2.870。
- 结论：统一 core/representation 拆分可用；canonical filled 提升 oracle 覆盖但旋转共识选中结果 RR/bad 退化（与只读旋转不读平移、候选簇平移变化一致）；`point2500+raw` RRE<5/RR/bad 最佳但 RRE mean 尾部大；`dense_grid+raw` 综合平衡；proxy 归一化缩放控制显示非主因。dev56 探索非独立，未调参、不重启全量；historical frozen cache vs canonical rebuild/RNG 差异已披露。

### 全量 7Scenes/ScanNet 三组合 vs TF-Global V2 结果（2026-12-20）

- 全量 2629/551 对，3 组合候选 0 error/0 contract failure；evaluators both `evaluation_complete=True`, `n_eval_errors=0`, baseline protocol passed（2629/2629、551/551）。underfill 合法记录（7S 13/33/20，SN 5/5/1；最小槽10/11/12）。
- 7S 固定分母（RRE<5/<10, mean/med°, RR, bad, RTE mean）：TF V2 .4935/.8619, 8.279/5.388, .3286, 2112, .240；dense+raw .5977/.8928, 10.624/4.585, .2849, 2162, .284；dense+filled .5830/.9039,10.201/4.583,.2667,2184,.271；point+raw .6060/.8945,11.128/4.544,.2844,2178,.278。逐对 vs V2 RR W/L 292/413、265/465、277/422 均负。
- SN 固定分母：TF V2 .7843/.9527, 4.959/3.051, .6191, 319, .168；dense+raw .8049/.9407, 8.131/3.113, .4471, 369,.259；dense+filled .8038/.9504,6.806/3.016,.4240,374,.239；point+raw .8009/.9448,8.469/3.258,.4458,365,.251。RR W/L 44/126、33/141、45/127 均负。
- 结论：全量不支持替换 TF-Global V2；RRE<5 覆盖略增但 RRE mean/RR/RTE/bad 退化，ScanNet RRE<10 也退化；dev56 dense+filled “最佳”没有泛化到全量。文档 `FULL_REP_COMPARE_RESULTS_20261220.md`；产物 `full_eval_{7s,scannet}_rep3_vs_tfglobal.json`；非调参、不选最优宣称成功。

### 粗位姿候选契约重构 Anchor-D5（2026-12-20，全量完成）

- 研究动机：全量 3 组合 + `rot_cluster10` 失败（7S RR .285 vs TF V2 .329；SN .447 vs .619）后，回到候选契约本身：旧选择头忽略平移、槽位重复计票、SP/D4 候选无可比评分、无默认安全锚点。目标：统一公共 6DoF 连续似然评分 + 默认 TF-Global V2 锚点，使最终 RR/RTE/RRE 不弱于默认配置；不训练/无 GT/无阈值分类/不调参。
- 代号映射：`Anchor-D5` = 候选 bank {TF-Global V2 默认 top1 锚点 A} ∪ {SP 13 槽 proposal}（D4 13 槽仅扩展消融），逐候选以冻结 TF-Global D5 composite（源 `point_cache_2500` + 目标 `filled_target_field`；obj_sel n_eval400 w_exp2 w_floor0 + 0.05*obj_search n_eval350 w_exp1 w_floor.3；sg.15/st.40）独立重打分取 argmax，并列锚点优先，输出原 T 不精化；`anchor_d5_common_tfglobal_v2` = 该选择器版本；`SP-only` = 去锚点消融；`anchor+D4+SP` = 加入 D4 13 槽扩展；`dense_grid+raw` / `dense_grid+filled` / `point2500+raw` 沿用结构表示映射表。
- 计划/图/结果：`ANCHOR_D5_COARSE_CONTRACT_PLAN_20261220.md`、`figures/anchor_d5_flow.png`、`ANCHOR_D5_COARSE_CONTRACT_RESULTS_20261220.md`；代码 `experiments/freereg_swapview/anchor_d5_selector.py`、`eval_full_anchor_d5.py`。
- 全量正式结果（固定分母 2629/551；`evaluation_complete=True`, `n_eval_errors=0`, baseline protocol passed 2629/2629 & 551/551, 0 contract failures）：
  - 主配置 `Anchor-D5 dense_grid+raw`：7S RR .3330 (baseline .3286), RRE mean/med 7.743/5.336 (8.279/5.388), RTE mean/med .2338/.1917 (.2402/.1927), bad2107 (2112), RRE<5/<10 1497/2333 (1475/2311)；SN RR .6259 (.6191), RRE4.609/3.018 (4.959/3.051), RTE .1632/.1250 (.1679/.1268), bad314 (319), lt5/10 432/528 (427/524)。选中来源 7S anchor2585/SP44（underfill13, min10），SN anchor543/SP8（underfill5, min12）。
  - 另外两 SP representation 的 Anchor-D5 也全指标不弱于基线：7S dense_grid+filled RR .3312/RRE7.784/RTE.2337/bad2103/lt5 1492/lt10 2328；7S point2500+raw RR .3324/RRE7.806/RTE.2341/bad2101/lt5 1498/lt10 2330；SN dense_grid+filled RR .6206/RRE4.703/RTE.1676/bad319/lt5 428/lt10 525；SN point2500+raw RR .6209/RRE4.700/RTE.1676/bad318/lt5 428/lt10 525。
  - 消融：SP-only（无锚点）7S RR .2681/RRE15.916/RTE.3443/bad2211；SN RR .4066/RRE11.255/RTE.2836/bad395，全面退化。Anchor+D4+SP 扩展 7S RR .3404/RRE7.761/RTE.2316/bad2062/lt5 1580/lt10 2334；SN RR .6302/RRE4.495/RTE.1567/bad314/lt5 452/lt10 529，全部指标进一步优于主配置与基线。
  - dev56 探索（非独立）：主配置 RR .3393=基线，RRE mean 5.800<8.554，median 5.376<5.408，RTE .1915<.2258，bad45=45，lt5 26=26，lt10 53>52；anchor55/SP1。
- 诚实披露：主配置锚点为冻结 archive 默认输出（非 GT；真实系统由默认分支运行产生）；当前 py3.8 重跑 D4 top1 的 7S RR .3211 弱于 archive .3286（环境差）；SP 仅在 44/2629(7S)、8/551(SN) 对被选中，贡献有限；dev56 是 full7S 子集非独立确认；计时仅选择评分归档分量，不称端到端 FPS；无训练/无 RoMa/无 FreeReg 分支。

- 评审与修复：先用 Codex `gpt-6-luna` max（当时 `gpt-6-astra` 被账号 model gate 拒绝；ACCEPT WITH FIXES，thread `01a29158-630e-76b0-8d6d-bc65a485abdb`），全部修复后用户在重新登录 Codex，最终 `gpt-6-astra` max 复评 **ACCEPT**（thread `01a29168-323b-7ab1-a799-ca493cecb1f8`）；评审指出非有限候选静默排除、SE(3)自检、acceptance门控、anchor-only缺失、anchor来源/指纹、SP最小槽契约与D5 parity；已全部修复并按 v2 重跑：anchor meta 校验 config/target_dir/complete/n_pairs+sha256 指纹；非有限候选 pair fail；严格SE(3)；invalid metric 入 eval_errors；`acceptance_pass` 独立；`--anchor-only` 身份控制 7S/SN/dev56 identity 全True且指标=baseline；MIN_SP_SLOTS=10；D5 parity 56对 maxdiff 1.39e-17；atomic write。详见 `ANCHOR_D5_REVIEW_20261220.md`。方法定位为 default-branch-anchored reranker，须披露 SP 切换比例低、archive/current-top1 环境差，以及锚点仅保证 D5 分数不下降而非逐对真实指标不退化。

### 两个后续方向前期调研（2026-12-20，仅调研与离线重分析，未启动新实验）

- 文档：`TWO_DIRECTION_RESEARCH_DIRECTIONS_20261220.md`（v2，已按 Codex `gpt-6-astra` max thread `01a29188-1fdc-7880-995a-3721522f4ac2` 的 Major revision 修订）。
- 方向一（冻结候选选择）：7S 主配置仅切换 44/2629（39 改善 RRE、5 变差）；离线重分析 14 候选池显示 1132 个选中 RRE≥5 对中 801 个存在 GT 严格 Pareto 候选（RRE 更低、RTE≤、RR≥），但这只是观测存在性证据，不能证明推理可见可辨识/可兑现收益；RR Spearman 原 0.024 因并列秩实现错误已撤回（921 对全候选 RR=0 未定义；非恒定 1708 对均值 .395）；D5 分数与 −RRE Spearman .224、−RTE .466（仅是候选分布排序相关，非机制分解）。方向一保留 D1-A（冻结 bank 旋转敏感连续评价，不改变输出位姿）、D1-D（proposal 覆盖独立研究）；D1-C 移入 proposal/阶段二；D1-B 仅条件保留并强调证据守恒。
- 方向二（精位姿）：既有 7S RRE<5 56.9%、<10 88.7%、RTE<0.2 55.8%，但角度覆盖不能证明局部收敛盆地；P0 相机链闭合与 DA3 深度误差/尺度可辨识性前置；评审撤销 S2-A 默认主线，保留 S2-C 连续分布/MMD（含独立非学习版）、S2-Cross 跨模态软 2D-3D 对应证据、S2-D 深度不确定性、S2-U 可观测性/模型偏差/跨假设歧义、S2-A 仅在证明刚体变量与独立信息增益后保留。
- 阈值问题：当前 Anchor-D5 无新增质量阈值分类；有限 RRE 改善来自少量切换的尾部修复；现有证据不足以归因于阈值堆叠，也不足以排除连续核尺度/候选生成偏差等泛化因素；连续≠无参数。方向二设计统一观测模型、显式未匹配/部分重叠、约束深度自由度、证据守恒、不设 RRE 硬门控、全量统一评测与成本口径。


### P0 接口契约审计 + 两方向详细设计（2026-12-20，无新方法实验）

- P0 审计文档：`P0_CAMERA_DEPTH_EVIDENCE_CONTRACT_20261220.md`（v2）；脚本 `experiments/freereg_swapview/p0_camera_contract_audit.py`；结果 `output/freereg_swapview/p0_camera_contract_audit_v2_20261220.json`（含 507/251 全唯一图逐图记录）。
  - 状态降级准确：**接口契约统一 + 样本一致性支持；上游生成/采样链尚未完全确证**（不称物理/生成链完全闭合）。
  - 7S 全 507 图：评测 `color_*.png` 经 depth→RGB 重采样（像素中心 0.5+i 约定、K585/K525/D_TO_RGB）比原位 raw_color 更近 503/507=99.21%（中位 MAE 24.71→14.93/255；4 例外 heads/seq-01）；K585 GT depth→target cloud 最近邻 64/64 优于 K525（1.61cm vs4.71cm；target cloud 按 K585 构建，属内部一致性非独立标定）；32 对 pose T_gt=s2t 与 manifest 差 6.8e-16、正交性残差 max|R^TR−I|≤3.16e-4；SN manifest/DA3 job K 逐场景最大差 0、GT深度→cloud 中位 1.57cm、cloud_to_image 与公式差 0。
  - DA3 全唯一图：7S 507 图/SN 251 图 shape 全等、jobs 全 color/K（7S K585、SN 与 manifest 差0）；DA3/GT z ratio 中位 .9838/1.0079；同一 GT z 观测空间+同一 L2 尺度拟合下 z 深度假设残差更小：7S medabs 462/507=91.1%、RMSE 493/507=97.2%；SN 235/251=93.6%；离线 GT-scale 对齐残差中位 4.4/3.6cm（不是在线噪声）；DA3 为米制 z-depth（与官方 focal/300 换算一致）；本地 DA3METRIC-LARGE output_dim=1 DPT 无 confidence，不能假定重存可得。
  - 残余限制：7S RGB 上游生成代码未在库内（统计支持重采样，不证明生成器/4例外）；SN 原 source 在 `/home/data/return/paper_exam/datasets/scannet_source` 可读（31 场景 raw RGB/depth 内参）；按像素中心缩放的 RGB K 与 depth K 屏幕比较 13/31 在 .01px 内、18/31 有 ~2.39px fy/.123px center 差，仍非上游 resize 生成链完整证明；7S color warp 审计用 i+0.5 像素中心而当前反投影用整数网格，0.5px 约定差异已披露不称等同；物理标定/畸变未独立验证；7S 评测 RGB 统计支持使用 sensor depth 辅助重采样（方法入口后不读 GT ≠ 整个输入生产不依赖深度）；若未来发现真实上游契约错误须重评既有结果，不预先豁免。
  - 深度误差/尺度可辨识性：`D_DA3=sD_true+b+δ` 有规范歧义 `s'=s+a,b'=b+c,δ'=δ−aD_true−c`；低维/平滑/低秩/正则不自动消除；需 δ 基底/gauge/与 s,b,pose 联合秩、数据辨识 vs 先验正则分离；单平面/近正视深度-平移歧义；错误 T0 锚点自强化禁止；RGB/DA3/派生结构场非统计独立；T-依赖残差本身不是循环，循环是把同一拟合残差再当独立正确性证据。
  - 跨模态证据/失败判据：明确源侧/目标侧/T依赖/离线GT四级；投影方向 `π(K_s T^{-1} q_t)`；事件语义（RGB 纹理/阴影/反光 vs 深度跳变/轮廓/空洞）、未匹配质量不能退化为全进未匹配/减可见质量提高分数/放大噪声掩盖错姿/重复计权；无纹理/重复结构/单平面退化做诊断不做硬门控；任何上游/物理残余不得称已解决。
- 代号映射：`P0`=相机/坐标/深度证据接口契约审计（接口统一+样本支持，上游待证）；`D1-A`=冻结 bank 旋转敏感连续评价+锚点相对软权衡（只选原 bank 位姿、不改输出、不硬筛选）；`D1-D`=proposal 覆盖补足独立模块（固定预算交错 D4/SP proposal 融合 + 连续多证据验证，2×2 交叉归因）；`D1-B`=证据守恒条件性局部证据（非主线）；`D1-C`=旋转优先+平移重估（移入 Proposal/阶段二）；`S2-Cross`=跨模态软 2D-3D 对应证据精修（事件语义+未匹配归一化）；`S2-C`=连续分布/软对应精修（含独立非学习 MMD-Reg）；`S2-A`=局部区域 SE(3) 因子图（非默认主线，先定义变量/刚体耦合/规范消元/同观测无图对照）；`S2-D`=DA3 深度误差/尺度可辨识性前置；`S2-U`=可观测性/模型偏差/多峰歧义分离横切（单刚体输出用连续MAP/argmax，不软平均SE3）。
- D1-D 专用代号映射（`D1D_FIXEDBUDGET_MULTIEVIDENCE_PLAN_20261220.md` 同表；默认配置命名为 **StructBank-MEV = Structural Interleaved-Bank Multi-Evidence Verification**，内部代码名保留 d1d_fixedbudget_multievidence_v2_20261220）：`old_bank_14`=旧冻结 bank（forced anchor + SP raw 13 槽，7S 实际 11–14 候选）；`d1d_bank_14`=D1-D 固定预算 bank（anchor + rank 交错流 `D4_0,SP_0,D4_1,SP_1,...` 取前 13 个数值唯一 proposal，7S 全部 14 候选；无重复时 7 D4+6 SP，重复补位后 2626 对 7+6/1 对 6+7/2 对 8+5）；`E_D5`=冻结 D5 composite likelihood；`E_normal_dot`/`E_edge_cd`=`FixedSourceViewObjective`（dense_source_grid+raw_target_field）对应分量；`E_rot`=D1-A 多尺度法向核；`E_nn_abs`=源/目标 structural cache 各固定 seed0 抽 ≤400 点、候选 T 下最近邻绝对法向对齐加权均值；`z_*`=当前 bank 内 population zscore（ddof=0，std≤1e-12 置 0）；`d1d_multiev`=v2 冻结权重 `3*z_D5+4*z_normal_dot+2*z_edge_cd+2*z_rot+1*z_nn_abs` argmax（anchor-first tie，输出原 T）；`old_d5`=old_bank_14×D5；`old_d1a`=old_bank_14×D1-A（z_D5+0.1z_rot）；`old_multiev`=old_bank_14×d1d_multiev；`new_d5`=d1d_bank_14×D5；`new_d1a`=d1d_bank_14×D1-A；`new_multiev`=d1d_bank_14×d1d_multiev（主结果）；`all27_d5`=anchor+D4 13+SP 全量 27 候选池 D5 top1（历史对照）；`proposal_contribution_pass`=新 bank 相对旧 bank 的固定预算离线 oracle 覆盖独立通过 flag；`selector_contribution_pass`=`new_multiev` 相对 `new_d5` 指标不劣化 flag。
- 设计文档（v2，按 Codex `gpt-6-astra` max thread `01a291c2-dd5a-75f3-be0c-9d271a72f677` ACCEPT WITH FIXES 修订）：`D1A_D1D_FROZEN_BANK_DESIGN_20261220.md`（增量不等式 ΔRR≥0/ΔRTE≤0/ΔRRE<0、有效pose保护、原位姿联合证据 vs profile/marginalized 分离、评分/输出一致、D1-D预算与2×2归因、先实现/PNG/评审再验证）；`S2_RESEARCH_DESIGN_20261220.md`（S2-Cross 事件语义/未匹配归一化/反退化、S2-C 部分重叠显式模型、S2-A 刚体约束/规范/无图同残差对照、S2-D 规范可辨识、S2-U MAP多峰输出、全流程 threshold-free 与统一验收）。
- 本轮未实现新方法/未跑实验；v2 文档与审计经同一 Codex gpt-6-astra max thread `01a291c2-dd5a-75f3-be0c-9d271a72f677` 复核，最终 **ACCEPT**（关闭方向设计评审，不放行实验；见 `P0_D1_S2_REVIEW_20261220.md`）；本轮未实现/未跑实验，待用户另行决定最小实验设计。

### D1-A 旋转敏感连续证据：冻结 bank 内正式全量验证（2026-12-20，全量完成）

- 研究动机/问题：Anchor-D5 dense_grid+raw 冻结 bank 在 7S 只切换 44/2629 对、RRE 7.743° 相对 TF V2 8.279°；需在冻结 bank 内只选原候选 T、不改输出、不硬筛选、无 GT/训练/阈值分类，在不劣化 RR/RTE 下进一步优化 RRE。提出证据通道：结构缓存法向（源 `point_cache/src`、目标 `tgt_conf_adap_v2`）单位化后固定 seed0 抽 300 normals，候选旋转 `R` 计算多尺度取向核 `E_rot=mean_{κ∈{5,10,25,50}} Σ w_s w_t exp(-κ(1-((R n_s)·n_t)^2))`（不使用平移/GT）；候选内 population z-score（std≤1e-12 置0 数值 guard），`S=z_D5+0.1 z_rot`，argmax anchor-first tie，输出原始完整 T；λ、κ、N、seed 冻结不再按数据集调参。
- 计划/图/代码/结果：`D1A_ROTATION_EXPERIMENT_PLAN_20261220.md`、`figures/d1a_rotation_flow.png`、`experiments/freereg_swapview/d1a_rotation_selector.py`、`eval_full_d1a_rotation.py`、`analyze_d1a_rotation_results.py`、`D1A_ROTATION_EXPERIMENT_RESULTS_20261220.md`。
- 正式全量（`full_eval_d1a_rotation_{7s,scannet}.json`，固定分母 2629/551）：两数据集 `evaluation_complete=True`, `n_eval_errors=0`, 0 contract failure, baseline protocol passed；7S underfill13/候选10..13，选择 anchor2529/SP100（vs T0 anchor2585/SP44，switch62）；SN underfill5/候选12..13，选择 anchor541/SP10（vs T0 anchor543/SP8，switch2）。所有 checks vs T0 与 vs baseline 全 True。
  - 7S（RRE mean/med°, RR, RTE mean m, bad, RRE<5/<10）：TF V2 `8.279/5.388, .3286, .2402, 2112, 1475/2311`；Anchor-D5 T0 `7.743/5.336, .3330, .2338, 2107, 1497/2333`；**D1-A `7.679/5.308, .3366, .2328, 2095, 1520/2339`**。D1-A−T0：ΔRR +.00365、ΔRRE −.0639°/−.0282°、ΔRTE −.00094/−.00158m、bad −12。
  - SN：TF V2 `4.959/3.051, .6191, .1679, 319, 427/524`；T0 `4.609/3.018, .6259, .1632, 314, 432/528`；**D1-A `4.6045/3.0153, .6259, .1631, 314, 432/528`**。D1-A−T0：ΔRR 0、ΔRRE −.00467°/−.00268°、ΔRTE −.000157/−.000159m、bad 0。
  - 逐 pair/风险：7S vs T0 连续 RRE 51 better/11 worse/2567 tie、RR 15/3/2611、RTE 43/19/2567；最坏 scene `redkitchen` ΔRRE +.0446°、ΔRTE +.00316m（其余 scene RRE 均值不劣化）；SN 仅 2 对切换（RRE 2 better/0 worse，RTE 1/1）。选择计时仅评分 7S wall44.83s/mean .190s、SN wall8.10s/mean .159s/12 jobs，非端到端 FPS。
- 当前粗位姿选择阶段总档案排序（同流程、候选契约/指标统一口径，非跨 bank 硬排名）：① D1-A（本实验，anchor+SP13，7S .3366/7.679/.2328/2095；SN .6259/4.6045/.1631/314）优于 ② Anchor-D5 T0（7S .3330/7.743/.2338/2107；SN .6259/4.609/.1632/314）优于 ③ TF V2 baseline（7S .3286/8.279/.2402/2112；SN .6191/4.959/.1679/319）。待定扩展：Anchor+D4+SP bank 在前轮全量 7S .3404/RRE7.761/RTE.2316/bad2062、SN .6302/4.495/.1567/314 在 RR/bad/RTE 更高，但 bank 不同且未做 D1-A；SP-only 全量退化（7S RR .2681/RRE15.916/RTE.3443/bad2211）。（D1-D 正式结果完成后最新排序见下方 D1-D 段：① new_bank×multiev .4642/6.3995/.1910/.7301/1832；② old_bank×multiev .4116/7.5995/.2153/.7688/1939；③ D1-A .3366/7.6793/.2328/.8232/2095。）
- 诚实披露：正式冻结前在全量冻结特征上扫描过规则族/权重并选出本公式（探索性选择偏差，非独立无偏确认）；相对 T0 增量小，SN 仅 2 对切换；具体探索与未采用规则见计划/结果文档；P0 上游证据状态不变；无训练/无 RoMa/无 FreeReg 分支/无阈值分类/无 GT 推理；dev56 是 full 子集 smoke 仅实现校验（dev56 acceptance 未过仅 vs_t0.RTE_mean +.0008，未用于宣称）。外部 Codex 评审（gpt-6-astra max，thread `01a2923c-08f9-7ee1-a806-0fd427ce7a92`）：首轮 REJECT（探索性选择偏差+5 MAJOR+3 MINOR）；工程与归档修复后 delta ACCEPT WITH FIXES；随后完成 val 接入/冻结指纹/联合验收等剩余项并封版。v2 最终复跑记录 `evaluation_complete=True`, 0 eval/contract/D1A failures, baseline protocol passed, historical T0/bank checks passed, common-valid passed, acceptance_pass=True；`check_d1a_joint_acceptance.py` → `joint_acceptance_pass=True`；单元测试 `d1a_rotation_correctness_tests.json` 全通过；探索 450 组合全量归档 `output/freereg_swapview/d1a_rotation_exploration/all_rule_search_results.json`。
- **独立 val 确认（2026-12-20，一次性预声明评测）**：在从未参与 D1-A 规则搜索的 `7scenes_val_subset300_overlap50`（322 对，pair/image/cloud 与 test 零交集）上，GT-free 构建 canonical caches（490 文件 sha256 锁定）、新 TF-Global V2 anchor 与 SP proposals，冻结 D1-A 单次评测通过全部 checks（固定 322 分母、0 errors/contracts、baseline protocol passed、bank+common-valid passed）。val：TF V2 anchor RR .3553/RRE7.538(4.536)/RTE.2267/bad271；T0 .3572/6.666(4.524)/.2145/268；D1-A .3622/6.618(4.440)/.2133/266；D1-A−T0 ΔRR+.00505、ΔRRE −.0477/−.0840°、ΔRTE −.00114/−.00060m、bad−2；D1-A−baseline ΔRR+.00693、ΔRRE −.9201/−.0959°、ΔRTE −.01336/−.00212m、bad−5；D1-A anchor310/SP12 vs T0 anchor317/SP5，switches9（7 RRE better/2 worse, 2 RR better/0 worse）；最坏 scene redkitchen RRE +.0146°/RTE+.00040m；选择评分 wall4.51s/mean.154s（非端到端）。
- 结论：**冻结 D1-A 规则在未参与规则选择的7Scenes val322 上获得独立确认通过**；7S test2629/SN test551 仍为探索性证据，不宣称已独立确认 ScanNet 或双数据集泛化。val 使用当前 canonical cache builder（历史归档 target wP maxdiff .186 已披露，不能称字节级同实现）；tfopt_dev 早期曾用于 TF-Global 优化，因此 val 不是整套上游从未见。详见 `D1A_VAL_CONFIRMATION_PLAN_20261220.md`、`D1A_VAL_CONFIRMATION_RESULTS_20261220.md`、`D1A_ROTATION_REVIEW_20261220.md`。

### D1-D 固定预算多通道 proposal 融合 + 连续多证据验证：7Scenes full 2629 正式完成（2026-12-20）

- 研究动机：用户要求 7S 评测 RR 不弱于 FreeReg raw（scene-macro `0.3978447`）且其他指标不能降低；D1-A 只有 RR .3366（旧 anchor+SP bank），RRE/RTE 虽已优于 raw。诊断将瓶颈拆为 proposal 覆盖（旧 bank oracle RR1 macro .5662）与连续验证排序（D5/D1-A 误选）两独立模块。
- 方案/图/代码/评审：`D1D_FIXEDBUDGET_MULTIEVIDENCE_PLAN_20261220.md`、`figures/d1d_fixedbudget_multievidence_flow.png`、`experiments/freereg_d1d/{d1d_multievidence_selector,eval_full_d1d,analyze_d1d_proposal_coverage,test_d1d_contract}.py`、`D1D_REVIEW_20261220.md`（Codex gpt-6-astra max thread `01a29339-389e-7da1-9c18-aa4166bd8a67`：首轮 ACCEPT WITH FIXES 8项全修；复审 ACCEPT WITH FIXES 无 CRITICAL/MAJOR launch blocker，3 MINOR 修复后启动正式 run）。固定预算 bank = 强制 anchor + rank 交错流 D4/SP 前 13 数值唯一 proposal（atol=1e-9, rtol=0；7S 全 14 候选；无重复 7 D4+6 SP；实际 2626 对 7+6、1 对 6+7、2 对 8+5；旧 bank 11–14；全部生成 23–26 proposal 计入预算，重复 9 次/7 对跳过，未保留 34150 记账闭合）；连续验证头 v2 五通道 `E_D5` + `E_normal_dot`/`E_edge_cd`（dense_source_grid+raw_target_field）+ `E_rot`（D1-A 多尺度法向核）+ `E_nn_abs`（structural cache 固定 seed0 ≤400 点最近邻绝对法向对齐），bank 内 population zscore，权重 `3,4,2,2,1`，argmax anchor-first tie，输出原 T；无训练/GT/阈值分类/精修/RoMa/FreeReg 分支。
- 正式结果 `full_eval_d1d_7s.json`（固定分母 2629，evaluation_complete=True, n_eval_errors=0, n_contract_failures=0, n_d1d_selection_failures=0, baseline protocol 2629/2629 passed, historical D5-all27 & D1-A old-bank parity passed, bank membership passed, raw/D1-A reference 七个验收指标重算与 archived 一致（valid-pair 数单独检查 2629/2629）, common-valid passed, acceptance_pass=True, failed_checks=[]）：
  - FreeReg raw reference：RR .397845，RRE 10.6598/7.1147°，RTE .28446/.19920 m，bad_rate .77219，bad_total 1839。
  - 冻结 D1-A reference：RR .336605，RRE 7.6793/5.3082°，RTE .23283/.19009 m，bad .82318/2095。
  - 2×2：`old_d5` RR .332954 / RRE 7.7432 / RTE .23377 / bad .82607/2107；`old_d1a` .336605 / 7.6793 / .23283 / .82318/2095；`old_multiev` .411613 / 7.5995 / .21530 / .76876/1939；`new_d5` .339389 / 7.8362 / .23260 / .81602/2063；`new_d1a` .350302 / 7.3238 / .22422 / .80595/2041；**`new_multiev`（主结果）RR .464192，RRE 6.3995/4.4861°，RTE .19097/.15522 m，bad_rate .73010，bad_total 1832**；`all27_d5` .340363 / 7.7606 / .23161 / .81561/2062。主结果相对 raw：RR +.066347、RRE mean/med −4.2603/−2.6286°、RTE −.09350/−.04398 m、bad_rate −.04210、bad_total −7；相对 D1-A：RR +.127587、RRE −1.2798/−.8220°、RTE −.04186/−.03486 m、bad −.09308/−263；相对 TF V2 baseline RR +.135566。逐 pair 主 vs old_d5 RR W/L/tie 498/82/2049；主 vs new_d5 463/79/2087。选择源 anchor496/D4 1305/SP 828；new_d5→main switch 2002。
  - 固定预算 proposal coverage（evaluator & 独立 `d1d_proposal_coverage_7s.json` 一致）：old→new oracle RR1 macro .566220→.644248（pooled .649677→.715481，count 1708→1881，+173；gain184/loss11）；RRE<5 macro .771469→.869769（2192→2366；203/29）；RTE<0.1 .456106→.543210（1277→1463；284/98）；same-candidate both5 .385846→.465974（1142→1352；269/59）；raw-success covered macro .282732→.311505（967→1043；81/5），raw RR1 uncovered 340→264。`proposal_contribution_pass=True`、`selector_contribution_pass=True` 独立通过；仅改 selector（old_multiev .4116）或仅改 bank（new_d5 .3394）均无法同时满足全部指标，联合 main 才使 bad_total 1832<raw1839。
  - 成本/计时（明确非端到端 FPS）：48-job formal selection wall 343.89s（parallel wall 7.645 pair/s full attribution workload）；worker latency mean 6.03s/pair（48 并发，median 5.88s，derived 0.166 pair/s，仅倒数非 serial）；full-pool attribution mean total 5.124s（fixedfield build rep 3.174s + full score 1.049s + rot full .775s + D5 full .083s + NN .010s）；retained-bank main verifier replay mean 4.095s（fixedfield 3.616s、rot .413s、D5 .054s、NN .012s；8-pair, 8-worker smoke .9288s/pair，与正式 48-worker 测量条件不同不作匹配比较）；归档 proposal 生成成本 D4 row time_s mean12.46s/median12.39s/sum32763.6s(top wall53.68s)、SP row sec mean60.85s/median58.67s/sum159974.6s(jobs16)，本次未重计时。对记录计时的解释是本方法端到端受冻结 proposal 生成器主导；D1-D selector 增量成本正式 48-worker retained replay 4.095s/pair vs smoke 8-worker .9288s/pair；归档 D1-A selection .1573s/pair 使用 12 workers，条件不同不作匹配速度比较；需优化 fixedfield/rot 才适合实时。
  - 组织现状排序（粗位姿选择，7S full 2629 统一 v2；标注 bank/selector 归属）：① `D1-D new_bank_14×multiev` RR .4642 / RRE6.3995 / RTE.1910 / bad_rate.7301 / bad_total1832（同时优于 raw 与 D1A 全指标）；② `old_bank_14×multiev` .4116 / 7.5995 / .2153 / .7688/1939；③ `D1-A old_bank` .3366 / 7.6793 / .2328 / .8232/2095；④ `old_d5/Anchor-D5 T0` .3330 / 7.7432 / .2338 / .8261/2107；⑤ TF V2 baseline .3286 / 8.2793 / .2402 / .8280/2112；`new_d5` .3394/`new_d1a` .3503/`all27_d5` .3404 另列 ablation，SP-only 等旧退化配置仍靠后。此排序是同一协议下的实验记录，不宣称跨 bank 无偏泛化。
- 诚实披露：v2 权重/通道/交错槽规则在正式冻结前已由 7S full 探索性诊断/网格搜索选出（搜索约束含 bad_total≤1839），本次正式全量是**冻结后复跑验证**而非无偏独立确认；后续泛化需独立 split（val322）或 ScanNet 预声明确认（本轮未做）。fire scene RRE mean 11.78°、heads/stairs RR .27/.22 等场景尾部仍弱；主 vs new_d5 有 79 对 RR loss/155 对 RRE<5 loss；proposal 生成成本高；不宣称实时端到端 FPS。无训练/无 GT 进选择/无阈值分类/无位姿精修/无 RoMa/无 FreeReg 分支；P0 上游证据限制不限改。详见 `D1D_RESULTS_20261220.md`。

### D1-D 默认配置 + ScanNet full 551 评测 + 对比表（2026-12-20，完成）

- **默认配置**：`config/d1d_default.yaml` + `experiments/freereg_d1d/DEFAULT_CONFIG.md` 正式将 D1-D 冻结配置（`d1d_fixedbudget_multievidence_v2_20261220`）作为默认方法；7Scenes/ScanNet 共用同一 anchor+D4/SP fixed-budget bank、五通道权重 `3,4,2,2,1`、无训练/GT/阈值分类/精修/FreeReg 分支，不按 ScanNet 调参。
- **计划/图/代码/评审**：`D1D_DEFAULT_SCANNET_PLAN_20261220.md`、`figures/d1d_default_scannet_flow.png`、`experiments/freereg_d1d/eval_full_d1d_scannet.py`（wrapper 只注册 approved `scannet_full` 七个 sha256；对缺顶层 `n` 的冻结 ScanNet D4 JSON 仅内存补 `n=551`，保留 rows/hash/duplicate/manifest/candidate 检查；原 `eval_full_d1d.py`/selector 字节未改，7S 归档指纹匹配）。Codex gpt-6-astra max thread `01a29373-4473-7913-988c-25a82f0ad8c9` 首轮 ACCEPT WITH FIXES（1 MAJOR wrapper D4 `n`、2 MINOR YAML D4 映射/exit-3 文档，全修）；14/14 单元测试通过，4-pair smoke 通过后跑全量。ScanNet 结果 `full_eval_d1d_scannet.json`：evaluation_complete=True, 0 eval/contract/selection failures, baseline protocol 551/551 passed, historical D5-all27 & D1-A old parity passed, bank membership passed, raw/D1-A reference 七个验收指标重算=archived, common-valid 对 raw 全通过、对 D1-A 仅 RRE mean 失败；`acceptance_pass=False`, failed=`['vs_d1a_reference.RRE_mean_nonweaker','selector_contribution_check_not_passed']`；`proposal_contribution_pass=True`、`selector_contribution_pass=False`（保留全部失败 checks，不调参/不删 pair，作为已完成探索性结果）。
- **ScanNet 551 指标**（7S/ScanNet 对比表见 `D1D_VS_FREEREG_COMPARISON_20261220.md`）：FreeReg raw RR .524640/RRE6.5937(4.3784)/RTE.23732(.17250)/bad .63899/357（IR.28335/FMR.86809）；FreeReg DA3 `da3_prune` .621788/4.8549(3.4708)/.18150(.13338)/.57244/330（IR.53223/FMR.96223）；TF V2 .619132/4.9590(3.0513)/.16788(.12680)/.55489/319；D1-A .625884/4.6045(3.0153)/.16309(.12484)/.54667/314；**D1-D default .707939/4.6781(2.5792)/.14223(.10472)/.44717/253**。2×2/ablations：`old_d5` .625884/4.6092/.16325/.54667/314；`old_multiev` .656497/6.2893/.17918/.51054/291；`new_d5` .630240/4.4945/.15669/.55074/314；`new_d1a` .643908/4.2838/.15318/.52766/301；`all27_d5` .630240/4.4945/.15669/.55074/314。相对 FreeReg raw 与 FreeReg DA3 上述位姿指标全改善；相对 D1-A 除 RRE mean 4.6781 vs4.6045（+0.0736°）略差外其余全更好（RR+.082055, RRE med−.4362, RTE−.02086/−.02012, bad−.09951/−61）；`new_multiev` vs `new_d5` 仅 RRE mean 4.6781 vs4.4945 变差其余全优，故 selector flag false。ScanNet proposal coverage old→new：oracle RR1 .734022→.828979（count414→467, +53; gain58/loss5）、RRE<5 .949261→.956608、RTE<.1 .637486→.775599、both5 .610053→.761506、raw-success covered251→269（uncovered40→22）；proposal_contribution_pass=True。选择源 anchor129/D4 349/SP73；duplicate2（1对）；wall84.12s 48 jobs（parallel wall6.551 pair/s full attribution workload; worker latency mean6.79s非serial）；full-pool mean5.736s；retained verifier replay mean4.502s；归档 D4 time_s mean13.48s/sum7426.4s/top wall239.13s、SP row sec mean78.93s/sum43490.1s/jobs16（未重计时；非端到端 FPS）。
- **7S/ScanNet 对比表** `D1D_VS_FREEREG_COMPARISON_20261220.md`：主表 7S/ScanNet × FreeReg raw/DA3/D1-D default，上下文表 TF V2/D1-A；IR/FMR pose-only=N/A（FreeReg raw/DA3 为 compare summary 实际值）；FPS 脚注区分条件：D1-D 7S/SN 7.645/6.551 pair/s（48-job selection-stage wall，非端到端）、TF V2 归档 time_ours 0.0610/0.0560 pair/s、D1-A selection wall 70.35/70.42 pair/s（12jobs）、FreeReg raw/DA3 N/A未归档。7S D1-D vs FreeReg DA3：RRE/RTE 更好但 RR .4642 vs .5166、bad 1832 vs1729 仍弱；ScanNet D1-D 位姿指标优于 DA3，但 IR/FMR=N/A。诚实结论：7S 目标仍成立；ScanNet 是默认配置的完整探索性落实，不宣称泛化确认通过。
- 文档：`D1D_RESULTS_20261220.md` §6b、`refine-logs/EXPERIMENT_TRACKER.md`、`实验树.md` 已同步；摘要 `output/freereg_swapview/d1d_scannet_summary_20261220.json`；`D1D_REVIEW_20261220.md` 记录两轮 thread 评审与修复。默认配置 `config/d1d_default.yaml`；对比表 `D1D_VS_FREEREG_COMPARISON_20261220.md`。

<!-- ARIS_IDEA_DISCOVERY_EVIDENCE_GATE:START -->
## Evidence Gate
**Status:** PASS

All required stage records, review receipts, artifacts, and report sections are present.
<!-- ARIS_IDEA_DISCOVERY_EVIDENCE_GATE:END -->

- 最终评审修订（thread `01a28d93-4ba2-75d0-83e2-d0bf93b3ad2a`）：evaluation_complete 完整性门控；指标/参考 NaN、标志与 pool/index/T 校验；high27 锁定27、主判据 scene-macro（pooled仅描述）；记录26槽分数/有限性/来源/rank；披露重复计票（D4 unique8-9且56/56对有重复；Structural53/56对有重复）、σ=10固定超参数、自项/并列、输出保留原平移但不参与评分；v2结果不变，仅声称RRE改善。


## StructBank-MEV 架构瓶颈诊断（2026-12-20，离线 GT 归因，不改默认配置）

- **研究动机**：用户要求用冻结 7S/ScanNet 结果、候选级通道值和离线 GT 归因，诊断 StructBank-MEV 当前架构应优先优化哪一部分，并解释为何 ScanNet RR 超过 FreeReg DA3 而 7Scenes 低于 DA3。约束：不调参、不改冻结默认配置、GT 只允许离线误差归因、推理/选择不读 GT、无训练/无 RoMa/无 FreeReg 分支、无硬阈值门控。
- **产物**：计划/结果后修订 `idea-stage/STRUCTBANK_DIAGNOSIS_PLAN_20261220.md`（§6）；流程图 `idea-stage/figures/structbank_diagnosis_flow.png`；诊断脚本 `experiments/freereg_d1d/diag_structbank_bottleneck.py`；JSON `output/freereg_swapview/structbank_bottleneck_diagnosis_20261220.json`；log `output/freereg_swapview/structbank_bottleneck_diagnosis_20261220.log`；结果 `idea-stage/STRUCTBANK_DIAGNOSIS_RESULTS_20261220.md`。Codex gpt-6-astra(max) thread `01a2939f-cce7-7fe2-b67a-83362200a550`：首轮 ACCEPT WITH FIXES（4 MAJOR+2 MINOR，已修并实际运行）；复审 ACCEPT WITH FIXES（无 CRITICAL/推翻数字的 MAJOR，要求修正结论边界与 4 MINOR；已全部落实：结论改为研究顺序非“数据证明最大瓶颈”、组合非“五通道分别必要”、轴改为失败表征、D5 限定精确实证解释、补 miss 条件宏平均覆盖/实测 sum 残差、同步 plan/flowchart 时间记录）。
- **诊断代号映射表**

| 代号 | 含义 |
|---|---|
| `selected_success` (S) | selected 候选 RR=1 |
| `selection_failure_retained_bank_has_RR1` (¬S ∧ B) | 保留 14 槽新 bank 内存在 RR1 候选但选择头选错（bank 内可控损失） |
| `retention_failure_full_pool_has_RR1_not_retained` (¬S ∧ ¬B ∧ U) | 全池 27 候选有 RR1，但被 14 槽 bank 预算丢掉 |
| `generation_coverage_failure_no_pool_RR1` (¬S ∧ ¬B ∧ ¬U) | 全池 27 候选无任何 RR1（proposal 生成覆盖失败；其中可能 DA3 也失败） |
| `da3_success_selection_miss` | DA3 成功、selected 失败、新 bank 有 RR1 |
| `da3_success_outside_bank_retained` | DA3 成功、selected 失败、新 bank 无 RR1（可再分 full_pool_covers / outside_full_pool） |
| `da3_success_outside_full_pool` | DA3 成功、selected 失败、全池 27 候选也无 RR1 |
| `selected_success_da3_fail` | 选中成功且 DA3 失败（本方法相对 DA3 的优势事件） |
| `selection_gap` | `oracle_new_RR1 − selected_RR`（scene-macro；归因上界，不是可承诺收益）= selection failure 率 |
| `shared_witness` | 对 selection miss，取 bank 内 combined score 最高的 RR1 候选作 witness；通道贡献为 `w_k*(Z_witness,k−Z_selected,k)`，五通道和=combined 分差 |
| `rot_term / trans_term / cross_term` | `RMSE² = mean||(R_gt−R_est)p||² + ||t_gt−t_est||² + 2mean((R_gt−R_est)p·(t_gt−t_est))` 的精确三项分解；cross 可负，不是因果贡献率 |
| `axis buckets`（RRE≥5°, RTE≥0.1m, low-RRE/high-RTE, both-high） | selection miss 的描述性离线误差表征，不用于选择/门控 |
| `loo_k` | 诊断性 leave-one-out：冻结权重中去掉通道 k，仅作诊断，不是调参/默认修改 |

- **核心数据（全部 integrity checks 通过；3180 对 argmax/RR/RRE/RTE/oracle parity/witness sum/RMSE² 分解逐对一致）**
  - 7S (n=2629): selected RR .464192，新 bank oracle .644248，all27 .658002，DA3 .516594，raw .397845。失败分区 scene-macro：selected success .4642；selection failure .1801（501 对，pooled .1906）；retention failure .01375（25 对，pooled .00951）；generation coverage failure **.3420**（723 对，pooled .2750，dominant failure）。DA3 deficit：selection miss .09356 + outside bank .12004（full-pool covers .00502 / outside full pool .11502） − selected_success_DA3_fail .16120 = DA3−selected .052402。
  - SN (n=551): selected RR .707939，oracle_new .828979，all27 .850531，DA3 .621788。失败分区 scene-macro：selected .7079；selection failure .1210（70 对）；retention .02155（11 对）；generation **.1495**（73 对，dominant）。DA3 deficit：selection miss .05428 + outside bank .05412（.00714 / .04699） − selected_success_DA3_fail .19455 = −.086152。
  - 误差表征：selection miss 中 RTE≥0.1m 7S 94.0% / SN 92.9%；RRE≥5° 7S 40.3% / SN 17.1%；low-RRE/high-RTE 55.5% / 75.7%；both-high 38.5% / 17.1%。RMSE² pooled mean rot/trans/cross/total：7S .0740/.0607/−.0906/.0441；SN .2214/.1267/−.2405/.1077；两数据集旋转项均值都高于平移项，cross 强抵消，不能预测只改善平移得主要收益。miss 条件 scene-macro 有效覆盖：7S 7/7 scenes 501 misses；SN 25/31 scenes 70 misses。
  - 通道：normal_dot 是 macro RR 最强单通道（7S .4605 vs combined .4642；SN .7031 vs .7079），AUC 最高（.838/.884），LOO 掉点最大（−8.09pp/−5.43pp）；组合相对 only_normal_dot 显著改善 RRE/RTE（7S 17.75°/0.306→6.40°/0.191；SN 5.02°/0.152→4.68°/0.142）。但未证明五通道分别必要：SN loo_nn RR .71361 > .70794 且 RRE/RTE/bad_total 均略优；7S loo_nn RR +0.76pp 但 RRE/RTE 变差；7S loo_d5 RR +0.57pp 但 RRE +3.63°、RTE +0.036m（repair184/regress149）。7S selection miss shared-witness 加权负贡献最大为 D5（pooled −2.148 / scene-macro −1.515；normal_dot pooled −.187 / scene-macro −1.036），仅为该失败集合上的分数归因，不证明 D5 权重过大。实测 witness sum max abs error 7S 3.55e-15 / SN 2.66e-15。
  - 成本（非端到端 FPS）：7S retained verifier 4.095s：d5 1.33%、rot 10.08%、fixedfield(normal_dot+edge_cd) 88.29%（其中 build_rep 3.174s = 77.49% retained）、nn .30%；full-pool 5.124s。SN retained 4.502s：d5 1.45%、rot 10.44%、fixedfield 87.42%（build_rep 3.372s = 74.91%）、nn .68%；full-pool 5.736s。normal_dot/edge_cd 共享 objective 不可拆分边际成本；D4/SP 归档生成成本未重计时。
- **诊断结论（研究顺序，非预注册优先级）**：① **优先研究现有 bank 内的连续证据验证/选择头（组合/校准层）**：已有正确候选但选错 18.01pp/12.10pp 是已有候选池内的可控损失；不要扩容 bank slot（retention 仅 1.38/2.16pp 新增覆盖上界，且扩池会改变 bank 内 z-score/竞争），不要手调权重/阈值/删通道。② **新 proposal 生成覆盖是另一个独立且失败占比更大的目标**（全池无 RR1 34.20pp/14.95pp；其中 DA3 可成功 11.50/4.70pp，其余 22.70/10.25pp 连 DA3 也失败），需要新 proposal 生成策略而非保留槽位。③ 误差轴仅为失败表征：RTE 超阈覆盖绝大多数 miss，但旋转项均值更高且 cross 强抵消，7S 旋转-heavy 子群更大；不能宣称只优化单一轴可得主要收益。④ DA3 反转是事件构成解释（7S selection 9.36 + 覆盖 12.00 − 独有成功 16.12 = +5.24；SN 5.43 + 5.41 − 19.46 = −8.62），尚未解释具体域差异机制。**未修改任何冻结默认配置/权重/阈值/推理路径。**


---

# Idea Discovery Report — “实例场”补结构场（2026-12-20，进行中）

> 研究动机重述：用户观察/假设当前结构场在“纹理多、实例多”的场景不适用，提出构建互补的“实例场”，刚好补上结构场弱势。本 run 严格保持项目约束：training-free（不训练，仅复用已有冻结预训练模型推理需单独披露）、推理/选择不读 GT/标注/ROI、无硬阈值分类门控、不用 RoMa/FreeReg 分支/特征/缓存；不修改冻结默认 StructBank-MEV，先做 idea discovery（文献→候选 idea→查新→外部评审→只读/最小 pilot→细化方案与实验计划）。

## Literature Landscape

### 1. 项目内部证据（必须纳入 landscape）
- **结构场是什么**：唯一 D1–D3 core（`experiments/freereg_swapview/d1d3_core.py`: D1 局部特征 → D2 概率平面混合 → D3 连续 edge field）；SP proposal（`structural_prior_proposal.py`）用 source/target normal 分布（`normal_prior_rotations`）和 normal-conditioned 3D density FFT cross-correlation（权重为结构边 `E_s` / `w_t`）生成旋转/平移簇；D4/D5/FixedSourceViewObjective 用结构 edge/normal/log-depth fields 评分；默认 StructBank-MEV 的五通道也主要基于结构场（D5、normal_dot、edge_cd、rot、nn_abs）。因此结构场同时进入 **proposal 生成** 与 **验证/选择**。
- **结构场在物体密集/纹理场景的弱点线索**：前轮 7S 失败诊断与用户观察指出 c91d/55d 物体多、698 结构突变不明显；DUALPOSE P1 对全量 2629 的平面混合/局部残差/法向摘要未找到跨场景一致的结构稀缺判别，但 scene 内 redkitchen `tr_q90` 等有局部相关（机制未定）。本轮刚完成的 StructBank-MEV 瓶颈诊断（`STRUCTBANK_DIAGNOSIS_RESULTS_20261220.md`）显示：7S selected macro RR .4642 vs retained-bank oracle .6442（selection failure 18.01pp）、全池无 RR1 generation coverage failure 34.20pp；`normal_dot` 是最强单通道，7S 选错时 D5 加权负贡献最大；失败表现为 RTE 超阈为主但旋转项能量也高/长尾。**注意：不能直接把“结构场弱”当已证实因果；本轮需要先验证实例场证据与结构场失败的关系。**
- **旧实例路线为何失败（必须避免重复）**：IVR/实例-顶点（SUN3D/7S 早期）：几何 3D 实例分割在稀疏无色点云上失败、实例粒度不一致、目标无色缺语义身份；SAM3/Mask R-CNN 探针对 source 轮廓有用但 target 不能直接跑 RGB 实例分割，SAM3Only EdgePX 结果弱于 DA3Only；SNAP 点云交互式分割碎裂；Mask3D 未迁移；Coarsepose CP_MAIN 的 SAM3 边/角点+平面验证只在 dev24 accepted 11/24，test24 误接受；DUALPOSE Branch B 用冻结 RoMa 对应（非实例）对 20 对有互补信号但需阈值/尺度等问题。结论：**不能重走“先检测实例→实例图/角点匹配”**，除非有新的可观测机制假设。
- **当前默认冻结结果（离线参考）**：7S 2629: selected RR .4642、oracle_new .6442、DA3 .5166、raw .3978；ScanNet 551: selected RR .7079、oracle_new .8290、DA3 .6218。默认权重/槽规则已冻结用于 7S，不可在未评审前改动。

### 2. 外部文献（新检索 11 篇摘要+元数据级笔记，均落盘 `research-wiki/papers/`；检索记录 `LITERATURE_RETRIEVAL.md`）
- **Promptable instance/concept models**：
  - SAM 3 (`carion2025_sam3_concepts.md`, arXiv 2511.16719)：统一 promptable concept segmentation，短名词短语/exemplar → 所有匹配实例 masks + identities；图像检测器+视频 tracker+presence head；SA-Co benchmark。**边界**：图像/视频有颜色，不解决无色点云实例身份；概念词表质量敏感。
  - SAM 3 Promptable Concept Maps (`wu2026_sam3_concept_maps.md`, 2611.25747)：提示 SAM3 semantic path 可产生连续 concept maps（非仅实例 mask），但论文的 UNVEIL 需 LoRA 训练；提醒“连续实例/概念场”是值得探索的方向，但不能把训练适配当零样本。
- **Object/instance-aware cross-modal registration/place recognition**：
  - G2IA (`jiao2026_g2ia_instance_aware.md`, 2606.15287)：VGGT 几何先验+实例特征 descriptor；重排验证局域实例形状与相对布局；image-to-LiDAR place recognition，非 6DoF、依赖训练特征。
  - PROSE (`chen2026_prose_trainingfree.md`, 2606.16569)：training-free RGB 双侧 object-level 3D scene graph + VLM 匹配 + same/different 验证 + 刚体共识；我们的 target 无色单帧，不对称，不能直接搬。
  - ZeroReg (`wang2024_zeroreg.md`, 2312.03032)：多视图 RGB foundation models 对象定位/语义匹配 + scene graph 图匹配 + 匹配对象内点匹配；依赖多视图彩色，非无色 target 单帧。
  - CrossWeave (`warrier2026_crossweave.md`, 2610.40525)：稀疏 2D-3D 对齐监督 + OT 聚合，scene/instance retrieval；训练式，非位姿。
  - MIRETR (`yu2024_miret.md`, 2404.04557) 与 3DFMNet (`zhang2024_3dfmnet.md`, 2411.07740)：cluttered 多实例 3D-3D registration 的 instance-aware superpoint/mask/focusing；证明实例隔离有机制价值，但需 3D 训练与模型点云假设。
  - SG-PGM (`xie2024_sg_pgm.md`, 2403.19474)、OpenSGA (`chen2026_opensga.md`, 2605.10484)：3D scene graph partial matching / open-world alignment；训练式/依赖对象图。
  - Top-I2P (`an2025_topi2p_explore_opendomain.md`, IJCAI 2025) 与 Hg-I2P (`hg_i2p2026_heterogeneous_graph.md`, 2603.27969)：SAM 分割区域构成拓扑/异构图，但训练式且训练期拓扑用 GT 投影 IoU。
- **Continuous instance field**：
  - Consistent Instance Field (`wu2025_consistent_instance_field.md`, 2512.14126)：连续概率时空表示（occupancy × conditional instance distribution）+ deformable Gaussian 可微 rasterization；是“连续实例场”的概念近邻，但需逐场景训练+mask 输入，非配准/非 training-free。
- **空白判断**：已有文献要么训练式、要么双侧 RGB、要么 3D-3D 多实例/检索；**目前未见**“training-free、单帧 RGB→无色点云、源侧连续实例场 + 目标侧纯几何可观测场、作为结构场互补的 proposal/verification 证据”的方法。同时，直接把源 SAM3 语义身份投影到目标/做实例图匹配在这项目里已有负面先验，需要新机制假设而不是检测+匹配。

## Ranked Ideas

（12 个候选机制详见 `idea-stage/INSTANCE_FIELD_DISCOVERY_PLAN_20261220.md` §2；此处给筛选后的排序与理由；外部 Codex brainstorm/评审回复后如有修订会记录在同文件。）

### 保留并进入 pilot 评估的 Top 3
1. **PICF — Pose-conditioned Instance Consistency Field**（推荐主 pilot）
   - 机制：source 用冻结 SAM3 的 soft mask/presence 生成连续实例成员场 `M_s` 与实例边界场 `B_s`，经 DA3 提升到 3D；target 无色点云用 raw z-buffer depth 生成连续 depth-discontinuity field、可见表面与自由空间场；对候选 T 投影源实例场，计算连续 `E_boundary`（对象边界↔target 深度不连续/遮挡边）、`E_surface`（实例内部↔target 表面深度连续核）、`E_free`（自由空间/遮挡不一致）。不依赖 target RGB/实例 ID。
   - 为什么强：source 实例提供结构场没有的**对象级闭合轮廓与区域成员约束**；target 几何场无色可观测；可直接进入当前诊断出的 selection head（7S selection failure 18.01pp / SN 12.10pp），也可以作为后续 proposal 的评分项。
   - 最小 pilot：固定 7S dev56 + SN md5 前16；GT-only observability 对照 + frozen bank 候选 AUC/top1/paired repairs/regressions/互补性；SAM3 soft logits、固定 prompt、无阈值。
   - 主要风险：与已有 fixedfield edge/depth 共线；SAM3 只在 source 有颜色/概念限制；目标深度边界在稀疏渲染下有洞；若 GT 位姿下也不优于错位控制则 kill。
2. **IF-SP — Instance-Interior-Weighted Structural Prior（proposal 覆盖分支）**
   - 机制：把现有 SP 的 source structure edge 权重 `E_s` 换成/融合实例 interiorness 场（对象表面内点、排除边界/背景噪声），保留 normal-distribution rotation + normal-conditioned 3D density FFT translation，生成新的 proposal 分支；target 仍用纯几何结构权重或几何对象性场。目标：补 generation coverage 34.20pp/14.95pp（largest failure partition），而非改 selection 权重。
   - 风险：target 无色侧若需要对象性场会撞旧 3D 实例分割失败；计算 ~60s/pair；需先证明 PICF 中 target 几何可用，且新分支能提出当前 full27 没有的 RR1。
3. **SIPF — Soft Instance-Partition / Affinity Field（双场连续谱表示，探索备选）**
   - 机制：source 实例亲和 + 3D 邻接形成连续实例图；target 几何深度不连续阻断的亲和图 → 连续区域/谱 embedding；候选 T 对齐投影软分区/互信息。更接近“连续实例场”的理论形式，但 target 分割不稳定、谱符号歧义，风险最高，先作为 PICF 的 `E_part` 诊断，若信号强再独立推进。

### 已淘汰/降级（避免重复旧失败或低新意）
- **TGIF / Contour-Layout Proposal**（目标几何软实例分割 + 源对象形状/OT 布局）：重复 IVR/几何 3D 分割碎裂失败，target 无色无语义身份，风险高。
- **IIF-Refine**（实例内局部 ICP/轮廓精化）：坏粗位姿无法救回，且与现有精化/ICP 重叠。
- **PCM-Field**（SAM3 semantic path concept maps）：论文 UNVEIL 需训练，本地接口是否暴露未训练 semantic path 未验证；不作主线，若接口验证可作工具。
- **Inst-Text/Query field**：仅换开放词表/外部 VLM，不构成 target 几何场机制。
- **IFF-Fusion / Instance-Weighted FixedField**（只在现有 fixedfield edge 上乘 mask/加权）：可作为 PICF 的廉价消融对照，单独作方法新意低。

### Codex brainstorm 修订（thread `01a293c0-15fe-7ce3-b237-9d064f2bedb1`）
按结构性新意与可证伪性，新增/提升候选：**② 有向遮挡所有权场**（source 软实例边界方向+DA3深度 vs target 完整点云在源视角渲染的有向深度变化；必须胜无方向/方向打乱/DA3-only 对照）、**⑥ 实例相关深度误差场**（实例分组协方差解析边际似然；必须胜匹配秩/能量伪分组）、**④ 对象布局复合势 proposal**（多对象共同 SE(3) 非线性复合势，不能退化为整场密度相关；14 槽 budget）；**① 软分区—扩散关系场**（置换不变共归属 vs target 几何扩散核，作为下一优先级）；③⑦⑧降级/对照。Pilot 1 立即实现 **②**（并入 PICF probe 的 directed occlusion components + controls）、并保留 ①/PICF 的 boundary/surface/free-space 作为诊断对照；⑥④ 在 pilot 结果后按 kill criteria 决定是否进入下一最小实验。

### Idea 质量/可实现性排序（初筛，待 pilot 证实）
- PICF（高可行性、中高机制新意、可立即最小 pilot） > IF-SP（中可行性、直接补覆盖短板） > SIPF（高机制新意、高实施/失败风险） > FSC/IBF（PICF 的分解消融） > 其余淘汰/降级。


## Novelty Verification（实例场 run，2026-12-20）

- Codex `gpt-6-astra(max)` thread `01a293d5-ba28-7a23-a411-96fabce06191`：**四项均为 PROCEED WITH CAUTION**；建议验证顺序 ②有向遮挡 → ⑥实例相关深度误差 → ④对象复合势 proposal → ①分区-扩散关系场。没有依据批准任何一项的宽泛“首次”主张；有证据的工程创新可继续，但必须补齐对标链并做严格对照。
- **② 有向遮挡所有权**：最近机制先例 **Rotter et al., Remote Sensing 2022**（冻结 Mask R-CNN 车辆掩码，比较上沿内外两带 LiDAR 深度，最大化“外侧远、内侧近”有向差校准旋转；目标端无需 RGB/身份/CAD，但依赖车辆上沿固定假设、多帧硬筛选、只校正旋转）；**Calib-Anything (2306.02656)**（单侧 SAM 掩码 + 投影点云，掩码内法向/反射/几何分组一致性，无训练但依赖初始化）；**EdgeCalib (2310.16629)**、**PAIRS-Calib (Sensors 2026)**（SAM 边界/距离场需外参优化）；**PHOSA (ECCV 2020)**（实例掩码+渲染深度+ordinal depth loss，但有实例 mesh 与身份）；方向边缘/轮廓位姿优化谱系 Bileschi/Choi/FDCM/D²CO/PWP3D/SRT3D/ICG、P2ORM/Theiner、MoDGS；SAM-6D/FoundationPose/FreeZe 已有 mask/bbox/render-refine 验证。必须区分：我们不做目标实例分解、不依赖车辆/近真值初始化/只旋转；单侧实例边界+两侧有向深度差在单帧不完整无色目标点云上的全局 SE(3) 选择是否**可靠并补充结构评分**是待证命题；raw logits/无阈值只是实现约束不是创新。
- **① 分区—扩散关系场**：对标图匹配/functional maps/**Spectral Gromov-Wasserstein**（Mémoli）/GW 谱聚类（Chowdhury-Needham）；同实例 ≠ 几何扩散可达（接触 vs 遮挡断裂），必须论证可观测几何承接机制，否则只是换核。
- **④ 对象布局复合势**：对标高阶几何匹配（Bansal-Daniilidis）/Global Hypotheses Verification（Aldoma）/G2IA/PROSE；`prod L_j` 取负对数仍是加性，必须给出真正对象间关系/排他分配/互可见性约束并证明改变 proposal，不能只是重加权；14 槽是公平预算不是创新。
- **⑥ 实例相关深度误差场**：对标随机效应/低秩 GP（`r=Ab+eps` 可解析得 Σ=Σ0+τ²AAᵀ，公式本身非新）、DepthCov/COMO/DeepFactors；新意仅在冻结实例成员场构造误差相关结构、避免实例内相关 DA3 误差被重复计独立证据；需验证候选固定时 log det 常数不影响排序、按可见性删观测不可比、实例偏置吸收真实位姿误差；对照需同对角方差独立噪声/空间分区相关噪声/实例分区相关噪声（仅打乱实例编号无意义）。
- **G2IA 提升对标**：全文 §III-C 已用 source mask frustum 截取目标点云 + DBSCAN 形状/布局重排（learned place recognition）；不能以“它做 retrieval”排除其机制相关性；我们的区别必须落在 training-free 单帧 6DoF、directed occlusion ownership、严格 DA3-only/伪分区/无方向对照与增量证据。
- 结论：Novelty 为 **PROCEED WITH CAUTION**（positive receipt）；文献曾遗漏的直接先例（Rotter 2022/Calib-Anything 等）必须写入 related work 与实验区分；不宣称首次，不在 pilot 后未经评审直接改默认。


### 2026-12-20 实例场 Pilot 1（② 有向遮挡所有权）结果：机制 NO-GO（详 `INSTANCE_FIELD_PILOT_RESULTS_20261220.md`）

- **研究动机**：检验用户“结构场不适用于纹理多/实例多场景，能否构建实例场互补”的第一可证伪机制（Codex brainstorm ② directed occlusion ownership）。Pilot 样本：7S canonical dev56（56 对，7 scenes）+ ScanNet 固定规则 `PICF-P1-20261220` 16 distinct scenes×1 pair（16 对）；固定分母、非按结果选样；GT 仅离线评测/observability；默认 StructBank-MEV 未改。
- **实现/评审**：`experiments/freereg_instancefield/{prepare_pilot_pairs,sam3_instance_field,instance_field_probe,texture_premise_diag,test_instance_field_units}.py`；流程图 `idea-stage/figures/instance_field_pilot_flow.png`；SAM3 raw `forward_grounding`（model.eval+inference_mode，无 processor 过滤，same max-magnitude query signed boundary vector，Gx/Gy/B float16 缓存；cache key resolved source_rgb+sha1）；5 项 unit tests 全过（pose direction good rmse 4.64e-16 vs wrong 1.534；zero evidence=0；synthetic occ directed 1.0 vs flip .0008；free_safe matched/penetration/back/empty；query permutation+duplicate invariance）。Plan/code review thread `01a293ce-8c54-7060-b9c0-f6ea5f20e73b`：ACCEPT WITH FIXES（7 MAJOR 已全部修复后才运行；旧版 NO-GO）；novelty thread `01a293d5-ba28-7a23-a411-96fabce06191`：四项 PROCEED WITH CAUTION，补充 Rotter 2022/Calib-Anything/EdgeCalib/PHOSA/P2ORM/SAM-6D/FoundationPose/FreeZe/DepthCov 等对标链。
- **核心结果（scene-macro；72 对；GT offline；raw query=4000/prompt 不是实例数）**：
  - 7S (56, oracle 37): existing_combined RR .5000 / RRE 5.232/4.694° / RTE .1735/.1420m / bad .7143/40 / AUC .8685。**inst_occ_dir RR .2857 / RRE 23.565/12.558° / RTE .4009/.2812m / bad .8393/47 / AUC .5669 / repairs-regressions 1/13 / ΔRR −.2143 CI[−.304,−.125]**。对照：undir .3036 AUC .5909；signflip .2857 AUC .5289；shuffled .3214 AUC .5343；spatial_shift .2500 AUC .5511；DA3-only .3214 AUC .5983；cross_mn_gw .3036 AUC .6081；cross_gn_mw .2857 AUC .5701；surface .2321 AUC .5263；boundary .3036 AUC .5828；free_safe .1964 AUC .5143；combined+occ_dir_w1 RR .4821；conditional residual AUC .4966/.4962。
  - ScanNet (16, oracle12, AUC defined11, NA1): existing_combined RR .5625 / RRE 10.591° / RTE .2131m / bad .5000/8 / AUC .8972。**inst_occ_dir RR .3750 / RRE 15.229° / RTE .2831m / bad .6875/11 / AUC .4063 / rep-reg 0/3 / ΔRR −.1875 CI[−.375,0]**；undir .4375 AUC .4662；signflip .375/.4405；shuffled .3125/.3952；spatial .1875/.3246；DA3-only .375/.4222；cross .375/.4004, .375/.3959；surface .4375 AUC .7518；boundary .500 AUC .6409；free_safe .5625/.8778（one-sided 语义，GT observability 反向，不作正向证据）；combined+occ_dir RR .5625；conditional residual AUC .3787/.3804。
  - GT observability near(±3°/±.05m)/far(±15°/±.25m) scene-macro GT−controls：7S occ_dir .00088/.732、.00135/.857 vs **occ_undir .00108/.768、.00159/.839；occ_da3 .00089/.643、.00127/.732；occ_shuffled .00102/.625、.00152/.732**；SN occ_dir .00189/.875、.00266/.875 vs **occ_undir .00182/.875、.00276/.938；occ_da3 .00242/.812、.00302/.875**；surface 7S .00828/1.0、.00994/1.0；SN .01689/1.0、.02018/1.0。GT-depth offline intervention 提升差值但 occ_dir 仍不及 surface/DA3-only。
  - 纹理前提 full 2629/551：7S grad_mean 全局 texture→selected_RR AUC .4158，五分位 .617→.410，selection-failure .209→.322，**但 within-scene Spearman mean −.030、within-scene AUC .479；标准 partial Spearman 控制 scene+overlap 仅 −.008（SN +.045）**；SN grad_mean AUC .5018，熵 .5525；within-scene weak/reversed。=> 当前代理下“纹理多→结构场失效”场景内不支持；控制 scene+overlap 后全局相关基本消失（但不能断言完全由 scene 组成造成），也不能用整体 RR 证明结构场因果失效；实例多无有效度量（SAM3 raw query 恒 4000，不是实例数）。
  - 成本：SAM3 共 63 unique source frames（1 smoke + 62 batch；0.86s/frame，4000 raw queries/frame）；probe 72 对（修正控制后）184.8s（field2.1s、candidate57.7s、controls99.1s、GTdepth20.3s）；非端到端 FPS。
- **判定**：按预注册 kill criteria，**② directed occlusion ownership 机制 NO-GO**（directed 不优于 undirected/DA3-only/shuffled；候选 AUC 低于随机/远低于 combined；融合和 conditional residual 无增量）。用户“纹理多”前提目前无 within-scene 证据；实例场所有形式未被否定，但本轮唯一实测机制失败。文献先例（Rotter 2022 等）说明不能宣称首次实例边界投影验证。默认 StructBank-MEV 保持冻结，未改配置/权重/阈值。


## External Critical Review（实例场 run，2026-12-20）

- **Brainstorm / 机制评审**（thread `01a293c0-15fe-7ce3-b237-9d064f2bedb1`，gpt-6-astra max）：建议保留 8 个机制 ①–⑧，优先级 ②有向遮挡所有权 → ⑥实例相关深度误差 → ④对象布局复合势 → ①分区-扩散关系场；要求 raw SAM3 绕开 processor 阈值、source/target 不对称不强制实例编号、区分真正实例机制与已有几何/残差通道。
- **Plan/code review**（thread `01a293ce-8c54-7060-b9c0-f6ea5f20e73b`，gpt-6-astra max）：**ACCEPT WITH FIXES；修复前 NO-GO**。7 项 MAJOR（GT pose c2i 方向、SAM3 cache key 冲突、free_safe 符号、dataset/scene-macro 指标与 fixed denominator/RRE/RTE/bad_pose、raw SAM3 forward_grounding/inference_mode/resize-sigmoid 顺序、same-query signed boundary/zero evidence/controls/support normalization/free-space synthetic cases、采样与 within-scene texture 前提）全部修复并通过單元测试后才运行 pilot。
- **Novelty check**（thread `01a293d5-ba28-7a23-a411-96fabce06191`，gpt-6-astra max）：四项 **PROCEED WITH CAUTION**；明确最近先例 Rotter 2022（车辆实例边界有向深度校准）、Calib-Anything、EdgeCalib/PAIRS-Calib、PHOSA/P2ORM、SAM-6D/FoundationPose/FreeZe/MoDGS、DepthCov/COMO/DeepFactors、Spectral GW/G2IA；不能宣称首次或把工程实现/无阈值本身当创新。
- **Pilot 后 critical review**：thread `01a293e5-0c34-74b0-b789-9d1e176002c6`（gpt-6-astra max）——② **ABANDON**；整体实例场 **PROCEED WITH CAUTION**；优先⑥（候选实验前需先解决逐query soft membership、离线误差相关性前提、固定方差仅变相关、完整对照与缺失观测数学处理，未完成前 NO-GO）→④→①；native semantic_seg/PCM 工具核验；控制变换旋转/平移 bug 已修并重跑（候选级结果不变）；默认未改。


### Ranked update after Pilot 1（2026-12-20）
- ② 有向遮挡所有权机制：**NO-GO**（pilot 结果见 `INSTANCE_FIELD_PILOT_RESULTS_20261220.md`；directed 不优于 undirected/DA3-only/shuffled，candidate AUC .567/.406 vs combined .869/.897，conditional residual/融合无增量；纹理前提 within-scene 不支持）。
- 下一优先级（待外部研究评审后细化，不宣称已验证）：**⑥ 实例相关深度误差场**（实例只作为源深度误差相关分组，不要求 target 实例身份；需真实实例分组 vs 空间/面积匹配伪分组 vs 独立噪声；目标冻结 bank 选择头可回收增量）；其后 **④ 对象布局复合势 proposal**（等槽位/等搜索、真正对象间耦合、防退化为整场密度相关）与 **① 无身份分区–扩散关系场**；native SAM3 `semantic_seg`/PCM 冻结接口留作可选核验。
- **没有任何新默认修改**；StructBank-MEV 冻结配置/权重/阈值未动。


### Research Review 结果与代码纠错（thread `01a293e5-0c34-74b0-b789-9d1e176002c6`）
- Verdict：② 有向遮挡所有权 **ABANDON**（触发 kill）；整体实例场方向 **PROCEED WITH CAUTION**；下一步优先 ⑥ 实例相关深度误差 → ④ 对象布局复合势 proposal → ① 分区—扩散关系场；native SAM3 semantic_seg/PCM 作为工具/表示审计。
- 发现并修复控制变换 bug：旧 `CONTROL_SPECS` kind `near/far` 旋转被 `'rot' in kind` 错当平移（±3m/±15m）；改为 near_rot/near_tr/far_rot/far_tr + 单测，重跑 72 对。候选级 RR/AUC/融合不变（②仍 NO-GO），仅 observability/GT-depth 更新：7S occ_dir near/far +.00012/.625、+.00101/.804 不优于 undir +.00010/.554、+.00112/.821 / shuffled +.00043/.536、+.00115/.714 / spatial +.00045/.500、+.00120/.696；SN occ_dir +.00145/.812、+.00223/.938 vs undir +.00127/.812、+.00225/.938，DA3-only +.00185/.688、+.00282/1.0。GT-depth intervention 7S occ_dir +.00048/.750、+.00129/.911；SN +.00127/.562、+.00288/.812；仍不优于 undir/DA3-only 对照。
- 指标披露修正：AUC 可定义分母 7S 37/56、SN 11/16（12 oracle pair 中 1 NA；总16对另4对全负）；surface/free_safe 分母含 front(T) 非完全固定源分母，free_safe 空支持0>负分，SN .8778 不作正向证据；纹理标准 partial Spearman 控制 scene+overlap：7S grad_mean −.008、SN +.045；entropy 为全图直方图谱熵非局部纹理；诚实动机改写为“未支持纹理越丰富结构场越不适用的普遍关系；对象复杂度未有效测量”。
- ⑥ 候选实验前硬性条件：保存逐 query 低分辨率 soft membership（现有 M_s/B_s/Gx/Gy 不够；需 permutation/duplicate/prompt重复/重叠 mask 计票测试）；离线 DA3-vs-GT log-depth error 相关性前提（真实实例组 vs 空间/几何/伪分组，失败即停）；固定边际方差 diag(C)=1，Σρ=σ²[(1−ρ)I+ρC], ρ∈{0,1/2}（主ρ=1/2），Δℓcorr=logpΣ1/2−logpσ²I，σ 固定不调；对照包括对角、全局共同偏置、空间平滑、DA3几何、行置换 PCP^T；logdet 固定时为常数；**缺失观测/coverage 数学处理是硬性 NO-GO 前置**（空支持/删点压力测试，不能 GT 调罚项）。当前 ⑥ 仍为提案，不能说可运行或有正信号。


## Instance Field Run — Final Summary / Next Steps（2026-12-20）

- **问题重述**：结构场在纹理多/实例多场景是否可用实例场补足？结论：**用户前提目前证据不足；首选实例场机制②已失败；整体实例场方向仍可谨慎探索但尚无正面候选可改默认。**
- **Literature/Nolvety**：新检索/落盘 24+ 篇（SAM3/SAM3 PCM/G2IA/PROSE/ZeroReg/MIRETR/3DFMNet/CrossWeave/Consistent Instance Field/SG-PGM/OpenSGA + 13 篇 novelty 对标 Rotter2022/Calib-Anything/EdgeCalib/PHOSA/P2ORM/SAM-6D/FoundationPose/FreeZe/MoDGS/DepthCov/COMO/DeepFactors/SpectralGW）；novelty **PROCEED WITH CAUTION**，不可宣称首次实例边界投影验证/深度协方差新算法。
- **Pilot 1（② directed occlusion ownership）**：7S dev56 + SN16 distinct scenes（RULE PICF-P1-20261220），raw SAM3 forward_grounding 无过滤，same-query signed boundary，固定 source denominator，unit tests 6/6 pass（含控制变换修复）。候选结果：7S occ_dir RR .2857/AUC .5669 vs combined .5000/.8685（rep/reg 1/13，ΔRR −.2143 CI[−.304,−.125]）；SN .3750/.4063 vs .5625/.8972（0/3，ΔRR −.1875）。修正 near/far 控制后 observability：7S occ_dir near/far +.00012/.625、+.00101/.804 不优于 undir/shuffled/spatial；SN +.00145/.812、+.00223/.938 低于 DA3-only +.00185/.688、+.00282/1.0；GT-depth offline intervention 不救。**② ABANDON**。
- **纹理前提（full 2629/551）**：7S grad_mean global quintile RR .617→.410 但 scene+overlap 标准 partial Spearman −.008、within-scene ρ −.030/AUC .479；SN +.045/.5018；不能断言纹理因果，也不能断言完全由 scene 组成；实例多未测（raw query 恒4000非实例数）。诚实动机改写为“未支持纹理越丰富结构场越不适用的普遍关系；对象复杂度未测；检验实例关系能否提供结构场外几何约束/误差结构，不预设其必然有效”。
- **下一候选**：research-review **PROCEED WITH CAUTION**（thread `01a293e5-0c34-74b0-b789-9d1e176002c6`）建议 ⑥ 实例相关深度误差 → ④ 对象布局复合势 proposal → ① 分区-扩散关系场；native SAM3 semantic_seg/PCM 工具审计。⑥ 候选选择前硬性条件：逐 query soft membership 缓存与计票测试、离线 DA3-vs-GT log-depth 误差相关性前提、固定 `diag(C)=1`/`ρ∈{0,1/2}`/`Δℓ_corr`、对角/全局偏置/空间/几何/行置换 `PCP^T` 对照、**统一缺失观测数学处理与空支持/删点压力测试（未完成前 NO-GO）**。详见 `INSTANCE_FIELD_NEXT_PROPOSAL_20261220.md` §4、`refine-logs/FINAL_PROPOSAL.md` 2026-12-20 节、`refine-logs/EXPERIMENT_PLAN.md`。
- **默认不变**：StructBank-MEV 冻结配置/权重/阈值/推理路径未改；selector/evaluator SHA256 与正式结果指纹一致。
- **Artifacts**：plan `INSTANCE_FIELD_DISCOVERY_PLAN_20261220.md`；results `INSTANCE_FIELD_PILOT_RESULTS_20261220.md`；next `INSTANCE_FIELD_NEXT_PROPOSAL_20261220.md`；flow `figures/instance_field_pilot_flow.png`；code `experiments/freereg_instancefield/`；outputs `output/freereg_instancefield/`；contract `idea-stage/docs/research_contract.md`；logs in tracker/tree.


---

## 2026-12-21 方向修订（用户否决 ⑥；新方向 IABEF，未实现/未运行）

- **用户指令**：上一版候选⑥“太麻烦、动机很奇怪”；要求重新思考研究动机、修改实例场研究方向。本轮不改默认/不实现/不跑候选实验。
- **否决⑥**：⑥ ICEF（实例相关深度误差协方差/GP/边际似然/缺失观测模型）撤下主路线，仅留历史；不将 ⑥ 的计划当验证。
- **新动机（重写）**：“结构评分按可见样本累积证据，区域面积与位姿判别力未必一致；检验源侧实例面积再权能否在冻结几何与选择流程下，提供超过对象性权及空间伪权重的稳定增量。”（Codex review 复述）。不再声称“纹理多→结构场失效”、错误独立/纹理相关、等实例票或隐藏支持不获益。
- **新方向：IABEF（Instance-Area-Balanced Evidence Field，实例面积平衡证据场）**：
  - 源侧冻结 SAM3 raw `forward_grounding`（20 prompts×200 queries，无过滤/无阈值）→ 每 query 软 mask `m_k`、置信度 `c_k`、源网格面积 `A_k=Σ m_k` → `r_k=c_k m_k/(A_k+ε)` → `b=max_k r_k` → `b̃=(b+δ)/(mean_valid(b)+δ)` → `w_inst=0.5*b̃+0.5`；δ 固定，无阈值分支。
  - 只改源侧总权重：`w_t_new=q_t·B[M·w_inst](x_t)`，其中 `B` 冻结 masked-bilinear 算子、`M=vn_s`、`q_t=w_eff_norm(t)`、原 `dot_t` 不变；`normal_dot_area=Σ w_t_new dot_t/Σ w_t_new`。`w_inst≡1` 必须分数与最终选择精确复现冻结 `normal_dot`（硬契约）；另设固定源分母对照。
  - 主评价：仅将冻结组合中的 `normal_dot` 替换为 `normal_dot_area`（权重 d5=3/normal_dot=4/edge_cd=2/rot=2/nn=1 及 z-score 不变），冻结 14 槽 bank 选择；先看无面积 objectness `max c_k m_k`，再看面积版；保留单通道结果。
  - 对照/kill：均匀权、无面积 objectness、空间移位/置换伪 mask、面积匹配几何伪分区、固定源分母、纯权重敏感性（仅报告）、query/prompt 重复/嵌套/软 mask 压力、空支持/删点压力（不要求任意删点都不升分）；两数据集 selected RR 主终点，scene-macro RRE/RTE/bad_pose、repairs/regressions+bootstrap CI、AUC NA 披露；GO 需胜全部对照且各自 CI 下界>0，点估计>0但CI含0判 INCONCLUSIVE，任一数据集方向不一致/对照不胜/恶化则 NO-GO；含 SAM3 完整流程 FPS 与缓存单列。
- **外部评审**：Codex CLI fallback（MCP 当前不可用；proxy 修复网络）gpt-6-astra(max) fresh session `01a29659-f4ad-78a3-afaa-34075c2180d0`，**ACCEPT WITH FIXES**（先导实验方向，不是贡献成立）；CRITICAL-1 归一化/小mask安全、CRITICAL-2 均匀权数学契约、MAJOR-1 隐藏支持、MAJOR-2 lock/重复碎片/一物体一票、MAJOR-3 证伪范围/CI/FPS 全部已修入修订文档 §8。
- **产物**：`idea-stage/INSTANCE_FIELD_DIRECTION_REVISION_20261221.md`（§8 评审记录）；`idea-stage/docs/research_contract.md`（已改为 IABEF）；流程图 `idea-stage/figures/instance_measure_field_flow.png`（脚本 `draw_instance_measure_flow.py`）；评审 prompt/output `output/instance_field_rethink/`；brainstorm output `brainstorm_codex.md`（优先面积平衡①）。默认 `config/d1d_default.yaml`、StructBank-MEV selector/evaluator 未改；未写 IABEF 代码、未运行新 pilot。

## 2026-12-21 研究动机复述（Codex 方向评审结论）
- **研究动机**：结构评分按可见样本累积证据，区域面积与位姿判别力未必一致；检验源侧实例面积再权能否在冻结几何与选择流程下，提供超过对象性权及空间伪权重的稳定增量。
- **结论**：IABEF 可在修正归一化与支持契约后开展冻结先导实验，但小 mask 安全性、等实例计票和隐藏支持不获益均不能作为既有保证；定位为源侧实例加权验证的增量工程假设，不宣称首创/新实例测度。


---

## 2026-12-21 IABEF 实验执行结果（/experiment-bridge；NO-GO）
- 已实现并运行 IABEF（`experiments/freereg_instancefield/{sam3_area_weight,iabef_probe,test_iabef_units,test_sam3_area_units,test_iabef_mask_stress_units}.py`），流程图 `idea-stage/figures/instance_measure_field_flow.png`；Codex code review round1 REJECT（session `01a2966b-d8ee-7a41-aea6-06f4fbb7abf2`）→ round2 ACCEPT WITH FIXES（session `01a29677-5c1e-74f2-88ed-e61f86b1b4a5`）；全部 CRITICAL/MAJOR 修复并单测/smoke 验证；未开第三轮（规程最多两轮）。
- 结果（固定 72 对；GT 仅 offline）：7S primary `combined_replace_normal_dot_area` RR .5000 vs uniform .5000（Δ0 CI[−.0536,+.0536], rep/reg 1/1）vs spatial .5000（Δ0, rep/reg 1/1）；SN primary .6875 vs uniform .5625（Δ+.125 CI[0,+.3125], rep/reg 2/0）vs spatial .6875（Δ0, rep/reg 1/1；spatial bad .375 vs .4375，AUC .9308 vs .8568）。fixed-denom RR差0；单通道/无面积无一致增量；低dot删点 area 34/72 选择翻转、combined 20/72。
- 判定：预注册 KILL（7S ΔRR=0/方向不一致、未胜空间对照、CI下界未>0）→ **IABEF NO-GO**；默认未改、不调参、不宣称有效/首创。成本：SAM3 63帧 52.4s；probe 72对 157.43s（非controls 121.26s）；粗端到端 ~0.41 pair/s（不含controls）/~0.34 pair/s（含controls+stress），未优化非默认 FPS。
- 产出：`output/freereg_instancefield/iabef_results.json`（+log）、`iabef_mask_stress_units.json`、`area_fields/`（63帧）、`area_extract_v2.log`；`refine-logs/EXPERIMENT_RESULTS.md` / `EXPERIMENT_TRACKER.md` / `实验树.md` 同步；详见 `INSTANCE_FIELD_IABEF_RESULTS_20261221.md`。


---

## 2026-12-21 Run：纹理多/实例多场景的人类自然观察架构（run `instance-observation-20261221`）

### 0. 当前问题诊断（先回答用户）
- **不是性能/优化问题**。IABEF 代码经两轮外部代码评审（round1 REJECT → round2 ACCEPT WITH FIXES，全部落实）；单测 5+2+1 通过；`w_inst≡1` 精确复现冻结 `normal_dot`（分数 maxabs=0、最终选择一致）；固定 72 对、冻结 14 槽 bank、GT 仅 offline、无阈值门控。
- **机制结果**：7S primary `combined_replace_normal_dot_area` RR .5000 vs uniform .5000 vs spatial .5000（Δ0）；ScanNet .6875 vs uniform .5625（Δ+.125 CI[0,+.3125]）但 vs spatial .6875（Δ0；spatial AUC .9308/.bad .3750 更优）；固定源分母 RR 差 0；删点压力大量翻转（lowdot: area 34/72，combined 20/72）。按预注册 KILL → **IABEF NO-GO**。
- **根因是观察/对应架构缺口**：IABEF 只在既有像素级冻结 `normal_dot` 证据上做源侧面积后验权重；观察单元、对应生成、验证都没有变（仍是一批像素/同一法向核），没有新增“看见什么、如何对应、为什么这个位姿能解释场景”的信息。把排序算得更快/更省不会改变 ΔRR=0。
- **与“关键结构边缘”架构对比**：它成立是因为先定义稳定观察对象（源结构边/角点，目标几何边/平面交线），再做跨模态对应与验证；纹理多/实例多场景需类比地先立**人类自然观察流程**，而不是往 dense field 再加权。上一轮全量诊断也未支持“纹理越多→结构场越差”的简单因果；因此新架构以“杂乱多实例下如何组织观察/对应/验证”为问题，不断言纹理是已证因果。

### 1. Literature Landscape（2026-12-21 observation architecture run）
- 检索/记录：Crossref 查询 `scene graph image to point cloud registration`、`support relation 3D scene point cloud objects`、`object-centric RGB-D registration training-free`、`human visual attention object correspondence point cloud`、`occlusion reasoning 3D scene graph registration`（原始元数据 `output/instance_observation_rethink/crossref_queries.json`）；新增元数据笔记 `research-wiki/papers/vizor2026_viewpoint_invariant_scene_graph.md`、`rah3dsg2026_relationship_hierarchical_scene_graph.md`；深读本地相关笔记：`chen2026_prose_trainingfree.md`、`wang2024_zeroreg.md`、`sg_reg2025_scene_graph.md`、`xie2024_sg_pgm.md`、`an2026_hgi2p_bridging_modalities.md`、`jiao2026_g2ia_instance_aware.md`、`sam6d2023.md`、`foundationpose2023.md`、`freeze2023.md`、`sparsegraph2026_i2p_hypothesis.md`、`an2026_exsim3_2d3d_pruning.md`；记录 `research-wiki/LITERATURE_RETRIEVAL.md`。
- 邻近工作版图：
  - **免训练对象级场景图**：PROSE（双侧 RGB 序列 + VLM 对象实例匹配 + 高度先验 + 几何共识；目标侧有 RGB/语义）；但我们的 target 是无色点云，不能直接照搬实例身份。
  - **对象 scene graph 消歧**：ZeroReg（多视图彩色对象定位+语义+空间关系图匹配）；SG-Reg/SG-PGM（学习式语义场景图配准/部分图匹配）；Hg-I2P（学习式 2D/3D 区域异构图 + 投影一致性剪枝；依赖训练与语义/3D 分割）。对象/关系/图匹配本身已有强先例。
  - **对象/实例引导位姿验证**：G2IA、SAM-6D、FoundationPose、FreeZe（源 mask/裁剪/渲染验证；部分训练式）；支撑/遮挡/可见性/解释式验证也不是全新概念。
  - **训练无关 2D-3D 假设/剪枝**：SparseGraph-I2P、Ex-Sim(3) 涉及学习式 patch 匹配外围/多假设选择/尺度扰动；不能认领“多假设”或“深度一致性”。
- **空白定位**：现有对象级方法多假设两侧均可颜色/语义、或需训练；未见直接同设的“training-free、单帧 RGB+DA3 → 无色点云、以承载面上的物体—可见占位关系组织假设生成与可观测性约束验证”的人类观察流程。仅能说**未检索到**，不能宣称不存在/首创。

### 2. Ranked Ideas（架构级候选，来自 Codex brainstorm + 本地综合）
Codex brainstorm（gpt-6-astra max，session `01a296e9-4552-77c0-b223-dbaaf659c75d`）提出 5 类观察架构并排 ①＞③＞②＞④＞⑤；本次筛选（约束：source RGB+DA3，target 无色点云，无训练/GT/硬阈值，固定预算/低延迟，能接 14 槽或产新候选，不能只是旧评分加权/包装）：

| Rank | 架构候选 | 人类观察原则 | 相对 IABEF 的新增 | 主要风险/判定 |
|---:|---|---|---|---|
| **1** | **SSCOF 承载面—物体星座观察流程（本 run 主候选）** | 先看房间骨架/承载面；再看面上物体可见占位/高度/间距星座；用支撑/布局/可见性解释候选；分歧驱动固定一轮局部复看 | 新观察单元（承载面卡片/物体可见占位卡片/目标占据峰）+ 星座假设生成 + 解释账本 + 可拆卸复看；不是权重 | 目标无色无 ID、split/merge、DA3 平面/尺度误差、部分观测/重复家具；需观察审计和严格对照 |
| 2 | 重复/对称 **多置换假设展开**（Codex ③） | 先承认重复，找打破重复的端部/支撑/邻域结构 | 显式 enum 固定数量置换假设，多峰候选；不是把单个对齐当唯一 | 完全对称单帧不可辨；点云截断假端点；可作为 SSCOF Stage C 基础能力 |
| 3 | **候选分歧驱动的主动复看/解释验证 overlay** | 人会对最能区分假设的邻接区域再看一眼 | 在固定 bank 上选分歧观察单元+固定一轮重渲染/采样+账本；不是新分数 | 若只重排旧候选或同数据重复计算即包装；应可拆卸、等成本随机复看对照 |
| 4 | **遮挡/可见性顺序关系流程**（Codex ②） | 先看谁挡住谁、露出的后景 | 随视角可见性对应+独立遮挡处验证 | 依赖初始视角；DA3 把纹理误作深度边；仅在有可见表面支撑时保留；后置，不同时扩张 |
| 5 | 普通对象卡片/场景关系图匹配（PROSE/ZeroReg 风格改 light target） | 物体卡+关系图匹配 | 对象图匹配但目标无语义 | 极易与已有对象/场景图先例重叠、目标峰无身份难对应；仅作 SSCOF 的普通几何图对照，不作独立新方向 |
| 6 | 连续表面剖面/转折次序延续（Codex ④） | 沿形体连续看至转折 | 剖面次序对应 | DA3 系统偏差沿整段；初始视角大偏差失效；仅作备选 |
| 7 | 通过开口看后景/围合结构（Codex ⑤） | 看间隙里露出的后景 | 开口+后景共同约束 | target (N,3) 无采集视点不能证明空洞/自由空间；不成立风险高，后置 |
| 8 | 仅关键结构边/平面交线扩展到实例边界 | 原关键边缘架构自然延伸 | 边界更多、语义界 | 之前②有向遮挡/边界场 pilot NO-GO；新增信息不足，包装风险 |
| 9 | 新 dense “实例场/占位场”连续加权 | 对占位/支撑做新 dense score | 仅换特征再做像素加权 | 与 IABEF 同类架构缺口，未增加显式对应/解释；排除为主方向 |
| 10 | IABEF 面积/其他 soft-mask 后验加权 | — | 无新观察 | 已 NO-GO（72 对否证），停止 |

**主候选选择理由**：SSCOF 把“实例多”转成“承载面上的可见占位布局”这一可利用关系，是人类可观察、双侧可提取（源 SAM3+DA3，目标纯几何高度场），并可独立生成候选/解释验证；不依赖目标语义/颜色，不是 dense 加权；保留关键结构边缘作为房间骨架与无承载面路径。备选不并行扩张两套完整架构；重复/对称置换作为 Stage C 基础能力优先；遮挡关系仅在有可见表面证据时再考虑。

### 3. Novelty Verification（SSCOF）
- Reviewer：Codex gpt-6-astra(max) fresh session `01a296ed-b04c-75f3-acad-2ed7ece3acfb`；记录 `output/instance_observation_rethink/novelty_codex.md`。
- **Verdict：PROCEED WITH CAUTION**（值得进入外部 critical review；尚未确立独立机制创新，不是录用判断）。
- 最近邻与差异：PROSE 最接近免训练对象级路线，但双侧 RGB 序列/VLM 实例匹配，SSCOF 是单帧 RGB→无色点云、用几何占位替代跨侧实例身份；ZeroReg 多视图彩色对象图消歧，SSCOF 无目标外观；SG-Reg/SG-PGM 学习式语义图；Hg-I2P 学习式区域异构图；G2IA/SAM-6D/FoundationPose/FreeZe 已有 mask/渲染/实例验证先例；SparseGraph/Ex-Sim(3) 已有假设选择/多假设先例；支撑关系/可见性/遮挡/解释式验证不能仅凭命名主张新。
- 可能增量：**不对称部分观测下，以承载参照组织可对应占位关系，并在粒度不一致/未观测下限制解释过程使用不可观测证据**；须通过普通几何图/常规验证对照确认，不能声称首创/首次免训练对象图/场景图/支撑面配准。
- novelty fixes 已写入：对象/占位允许 split/merge 多对多；区分遮挡/接触不可见、点云空洞、真冲突证据；复看明确改变采样/核验操作且固定预算；保留承载面缺失/非桌面场景，不缩小任务；允许冻结预训练模型先例资格。

### 4. External Critical Review（SSCOF）
- Reviewer：Codex gpt-6-astra(max) fresh session `01a296f1-39bf-7ab0-8756-e9fbad2ea166`；记录 `output/instance_observation_rethink/review_codex.md`。
- **Verdict：PROCEED WITH CAUTION**（核心假设“承载坐标下的占位关系能提供额外跨模态约束”未被否定，值得 refinement/计划；尚不支持有效性/创新成立）。
- **最强反方攻击**：共享物理场景≠共享可测星座；源 mask 是可见轮廓、目标峰是采样表面，都不代表完整物体/真实接触；错误观察可经 C 生成自洽位姿、D 用“未观测”解释矛盾、E 重算同数据确认自身 → 自证循环/昂贵包装。
- **CRITICAL-1 观察契约未闭合**（已修入草案 §2.0）：明确坐标系/尺度/来源（源 DA3 预测深度米制且记录不确定性；目标原生云坐标）、法向符号、重力来源；逐字段标 observed/inferred；target 无采集视点→**删除目标自由空间断言**；禁止候选通过缩小证据分母获益。
- **CRITICAL-2 硬约束落地**（已修）：稳定平面/占位峰/候选接近复看不得藏阈值门控；改连续支持/固定数量候选/固定一轮局部计算，不引入复杂概率模型；SAM3 raw/固定 prompt，不逐例人工挑/阈值筛选。
- **MAJOR**（已修）：默认 StructBank-MEV 冻结；C 生成贡献用独立等槽预算验证，D/E 用相同 bank；不能只在重排旧候选时宣称新对应机制；无承载面场景统一走结构路径，不按场景标签切换/删样。
- 其他攻击/保留风险：目标无色、DA3 尺度/形状偏差、单帧部分观测、重复/对称、split/merge、同帧复看不读取新细节=伪复看、固定候选数≠低延迟；回应已写进草案/计划（固定证据归属、同区公平复看、等成本随机复看对照、timing含基础模型）。
- 评审建议：D/E 可拆卸，先保留 A–C；D 先做最小证据核对，不写无观察依据的悬空/接触断言；重复/对称置换作为 C 基础能力；遮挡关系后置；不同时扩张两套完整架构。

### 5. Refined Proposal（架构先行；不填模块/公式）与最小计划
- **SSCOF 流程**（见 `idea-stage/figures/observation_arch_flow_20261221.png`，脚本 `draw_observation_arch_flow.py`；详细草案 `output/instance_observation_rethink/architecture_draft.md`，建议作为项目记录归档）：
  1. **A 观察房间骨架/承载面**（source: RGB+DA3 平面/重力；target: 几何平面/重力；继承 key structural edges；记录 provenance/uncertainty；保留无承载面路径）。
  2. **B 读承载面上的可见占位**：source mask+DA3 → 可见 footprint/高度/中心/相对支撑布局（不称完整物体）；target → 支撑面上高度/占据峰/可见 footprint（无目标语义/ID；空格/未观测标 unknown；允许 split/merge）。
  3. **C 承载星座对应→位姿假设**：重力/法向/支撑面范围 → 面配对；固定预算显著观察卡/占据峰（连续支持，不阈值挑）→ 几何属性+相对星座关系 → 固定数量位姿假设；含 split/merge 与重复/对称置换；独立等槽预算验证生成贡献，可接冻结 bank 作对照/fallback。
  4. **D 解释账本（最小证据）**：固定证据归属/分母（重复 mask 不重复计票；候选不能缩分母）；只用 observed 证据核对支撑/接触、可见占位布局、可见表面遮挡/一致性；unknown 不充当矛盾/正证据；账本必须改变候选决策，不是日志；无目标自由空间断言。
  5. **E 固定一轮局部复看**：每 pair 固定执行一次（不阈值触发），选连续分歧最大的预注册区域，对全部候选同区公平地提高采样/局部解析/重渲染；必须读取首轮未处理细节；等成本随机复看对照；可拆卸；同帧复看不称独立新视点。
- **最小诊断/实验**（详细见 `refine-logs/EXPERIMENT_PLAN.md`）：先 M0 观察审计（固定 72 对 + 另设确认集；重采样/mask split-merge/DA3 扰动下的卡片稳定性、覆盖/失败类型；不算 oracle 上界）；M1 等预算/等槽架构对照（结构基线、普通几何图、承载星座、+账本、+复看、等成本随机/均匀复看、承载归属打乱、等规模伪分组、latency-matched 结构基线；D/E 同 bank；C 独立 slot；控制节点/点数/候选/复看次数）；主终点 scene-macro RR + 全部 pose-valid RRE/RTE/bad_pose/有效输出率；真实对应才报 IR/FMR；含基础模型端到端 FPS/P95 + 缓存单列。预注册 GO/KILL：最小有意义收益两数据集 scene-macro RR 均≥+.01 且净修复>0；首轮 FPS≥基线 80% 并公布绝对值；确认集收益 CI 上界未达要求→停止承载星座主张；账本不改变决策删除；复看不优于等成本随机/均匀复看删除；CI过宽只判证据不足；难例不删、不降任务为桌面配准。
- **当前状态**：仅方向/架构设计与外部评审；未实现 SSCOF 模块/公式、未跑新 pilot、默认 StructBank-MEV 和 `config/d1d_default.yaml` 冻结未改；IABEF 已停止；下一步需用户批准后先跑 M0 观察审计，不先堆公式。

### 6.1 M0 观察审计执行结果（2026-12-21；朴素布局卡 NO-GO）
- 实现/评审：`experiments/freereg_objlayout/{source_owner_cards,objlayout_probe,test_objlayout_units}.py`；流程图 `idea-stage/figures/objlayout_m0_flow.png`；Codex 审读 round1/round2 REJECT→全部修复→round3 **ACCEPT WITH FIXES**（仅2 MINOR，已修并加回归，单测10/10 PASS）；记录 `output/instance_observation_rethink/objlayout_code_review*`。
- 运行：冻结 SAM3 63 帧 owner 缓存提取 97.6s（GPU0，仅推理）；smoke 2 对 0.77s；全量固定 72 对观察审计 8.83s（无跳过/无空云）；默认未改。
- 结果：7S 20 组合 selected RR 0.1429–0.2500（基线 0.5000，repairs 0–2/regressions 14–21），SN 0.2500–0.5000（基线 0.5625，repairs 0–2/regressions 2–5）；GT vs near control 布局距离差 ~0.0005–0.0013（尺度 ~0.09），winNear 0.588/0.635；SAM3 vs 几何源对照无一致收益（7S 560 次 490 ties/33 wins/37 losses；SN 160 次 130 ties/17 wins/13 losses）；seed argmin 一致率 0.580/0.594。
- 诊断：source top-mass 选中大片背景/非物体卡，target 无支撑/重力/实例结构只是 kmeans 空间块；尺度/拓扑不匹配；对称最近质心距离对 ±3°/±5cm 近位姿几乎不变；未建模部分可见/split-merge/一对一对应与解释账本。
- 判定：该朴素“关键物体布局”构建 **NO-GO**，不进入 M1；只否证实现，不否证 SSCOF 架构。下一步需先做承载参照/重力/占据峰对象级观察，并验证近位姿敏感性后再进布局星座匹配。完整表/诊断/命令见 `idea-stage/SSCOF_M0_LAYOUT_AUDIT_RESULTS_20261221.md`。

### 7. StructBank-MEV 架构优化诊断入口（2026-12-21，多表示提案池+跨目标场证据）
- 用户指令：停止实例场研究，回到 StructBank-MEV 找架构问题并优化，7S full 2629 目标 RR > FreeReg DA3 `0.5165937284327083`，RRE/RTE/bad 不劣于 D1-D default（精确 `RRE_mean 6.399527139830122`、`RTE_mean 0.19096631022938285`、`RRE_median 4.486135669613754`、`RTE_median 0.15522161549337232`、`bad_pose_rate 0.7300973237067412`、`bad_pose_total 1832`、`n_valid_pairs 2629`），不训练/无 GT 进选择/无硬阈值/不改默认。
- 诊断假设：当前 D5 已使用 filled 目标场；需要检验的是 FixedSourceViewObjective 的目标场表示及与候选来源/表示的交互，以及有限 proposal 槽仅覆盖 raw 表示的问题；冻结仓库已有 dense_grid+filled 与 point2500+raw 提案。检验多表示候选集合（`pool_unique` 去重全池、`bank_b14_rr4` 四流 14 槽）与 raw/fill 双目标场证据（`M_raw5/M_fill5/M_dual_avg(主等权对照)/M_dual(次要加权)/单通道`）能否提高选择；候选代号表见 `idea-stage/MULTIREP_BANK_EVIDENCE_PLAN_20261221.md` §2。
- 评审：Codex gpt-6-astra(max) round1 session `01a297fe-ba2c-7723-883e-8dcb38e353c3` **ACCEPT WITH FIXES**；已按 8 条最小修正（冻结 bank 去重/槽位 4/3/3/3、pool_unique 去重、M_dual_avg 等总权重对照、严格 candidate_id/pose_hash 连接与 GT 两阶段隔离、指标分母/无效位姿/IR-FMR 契约、配对修复恒等式、明确 screen_pass 与探索披露、成本分项、流程图同步）。代码 round1 REJECT（C1/C2/M1-M5+MINOR）→ 修复；round2 REJECT（RRE/RTE 列长度、GT 文字、计时名称、文档）→ 已补 strict_join_check+负例、措辞/计时/文档同步；11/11 单测 PASS，limit=2 Phase-1 smoke 通过（2对/5.0s，不加载 GT 指标缓存/归档）；待再次代码准入评审后运行 7S full 2629 诊断。
- 代码/图：`experiments/freereg_multirep/{build_allrep_metrics,multirep_diag,test_multirep_units}.py`（pipeline 已复制）；`idea-stage/figures/multirep_evidence_flow.png`；7S full 结果已回填 `idea-stage/D1E_MULTIREP_RESULTS_20261221.md`。
- 后续对照（2026-12-21，用户“可以，做这个对照，并且也要评测 scannet。”）：计划 `idea-stage/MULTIREP_CONTROL_SCANNET_PLAN_20261221.md`、图 `idea-stage/figures/multirep_control_scannet_flow.png`（`draw_multirep_control_scannet_flow.py`）；设计评审 Codex gpt-6-astra(max) session `01a298a2-24d8-73c0-bbba-c450ea293437` **ACCEPT WITH FIXES**（已按四格配对/不称显著、ScanNet all 7×3+3参考+辅助条件、reuse sha/旧 6×3 不变/落盘屏障、sanitized/K/T 约定、AGENTS v2 断言、真实数据流图修正）。代号映射：`M_raw5_geomx2 = 3zD5 + 8z_raw.normal_dot + 4z_raw.edge_cd + 2z_rot + 1z_nn`（几何总权重 12、仅 raw，与 `M_dual` 同权重分配对照；geom6 对照 `M_raw5` / `M_dual_avg`）；代码在 `experiments/freereg_multirep/{multirep_common,build_allrep_metrics,build_inference_manifests,multirep_diag,test_multirep_units}.py`，19/19 单测 PASS；code round1 REJECT（reuse覆盖、旧6×3缺项绕过、Phase1加载GT pose、proposal重复覆盖、无效位姿schema拒绝、pose_hash唯一性误判、差值不全、逐pair计时累计）已全修并生成无GT白名单推理manifest；code round2 ACCEPT WITH FIXES（仅 MINOR 计划 sp_filled 候选数 11–13 已修，无 CRITICAL/MAJOR）。**已执行**：7S control 复现旧 6×3 max diff 0；pool_unique `M_raw5_geomx2` RR .528249 / RRE 7.660692 / RTE .188736 / bad 1679（screen/nonworse=False），`M_dual` .542424 / 6.298839 / .169255 / bad 1639；同 geom 权重12 `M_dual` vs `M_raw5_geomx2` RR +.014174（paired 91/49）、RRE mean −1.3619°、RTE mean −.0195m、bad −40。ScanNet full 551 default 复现 .707939/4.678130/.142233/bad253；primary `pool_unique×M_dual` RR .732451 / RRE 4.605133 (med 2.456057) / RTE .129975 (med .097330) / bad .399161/224 / valid551，vs default ΔRR +.024512、ΔRRE −.072996、ΔRTE −.012258、Δbad −29，checks/screen/nonworse 全 True；ScanNet `M_raw5`(.744575)/`M_raw5_geomx2`(.740977) RR 更高但 RRE mean 5.0672/5.0481>default → screen False；geomx2→dual ScanNet RR −.008525 但 RRE −.443°/RTE −.00634m/bad −4。完整 7×3/差值/覆盖/per-scene 见 `idea-stage/D1E_CONTROL_SCANNET_RESULTS_20261221.md`；单测 19/19；7S reuse validation+refresh 61.56s、ScanNet Phase1 194.42s/24 workers（均非端到端 FPS），Phase2 6.99s/1.62s；默认未改；探索性/迁移诊断非独立确认，不称统计显著或双向协同。ScanNet 待评测（候选配置 default:false）；默认配置未改。

### 6. 研究动机（复述，供记录）
在纹理多、实例多的室内场景，人不会逐像素比纹理：先看稳定的房间骨架/承载面（地、墙、桌面等），再看承载面上物体的可见占位、高度、相对布局/遮挡，用整体解释核对候选位姿，遇到歧义再看最能区分假设的一处观察。SSCOF 要把这一“参照面→占位星座→假设→解释账本→固定一轮复看”的观察流程先立起来；训练无关、源 RGB+DA3、无色目标几何、无 GT/标注/硬阈值，模块与公式后填。

## 2026-12-21 新用户指令：RGBDScenesV2 test 判据 + 自然 RR 证据方向（替换旧“暂不测 RGBDv2”）

- 用户明确要求：用 **RGBDScenesV2 test**（`/home/data/return/paper_exam/datasets/RGBDScenesV2`，curated `matchable_20261021`）作为评判数据集；希望以**更自然的方式**达到 RR 提升（类似 D5 连续结构似然），而非依赖多表示候选池扩张或手调 z-score 权重。旧记录中“RGBDv2 暂不测试”从本节起按用户新指令失效。
- 数据口径：原始 497 -> curated 468（按 curated README 规则排除 29）-> overlap>=0.5 231（原始 overlap>=0.5 242，其中 curated 规则再排除 11；82 唯一图/82 唯一云；scenes 11/12/13/14=20/41/73/97）；只称“既有人工规则筛选集合”，不称逐对人工确认。GT/传感器深度只在离线 Phase-2 evaluator；推理/选择跳过 GT 与 overlap 等 GT 派生字段。
- 位姿约定：`T_gt_c2i=inv(image_pose)@cloud_pose`（cloud→image）；`T_gt_i2c=inv(T_gt_c2i)`；候选统一为 `T_i2c`（image→cloud）；evaluator 按 AGENTS v2 取逆后算 RR/RRE/RTE。
- 计划/图/代码：`idea-stage/RGBDV2_NATURAL_RR_PLAN_20261221.md`（v2）；`idea-stage/figures/rgbdv2_natural_flow.png`（`draw_rgbdv2_natural_flow.py`）；`experiments/freereg_rgbdv2/`（R0 八个脚本 + 复制 `pipeline/`）。
- 设计评审：Codex gpt-6-astra(max) **ACCEPT WITH FIXES**（已全部修入 v2：anchor/D4 分开契约分别保存、推理白名单移除 overlap、显式 T 方向、冻结 B14 定义与 D5-only 共同 D5 重算、retention gap 失败归因、D6/互支持/联合似然的新增量与物理边界、无效/完整性/FPS 口径、R1 从首次 R0 GT 选择起为探索性、流程图 GT 边界仅包围离线 evaluator、树/映射登记）。

**RGBD-v2 代号映射（2026-12-21）**

| 代号 | 含义 |
|---|---|
| R0_anchor | TF-Global V2 anchor：`run_rgbdv2_anchor.py`，npz 原 dtype(float32) + `solve_continuous(seeds=(0,1), stage2_top=4)`，单独运行 |
| R0_D4 | `run_rgbdv2_d4.py`，npz float64 + `solve_continuous(seeds=(0,1), stage2_top=4, n_cand_top=20)`，单独运行 |
| SP_raw / SP_filled / SP_point | `run_rgbdv2_sp.py` 三表示：`dense_source_grid+raw_target_field` / `dense_source_grid+filled_target_field` / `point_cache_2500+raw_target_field`，proxy=representation, rng=independent |
| B14 | 冻结 bank：anchor + ≤13 个 rank 交错去重槽（D4 与 SP_raw 轮流）；允许欠填，anchor-first tie，不保证 14 个不同姿态 |
| M_raw5 | 默认 StructBank-MEV 选择：五通道 bank 内 zscore 权重 D5=3, raw.normal_dot=4, raw.edge_cd=2, rot=2, nn_abs=1 的 argmax |
| D5-only_B14 | 同一 B14 上以共同 D5 composite `S_sel+0.05*S_search` 重算选择（不用 SP proxy score） |
| pool_unique | anchor+D4+三 SP 表示的姿态去重全集（诊断/多表示对照）；bank_b14_rr4 为四流交错去重 bank |
| generation gap / retention gap / selection gap | 离线 GT 归因：raw pool 无正确候选 / pool 有但 B14 无 / B14 有但未选中 |
| H-NAT1 (D6) | 源视角渲染—可见性一致度：目标点云变到源相机，连续深度/法向/边+深度顺序/遮挡项；新增量是源视角深度顺序/遮挡解释 |
| H-NAT2 | D5 可见性/互支持连续化：新增量为连续互支持/覆盖归一，固定 bank 做旧机制/去新增项消融 |
| H-NAT3 | 联合边—法向连续似然：新增量为新的联合对应/耦合机制，替代 zscore 权重堆叠；先 RGBD-v2 后 7S/SN 回测 |

- 当前状态：仅代码/文档完成并编译；未跑 RGBD-v2 推理/缓存/评测；下一步 R0 代码评审后执行 manifest/DA3/caches/anchor/D4/SP/selection/eval -> R0 诊断 -> 冻结 R1；默认 `config/d1d_default.yaml` 未改。

### 2026-12-22 RGBDScenesV2 R0 完成 + R1 D6（H-NAT1）登记
- R0 已执行（GT-free 推理/选择 + Phase-2 离线 GT）：231 固定分母；R0 default `current_bank14::M_raw5` RR **0.6512031509949333**，RRE 5.4249°，RTE .1548m，bad 121/231；anchor .5554；identity .0709；oracle B14 .8470；selection_gap 57 / retention_gap 14 / generation_gap 33；成本 full selector-only 59.96s、default actual 23.52s（match 231/231）；详 `idea-stage/RGBDV2_R0_RESULTS_20261221.md`；R0 code review round7 ACCEPT。
- R1 方向/公式：`idea-stage/RGBDV2_R1_D6_PLAN_20261222.md`（v2，design ACCEPT WITH FIXES 修复：贡献限定、occ 非对称降权解释、正则中心化余弦 max0、FRONT_EPS .05/NORMAL_EPS .01 采样契约、no_depth/FSV-control 消融、D6 binding/完整精度、无阈值）；图 `idea-stage/figures/rgbdv2_d6_flow.png`（draw_rgbdv2_d6_flow.py）；代码 `experiments/freereg_d6/`（含复制 pipeline/；d6_sourceview/d6_binding/run_d6_rgbdv2/eval_d6_rgbdv2/test_d6_units；2/2 PASS）。
- R1 代号：D6_primary（filled 目标，0.5*(S_vis+S_edge)，同一冻结 B14，argmax anchor-first tie）；D6_raw；D6_no_occ；D6_no_normal；D6_no_depth；D6_point_only；D6_edge_only；fsv_full_fill_control；对照 R0 default/anchor/D5-only/fill_normal_dot。主终点 RR(D6_primary) > .6512031509949333（231 固定分母，scene-macro）；探索性验证；默认 config/d1d_default.yaml 与 R0 冻结产物不改。
- **R1 D6 结果（2026-12-22，探索性；已执行）**：同一冻结 B14/231 固定分母；`D6_primary` RR **0.6538** > R0 default 0.6512031509949333（`pre_registered.primary_pass=true`，Δ+.0026；RRE 4.779° vs 5.425°；RTE .1264 vs .1548m；bad 122 vs 121；paired 29/30；changed 177）；但 **no_occ 消融 RR 0.6658**（Δ+.0146，vs primary changed 11/repairs 4/regressions 0；RRE 5.194/RTE .1291/bad 120 均优于 default）表明 occ 预测表面后方降权项无益，机制支持仅限源视角深度-法向-边联合连续似然（no_occ 形式）；no_depth .5055/no_normal .6167/point_only .6378/edge_only .4239/raw .5426/fsv_full_fill_control .3126；D6 全 8 方法 selection wall 40.72s jobs16 (5.67 pairs/s，非 primary-only FPS)；结果 `idea-stage/RGBDV2_R1_D6_RESULTS_20261222.md`，JSON `output/freereg_d6/rgbdv2_d6_eval_r1.json`；schema/binding/冻结 R0 reference 校验通过；默认 `config/d1d_default.yaml` 未改；R1 探索性，不追认 no_occ 为主方法（若采用需新预注册）。

## 2026-12-22 RGBDScenesV2 DA3+prune B 冻结参考评测（跨数据集架构判据）

- 研究动机（用户新指令）：R1 D6 是从 RGBD-v2 诊断得到的单数据集方案，不能外推泛化性。目标改为同一套 training-free 架构在 7Scenes test 2629、ScanNet test 551、RGBDScenesV2 test 231 上同时满足 RR > FreeReg DA3+prune B，且 RRE/RTE/bad/valid 等其他指标不劣化。7S/SN 已有 AGENTS v2 DA3 参考；RGBD-v2 目前没有 FreeReg DA3 参考，因此先补齐冻结参考再筛查已有候选/设计通用架构。
- 计划/图：`idea-stage/RGBDV2_DA3REF_PLAN_20261222.md`；`idea-stage/figures/rgbdv2_da3ref_flow.png`（`draw_rgbdv2_da3ref_flow.py`）。
- 设计与评审：Codex gpt-6-astra(max) `ACCEPT WITH FIXES`（session 01a29b90-beb1-7901-9c52-374a0f5530e9；已修：PCA 缓存 key 含变体+config SHA；目标渲染 82 个与冻结 R0 NPY/PNG 严格一致绑定；smoke 独立目录/固定顺序/失败语义；共同 7S 超参下两个官方层级变体表述准确；FPS 分阶段+缓存/首次构建口径；跨数据集筛查分列 RR>DA3 与不劣化 default；树/图/代号映射）。
- 代号映射：`DA3_l246`=共同 7Scenes 配置下 check_layers=[2,4,6]（7S/3DMatch 官方层级列表）；`DA3_l046`=check_layers=[0,4,6]（ScanNet/KITTI/demo 官方层级列表）；`UnionFeat`=一次前向保存 save_layers=[0,2,4,6] 的共享特征（不改变前向）；`RefScreen`=只读已有 Phase-2 汇总的跨数据集筛查。两变体均完整报告，RGBD-v2 参考达标预注册为 RR 同时超过两者 RR，其他指标分别报告相对冻结 default 与相对 DA3 差值。
- 状态：仅计划/图/设计评审；代码与运行待进行；未改变默认（`config/d1d_default.yaml` 冻结）。

## 2026-12-22 跨数据集统一架构：pool_dense × M_dual（已完成正式三数据集统一评测；探索性非盲确认）

- 研究动机：用户否定 RGBD-v2 专用 D6，要求同一 training-free 架构在 7S/SN/RGBD-v2 同时 RR > FreeReg DA3 且其他指标不劣化。RGBD-v2 DA3 正式参考已补齐：l246 RR .626161 / RRE 10.889/4.606 / RTE .1975/bad132；l046 RR .633046 / RRE 10.042/4.226 / RTE .1759/bad134；两变体 max RR=.633046。
- 架构：`pool_dense × M_dual`（兼容代号）— TF-Global 基座 anchor/D4 + dense_source_grid 的 SP raw/filled 两路；过滤 pool_unique 的 sources ∈ {anchor,d4,sp_raw,sp_filled}；保持原生 numeric dedup 与流序；同一冻结 M_dual 公式（3zD5+4z raw.nd+4z fill.nd+2z raw.edge+2z fill.edge+2z rot+1z nn），pool 内 population zscore ddof=0/eps1e-12，argmax 首个；无新权重/阈值/精修，输出原 T；无数据集条件分支。离线探索三数据集 strict 非劣/DA3 检查通过（RGBD RRE mean 5.3673≤5.4249，median 2.8041≤2.8214，RR .7267>.6330；7S .5238>.5166；SN .7183>.6218），但属冻结后探索性筛查，非盲确认；收益只暂解释为候选流组成+池标准化效果。
- 计划/图：`idea-stage/DENSEPOOL_PLAN_20261222.md`；`idea-stage/figures/densepool_flow.png`（`draw_densepool_flow.py`）。
- 评审：Codex gpt-6-astra(max) session 01a29bc8-e6c8-7ac0-b43c-19adc06d2c71 **ACCEPT WITH FIXES**；已修：C1 anchor/D4 非 dense_source_grid → 准确架构名与因果限定；M1 RGBD DA3 参考绑定（现正式值已落盘）；M2 Phase1 无GT绑定清单/统一7通道schema/从proposal重建identity+dedup map+校验pool_unique/float64 ddof0/Phase2 GT前重放；M3 strict gate显式含 RRE/RTE mean+median、bad rate/total、valid、已定义与无零有效姿态场景、default paired重建与恒等式、pose-only IR/FMR=N/A、eval_ours_pair(T_i2c, inv(source_pose)@target_pose, cloud)契约；M4 上游 DE/ICP/pattern refinement 成本与“仅缓存重选无新增精修”范围披露；Minor 探索声明/候选数/图 RMSE/树与IDEA登记。
- 代码/评审：代码评审 round1 REJECT（写盘覆盖/参考资格/重复行/rule与strict int/汇总信任/GT whitelist/README）→ round2 REJECT（参考解包/汇总重建）→ round3 **ACCEPT**（session `01a29bd6-b9ec-7ed2-b85b-1f995b41cb3b`）；单测 9/9 PASS；正式 Phase-1/Phase-2 全链路 exit 0。
- **正式结果（2026-12-22，已完成；探索性非盲确认）**：三固定 manifest 全部 strict checks 通过（`cross_dataset_summary.json all_three_pass=True`）。7S RR **0.523833** vs default .464192 / DA3 .516594；RRE mean/median **6.300699/4.376255** vs default 6.399527/4.486136；RTE .170208/.132266 vs default .190966/.155222；bad **1707** vs 1832；paired repairs 242/regressions 67。SN RR **0.718325** vs default .707939 / DA3 .621788；RRE 4.647835/2.541913 vs default 4.678130/2.579163；RTE .131091/.099573 vs default .142233/.104722；bad **234** vs 253；paired 23/17。RGBD-v2 RR **0.726652** vs default .651203，且严格 > DA3 l246 .626161 与 l046 .633046（判据 >max=.633046）；RRE 5.367311/2.804126 vs default 5.424865/2.821367；RTE .130958/.073976 vs default .154768/.094903；bad **95** vs 121；paired 34/9。所有其余指标逐项不劣于 default；default 复现 max diff 7S 1.24e-14 / SN 2.93e-14 / RGBD 0；候选数 7S 35–40 / SN 37–40 / RGBD 37–39。
- 成本/范围：Phase-1 缓存重选 wall 7S 53.7s / SN 10.6s / RGBD 4.9s（非端到端 FPS）；Phase-2 57.2/11.8/5.0s；上游 proposal/evidence 构建成本另计（历史 SP 均值 ~60.85/78.93 s/pair），本次重选无新增精修、原 T 不变，不能称完整方法无精修/纯前馈；机制仅解释为候选流组成+池内标准化共同效果，非独立盲确认，默认配置未改。完整表/差值/披露见 `idea-stage/DENSEPOOL_RESULTS_20261222.md`；JSON `output/freereg_densepool/`。

### 2026-12-22 RGBD-v2 FreeReg DA3+prune B 参考已完成
- 正式参考：`da3_prune_l246` RR **0.626161** / RRE **10.889°(med4.606)** / RTE **.1975m(med.0994)** / bad **132/231** / IR .4883 / FMR .9579；`da3_prune_l046` RR **0.633046** / RRE **10.042°(med4.226)** / RTE **.1759m(med.0875)** / bad **134/231** / IR .4894 / FMR .9579；RGBD 判据 RR > max=.633046。冻结 R0 default RR .651203/RRE5.4249/RTE.1548/bad121；既有 pool_unique×M_dual RR .723227 但 RRE 5.9297>default、median2.8586>default 不满足非劣。
- 结果/成本/隔离见 `idea-stage/RGBDV2_DA3REF_RESULTS_20261222.md`；代码/单测/评审记录见 `experiments/freereg_rgbdv2_da3ref/` 与 `output/freereg_rgbdv2_da3ref/`；12/12 PASS；默认未改。

## 2026-12-22 端到端位姿架构纠正：E2E-DensePool-Mdual（设计评审 ACCEPT WITH FIXES，待代码）

- 研究动机（用户纠正）：上一版 `freereg_densepool` 仍以冻结 proposal/evidence 缓存做 Phase-1 GT-free 选择、Phase-2 GT-only 评测，不是像 TF-Global v2 那样从输入一对数据端到端输出一个位姿。本实验改为单推理函数：输入 pair（源 DA3 深度/目标点云/K/冻结 D1-D3 结构特征缓存）→ worker 内生成 anchor/D4/SP_raw/SP_filled 候选 → pool 校验/dedup → 7 连续证据通道 → 固定 M_dual 池内 zscore 选出一个原始 T_i2c → 位姿文件；离线 eval_e2e 只消费位姿文件和 GT，不参与选择，无 Phase-1/Phase-2 架构分界。
- 设计评审：Codex gpt-6-astra(max) session `01a29cb8-8c5b-7823-b630-aaf0973e1f75` **ACCEPT WITH FIXES**；已修入计划/图：三数据集输入 schema 适配（7S 5 字段/SN 6/RGBD 7；不用旧 `swapview_common.paths/load_manifest`）；逐分支 cache/builder 固定契约（anchor float32、D4 float64、SP/fixed-field 动态 builder、D5/rot/nn 指定 base 缓存 loader）；候选/7 通道细节与流非空校验；逐 pair 原子结果、error_stage/error、complete/失败/续跑指纹语义；eval_e2e 独立评测与 default/DA3 参考绑定、paired 恒等式、per-pair 重建；固定 smoke 6 pairs 与旧 artifacts 等价性审计工具（旧 artifacts 仅审计用）；成本重估/峰值 RSS/jobs 处置；流程图重画与 notebook 入口；映射表补表。
- 代号映射：
  | 代号 | 定义 |
  |---|---|
  | `E2E_Pose` | 端到端推理函数对单 pair 输出的唯一 `T_i2c`（anchor/D4/SP_raw/SP_filled 池经 7 通道 M_dual 选出） |
  | `E2E_anchor` | float32 原始缓存 + `solve_continuous(seeds=(0,1),stage2_top=4)` top1 |
  | `E2E_D4` | float64 缓存 + `solve_continuous(seeds=(0,1),stage2_top=4,n_cand_top=20)` 排名 candidates |
  | `E2E_SP_raw` / `E2E_SP_filled` | `propose_structural_prior` 在 dense_source_grid × raw/filled_target_field 的 candidates（仅原 rank，不加 refined_candidates） |
  | `E2E_Mdual` | `3z(D5)+4z(raw.normal_dot)+4z(fill.normal_dot)+2z(raw.edge_cd)+2z(fill.edge_cd)+2z(rot)+1z(nn)`，池内 population zscore ddof=0/eps1e-12，argmax first；不生成 sp_point |
- 计划/图/notebook：`idea-stage/E2E_DENSEPOOL_PLAN_20261222.md`；`idea-stage/figures/densepool_e2e_flow.png`（`draw_densepool_e2e_flow.py`）；`idea-stage/figures/visualize_densepool_e2e.ipynb`（本地可视化调用入口）。
- 代码/评审/smoke：已实现 `experiments/freereg_densepool_e2e/`；Codex 代码评审 round1/2 REJECT → round3 **ACCEPT**（session `01a29cc8-15f1-7e32-a2a9-cc5e7109ba36`）；单测 10/10 PASS。固定 6-pair smoke 完成：推理 6/6 success；RGBD-v2 新旧候选/7通道/scores/selected id/T 逐元素全 0 差；7S/SN D4/SP 与旧提案逐元素一致，但 fresh anchor 与旧归档不一致（旧 7S/SN anchor 由 base Python3.13/SciPy1.15 生成，官方 return-freereg env 重解 anchor=D4 rank0；base 3.13 复算该 7S anchor 与旧差 0 但 D4/SP 与官方旧提案不同）。详细见 `idea-stage/E2E_DENSEPOOL_STATUS_20261222.md`。
- 关键阻塞（未完成全量）：历史 densepool 通过依赖混合环境归档（anchor base 3.13 + D4/SP 官方 3.8）；单环境官方 3.8 全量预测（仅诊断 surrogate）在 7S/SN 不达 nonworse（7S RRE mean 6.4502>6.3995；SN RR .7037<.7079、RRE 5.040>4.678），RGBD 保持一致通过。全量 7S 端到端实测约 7 pairs/min（~3–4h），本轮已停止后台全量任务，**正式完整 pose/eval 尚未产出**；默认配置未改；等待环境合同/架构决策。



---

## 2026-12-22 方向修正：D4-PriorFusion（把 SP 先验内化为 D4 初始化；仅保留原本两个结构场与 D5 单一最终选择器）

**Run**：`d4-prior-fusion-20261222`
**Direction**：把 SP 的结构先验（法向分布旋转假设 + 法向条件化 3D 结构密度 FFT 平移峰）仅作为 D4 Stage-1 DE 初始种群注入，扩大 D4 restart 预算 `seeds=(0,1,2,3)`；所有候选由同一 D4 `ContinuousObjective` 搜索/加权 ICP 提案精修/Stage2 产生，由冻结 D5 复合分 `s_sel+0.05*s_search` 作为唯一最终选择器 argmax，输出原始 `T_i2c`。删除独立 SP 分支、`dense_source_grid`/`raw_target_field` 两个额外结构场、`FixedSourceViewObjective`、7 通道 M_dual 及权重、独立 anchor 流。只保留原本两个结构场（源 `point_cache_2500` + 目标 `tgt_conf_adap_v2`/`filled_target_field`）。
**Status**：方向/方案/图/评审记录完成；Codex `gpt-6-astra(max)` 设计评审 **ACCEPT WITH FIXES**（thread `01a29d4e-a392-7c10-a79b-ec4298ecefea`），已按 8 MAJOR+1 CRITICAL/CRITICAL 全部修订；未实现新代码、未跑新实验；默认 `config/d1d_default.yaml` 未改。

### 研究动机（用户要求）
当前架构零碎：独立 SP 分支引入两套额外稠密结构场，四路候选流和 7 通道 M_dual 权重重排；SP 候选实际选中比例低。用户要求把 SP 优势融入 D4、扩大 D4 搜索范围、删除独立分支/额外场/多权重、仍由 D5 做评分选择器。

### Literature Landscape（本地既有图谱，未新增外部检索）
本方向是项目内部已有机制的架构收拢与因果减法，不宣称新外部算法。相关既有内部证据：
- TF-Global v2 D4/D5 基线（`point_cache_2500` 源 + `tgt_conf_adap_v2` 目标）7S RR `.3286` / SN `.6191`；历史记录其 D5 会偏好错误平面重合、且 7S/SN 相对 DA3 差距大（`TF_GLOBAL_OPT_20261217.md`、`D4_D5_REDESIGN_PLAN_20261218.md`）。
- SP 结构先验提案（`structural_prior_proposal.py`）在全量 SP-only D5 下严重退化（7S `.2681` / SN `.4066`），在 anchor+D4 公共 D5 池中仅少量切换；`SWAPVIEW_STRUCTURAL_PRIOR_RESULTS_20261219.md` 记录旧 SP 联合池相对 D4 的 D5 实际输出胜负约 0/0，不能承诺“覆盖扩大即收益”。
- D1-A/D1-D 与 densepool 多证据/多表示结果表明池内 zscore/附加证据可影响 RR/误差，但依赖多表示/多通道/冻结提案且环境敏感（`E2E_DENSEPOOL_STATUS_20261222.md`）。本方向检验“额外表示/分支/7通道是否必要”，不是再调权重。
- 外部 I2P 免训练文献（本地 wiki `research-wiki/lit/feedforward-i2p/README.md`）主张换观测/表示/假设空间而非固定池再加选择器；novelty 限定为单双场表示下 SP 先验初始化 D4 + D5 单最终选择的架构与因果验证。

### Ranked Ideas
1. **[RECOMMENDED] D4-PriorFusion**：仅两原始结构场；SP 法向先验旋转+FFT 相关平移峰只用于 DE 初始化（`INIT_PRIOR_SLOTS=30`/run，8 runs；同预算 `D4_INIT_RAND` 对照为随机初始化位姿）；D4 DE `seeds=(0,1,2,3)` + 加权 ICP + Stage2 统一精修；所有候选不做 prior 子池/配额，由冻结 D5 argmax 输出原 T。计划 `idea-stage/D4_PRIOR_FUSION_PLAN_20261222.md`，图 `idea-stage/figures/d4_prior_fusion_flow.png`。
2. **BACKUP/归因臂 D4_EXP**：仅扩大 DE seeds=(0,1,2,3)，无先验；若主方法无增量则只保留此简化候选/负结果。
3. **ELIMINATED（作为独立架构）DENSE_MDUAL_REF**：旧 E2E 四流+7通道仅作历史参考；不进入新架构、不加载额外场。

### Novelty Verification
Codex `gpt-6-astra(max)` 评审（同 thread `01a29d4e-a392-7c10-a79b-ec4298ecefea`）：**ACCEPT WITH FIXES**；确认动机成立、两场方案机制可行，但原稿“独立 SP 子池/配额”仍非真正内化，需把先验仅作 D4 初始化并取消子池；本版已修。未做外部新文献检索，不声称首次使用法向先验/FFT/连续配准，只主张项目内单双场 D4/D5 架构减法与先验初始化机制验证。

### External Critical Review
Codex `gpt-6-astra(max)` thread `01a29d4e-a392-7c10-a79b-ec4298ecefea`：**ACCEPT WITH FIXES**。9 项问题与本版修订：
1. CRITICAL 独立 prior 子池/5+4+4 配额未真正内化 → 删除 prior_pool/配额/专属精修；先验只作 D4 Stage-1 DE 初始化槽位；明确 D5 是唯一**最终**选择器。
2. MAJOR 稀疏缓存不能直接继承 dense SP 有效性 → 将“两场稀疏先验仍有效”列为待验证假设；M0 检查点数/法向/权重/空间分布；图/文档明确 FFT 栅格是临时计算表示不构成第三套结构场。
3. CRITICAL 法向符号/权重/接口契约未闭合 → 明确单位化、零法向排除、朝相机几何符号规范化（不改冻结 D5 语义）、本地非负权重归一化、坐标/平移方向合成验证，以及 `ContinuousObjective(score_batch/to_x)` 与 `refine_icp` 4×4 接口适配。
4. MAJOR “扩大范围/统一目标/覆盖不降”过满 → 改称增加 restart 预算且搜索域不变；不承诺 ICP 单调/覆盖不降；候选去重前 BASE 13/EXP/MAIN ≤21；删除 `n_cand_top=20` 截断；Stage2 共享竞争；冻结 dtype/更新/排序/去重时点。
5. MAJOR 五臂归因不足/NOFFT 并列 bug → 新增 `D4_INIT_RAND` 同预算随机初始化对照；所有臂同槽位/同预算/确定性 round-robin，不依赖 corr 并列排序；定义 `D4_PRIOR_NOROT/NOFFT` 为相同初始化机制消融。
6. MAJOR 冻结 D5 本身是最大风险 → 明确将“先验能否在冻结 D5 下改善实际输出”作为假设；引用旧 0/0 与 .3286→.5166 18.8pp 差距；不承诺达 DA3/保留 SP 优势/效率必升。
7. MAJOR GO/KILL 逻辑漏洞 → 预注册主比较 MAIN vs INIT_RAND（RR 严格增且 RRE/RTE/bad 不劣）；同时 MAIN vs BASE 与 EXP 条件；先做 `D4_DEV28` 固定 28 对工程/明显无效止损，再全量 val322 六臂；成本门定义为同机 MAIN 中位端到端 wall ≤2.0× EXP（可执行）。
8. MAJOR 删 dense 不保证加速 → M0/M1 测阶段耗时/FFT 栅格/RSS；分别报告单对延迟、并行吞吐、缓存输入范围（不称完整 RGB→pose FPS）。
9. MINOR 图/表述错误 → 已重画实际执行顺序（prior→DE init→D4→D5），删除 “NOT proxy/no weights” 误写，核公式改为 `exp(κ·(dot²−1))`，明确区分 D4_BASE、当前默认五通道 StructBank-MEV、历史七通道 E2E M_dual。

### Refined Proposal / Experiment Plan
- Proposal：`refine-logs/FINAL_PROPOSAL.md` 2026-12-22 节（已按评审修订）
- Plan：`refine-logs/EXPERIMENT_PLAN.md` 2026-12-22 节；`refine-logs/EXPERIMENT_TRACKER.md`
- 预注册阶段：M0 单测+6对 smoke+D4_DEV28 工程止损；M1 val322 六臂（MAIN vs INIT_RAND 主比较等严格 GO/KILL）；M2 M1 GO 后冻结常数跑固定 7S test2629 / SN test551 / RGBD-v2 test231 统一 v2 gate（RR > DA3 三数据集且 default 全指标非劣、固定分母）；不调参/不删分母/不改默认。已知风险明确，M2 可能失败并如实报告。


### D4-PriorFusion 执行结果（2026-12-22，M1 NO-GO）
- 代码 `experiments/freereg_d4prior/`；Codex code review thread `01a29d84-2603-7092-8bba-34c224c95e11` REJECT→ACCEPT WITH FIXES（全修）；12/12 单测 PASS；smoke 6对×3臂 0 errors；D4_BASE parity T/score diff 0.0。
- val322 六臂（固定 322 分母，AGENTS v2）：D4_BASE RR .355272 / RRE 7.5383/4.5358 / RTE .22669/.17460 / bad271；D4_EXP .350957 / 5.9186/4.6354 / .21099/.17335 / 267；D4_INIT_RAND .304898 / 7.4688/4.5185 / .23231/.18534 / 263；D4_PRIOR_NOROT .318851 / 5.9228/4.8095 / .20802/.17845 / 272；D4_PRIOR_NOFFT .351486 / 5.4826/4.5799 / .21307/.17202 / 266；D4_MAIN .340652 / 8.0352/4.4030 / .24035/.17328 / 259。MAIN 中位 wall 50.89s vs EXP 23.23s（>2×，cost gate fail）。
- 预注册 M1_GO=False（MAIN vs BASE、EXP、INIT_RAND 条件及成本门均未通过）；按 KILL 未运行 M2 测试集。用户 7Scenes RR≥.5424 / ScanNet RR≥.7324 目标未达成（val 最佳 .3553/.3515，缺口 ~18-19pp）。详见 `idea-stage/D4_PRIOR_FUSION_RESULTS_20261222.md`；默认 config 未改。

- D4-PriorFusion M1 NO-GO（val322 BASE .3553/MAIN .3407）；目标 .5424/.7324 精确等于旧 `pool_unique×M_dual` 7通道多表示结果；简化约束下不可达，详见 `idea-stage/D4_PRIOR_FUSION_RESULTS_20261222.md` §7。


---

## 2026-12-22 MVF-D4D5：多视图结构场 + 统一 D4 候选库 + 四族 D5 评分（用户澄清后）

**Run**：`mvf-d4d5-20261222`
**研究动机（用户原话）**："可以修改 D4, D5. 也可以使用额外结构场，我的意思是你不能把架构做的那么丑陋。"
之前的两难是：(1) 两原始场+D5-only 简化版 M1 NO-GO；(2) 回退旧 pool_unique×M_dual 虽达标但呈现为 4路流+7通道+独立 anchor 的零碎结构。本方案允许额外场并修改 D5，把额外表示统一为 Multi-View Structural Field Φ={S_dense,S_cache}×{T_obs,T_fill}，D4 统一为一个去重候选库 C(D4)，D5 归并为四个语义证据族；在保持数值等价与指标达标的前提下消除零碎命名。

### Literature Landscape / Novelty
本方向是项目内部已有 D1–D3/D4/D5 与多视图候选/证据机制的**架构整理与评分器清晰化**，不宣称新学习模型/新数据集专用机制；沿用项目此前 D1E_MULTIREP 冻结评测与 AGENTS v2 协议。外部 `gpt-6-astra(max)` review 确认消除命名碎片但需诚实披露：四族是语义分组，底层仍有 7 个标准化统计量；anchor 是独立连续初始解路径而非 D4 缓存 top1；本次是冻结 GT-free 候选/证据回放验证，不是新 D4 搜索算法或端到端 FPS 主张。

### Ranked Ideas
1. **[RECOMMENDED] MVF-D4D5**：多视图结构场统一表示；D4 统一候选库 C(D4)（规范连续初始解/D4 连续候选/多视图结构先验提案，固定顺序 numeric dedup）；D5_MVF = `3 z(E_D5)+4G+2 z(E_rot)+1 z(E_nn)`，`G=2*zbar_ND+zbar_EC`，`zbar=0.5*(z_obs+z_fill)`（先逐通道池内 zscore ddof=0/std≤1e-12→0，平均后不再标准化），argmax 输出原 T。
2. **ELIMINATED**：D4-PriorFusion 两原始场/D5-only（M1 val .3553 NO-GO）；碎片化旧 M_dual 7通道命名（数值保留为等价目标，但表述/契约废弃为旧名）。
3. **DIAGNOSTIC**：D4_FULL_FALLBACK 仅作为过渡；本 MVF-D4D5 取代其作为正式候选架构。

### External Critical Review
Codex thread `01a29dd5-222f-71c1-a154-ede12d0ced10` **ACCEPT WITH FIXES**：指出文档公式、anchor 来源、候选契约校验、指纹/架构组合放行、测试/部署门槛、metadata/图等 5 MAJOR+MINOR；全部修复并复跑。详见 `output/freereg_mvf_d4d5/review_log_20261222.md`。

### Refined Proposal / Results
- Plan：`idea-stage/MVF_D4D5_PLAN_20261222.md`；图 `idea-stage/figures/mvf_d4d5_flow.png`
- 代码：`experiments/freereg_mvf_d4d5/{mvf_common,run_mvf_d4d5,test_mvf_units}.py` + copied `pipeline/`
- 统一评测（return-freereg、AGENTS v2、固定分母、default/DA3 绑定）：
  - 7Scenes 2629: RR **.542424** ≥ .5424，RRE 6.298839/4.227014°，RTE .169255/.130061 m，bad 1639，metrics_complete=True，all_checks=True，user_goal=True。
  - ScanNet 551: RR **.732451** ≥ .7324，RRE 4.605133/2.456057°，RTE .129975/.097330 m，bad 224，metrics_complete=True，all_checks=True，user_goal=True。
  - 全量 2629+551 与历史 M_dual 选同一 raw candidate/pose hash（mismatch=0）；最大代数差约 1e-14；7/7 单测 PASS；`output/freereg_mvf_d4d5/target_check.json` targets_pass=True。
- 诚实边界：冻结 GT-free 候选/证据回放验证；D4 搜索算法未改；无训练/无阈值分类/无数据集分支/无 GT 进选择；D5 仍含 7 个底层标准化统计量，四族为语义分组；历史 7S 探索性/SN 迁移复核限制不变。

## 2026-12-22 SwapView-3L：互换相机视角三连续似然（两轮评审修复 + 区域位置诊断 + pilot 负结果）

**用户澄清**：原意是互换相机内参观察两侧数据得到 3 个似然（非泛化 multi-view）：`L_NATIVE`（源 RGB/DA3 与目标点云原生结构场）、`L_SRCVIEW`（目标点云按 `K_s,T^{-1}` 重渲染到 RGB 视角）、`L_TGTVIEW`（源 DA3 点云按 `K_t,T` 重渲染到 pcd 视角）。三视图统一 Welsch 核（σg=.15/σt=.40）、固定查询集合/分母、log 域；raw z-buffer 后不做 hole filling（仍有 radius=2 splat）；`J3_SEARCH` 为 D4 真实目标（多尺度 pattern search，每次探测重新渲染+D1–D3）；`D5_3L=J3_sel+J3_search`（无 0.05/zscore/7 通道；仍有核/机制参数、非自适应当前等权复合）。无训练/阈值/推理 GT。

**评审**：
- 设计 Codex gpt-6-astra(max) thread `01a29e09-0eea-74e0-9bb6-3c5df1c11669` 4C/5M/2m 已修。
- 代码/结果 round1 指出固定分母非普适单调、单测不足、D4 仅首档、样本非独立、归因混淆等；round2 指出 D5 丢弃已评分 probe、7 scene 宏平均中位数口径、无效选择处理、成本/版本记录。全部修复/披露（v3）。

**v3 关键修复**：D5 池含**所有**已评分且 sel/search 有限的 probe（含 D4 拒绝者）；`summarize_pilot.py` 按先 scene 后宏平均计算 mean/median；无效选择记 RR0/pose_valid=False/bad；观测保留 UV/winner pid，`kernel_nearest_details` 返回逐查询位置/响应；`view_soft_proposal` 支持三视图/双向区域提案及 `response/uniform/shuffle` 对照；版本 `swapview_3l_v3_20261222`，记录 `n_render_total`/`n_d1d3_total`。19/19 单测 PASS。

**代号映射**：
| 代号 | 含义 |
|---|---|
| `NATIVE_D5_TOP1` | 旧原生连续 D5 composite top1（基线） |
| `NEW_NATIVE_LOG_INITIAL` | 新 raw/no-fill 原生观测 `log_native_sel+log_native_search` top1（混淆对照） |
| `L3_INITIAL` | 初池按 `J3_search` top1 |
| `D5_3L_INITIAL` | 初池按 `D5_3L` top1 |
| `D4_3L_REFINED_L3` | 精修终点+checkpoints+所有已评分 probe 按 `J3_search` top1 |
| `SWAP3L_FULL` | 初池+精修+checkpoints+所有已评分 probe 按 `D5_3L` top1（v3 输出） |
| `REGION_RESPONSE/UNIFORM/SHUFFLE` | 区域提案权重模式（连续响应/均匀/配对置乱负对照） |

**结果（dev56 已见诊断，非独立/确认/全量；GT 仅离线指标）**：
- 4 chess v3：RR native `.75` / new-native `.25` / L3 `.25` / D5-3L `.25` / D4-refined `.50` / Swap3L_full `.50`（bad 2/4 vs native 2/4；RRE 3.655 vs3.140，RTE .1037 vs .1108）。
- 7 scene 各1对 v3：native `.143` / new-native `.143` / Swap3L_full `.143`（7/7 bad vs native 6/7）；按协议 macro mean=median RRE native 6.970° vs full 5.080°，RTE .1772 vs .1766。
- 56 对首池：native RR `.3214` / L3 `.3036` / D5-3L `.2857` / new-native `.2857`（派生）；协议 macro median native 5.435°/.1756m，D5-3L 5.516°/.1748m。
- 区域位置诊断（7 对）：GT vs 固定错姿 soft-pose 加权残差 GT<错姿 7/7（srcview .103 vs .179m；tgtview .095 vs .154m）；这是条件于候选位姿的拟合残差，不是 GT 对应误差/定位准确率。4 对区域提案：相对起点 J3改善 7/16(response)/3/16(uniform)/0/16(shuffle)，被D4接受4/16/2/16/0；shuffle被拒绝机制挡住，最终 response与shuffle RR均 .50、uniform .25，未转化为净RR增益；仅诊断未接入。
- 结论：实现/测试/两轮评审修复完成；pilot 未显示相对旧 native D5 的净 RR 增益，失败原因尚未识别（新 native 观测本身退化、观测域/核/复合混淆仍未解）；不能否定互换视角机制。默认 `config/d1d_default.yaml` 未改；目标 `.5424/.7324` 未达成/未全量验证。

- 可视化：`idea-stage/SWAPVIEW_3L_PROCESS_VIS.ipynb`（Plotly 流程图/四结构场/三似然/D4-D5 轨迹/RGB 像素↔点云深度投影平面对应线；示例 dev56 `pair_104ce87bf0204d87deb76839`；构建脚本 `experiments/freereg_swapview_3l/build_process_notebook.py`）。

## 2026-12-23 SwapView-3L 方向修订：稀疏场诊断 + 2L/3L 辨析 + Codex MAJOR REVISION

**用户两问**：① 换视角场图为什么稀疏、基本不成平面；② 两个 swap 似然是否合理，或只需两似然即可。

**诊断（实测，dev56 `pair_104ce87bf0204d87deb76839`）**：
- 目标点云仅 7,777 点（源全点云 307,200）；raw target 全分辨率深度非零 23.25%、粗格 23.625%；target→source 交换渲染 19.43%/19.536%；source→target 交换 71.23%/70.99%。4 v3 chess 对 native target 23.25–47.16%；dev56 56 对 5.94–58.85%（中位 36.26%），粗格 5.77–58.87%。`stride=4` 不是约 20% 覆盖主因；主因稀疏目标云 + 无渲染后填洞 + radius2 splat。notebook Figure 2 是 UV 粗格结构权重散点，不是三维平面拟合；不能据此断言几何本来平整。
- 评分相关（56 对 sel+search）：native-src `.462`、native-tgt `.725`、src-tgt `.440`；仅 search `.673/.821/.607`；共享候选/几何，不证明条件独立/新增增益。离线固定池 top1：56 对 native `.2857` / native+src `.3036` / 3项 `.2857`（仅16→17/56，W2/L1/T53）；4 对 `.50/.25/.50`；7 对 `.143/.143/.143`。不能据此断言 2L 更好或 3L 必要。
- 新落盘文献：`focalposepp2024_render_compare.md`、`denserac2019_render_compare.md`；本地复核 `mutual_observation2026_multirobot.md`、`huang2026_depthi2p_generalized.md`、`ideas/freereg-render-verify.md`。render-and-compare 先例为单向；mutual observation 是 feasibility check 且依赖强假设；不直接证明 2L/3L。

**修订方案**（`idea-stage/SWAPVIEW_3L_PLAN_20261223.md`，已按评审 v2）：
- 观察表示优先改为 **R2' 证据来源优先**：源/目标原始观测点 ID 一次性估计本征局部几何；每候选只更新可见性/投影/视角遮挡轮廓；填充点永不进入证据；floor 只在证据域内，零证据不得抬分；固定查询/目标证据集合与分母、显式缺测/遮挡、测试最近邻反例。原 R1 的 `c_obs` 缺测像素平均 .885、占全图置信度总和 74.65%，不能称低置信；已否决该定义。
- 2L/3L：当前不预设结论；预注册 A0 native-only、A1 native+src（directed）、A2 native+tgt、A3 3L、A4 native+min(src,tgt)（worst-direction feasibility，不是概率）、A5 native+0.5(logsrc+logtgt)（组权重对照；等价于 `2a+b+c` 排序，不是去重）；真正 reciprocal consistency 需先定义共同坐标系/ID/互可见/残差，未定义不实验。先 R0/R1'/R2'/old-filled × 2×2 rep/score 桥接诊断（冻结候选池），再做 D4/D5 固定调用次数与固定 wall-time 两口径。
- 样本诚实：排除 dev56 在 7S 任一侧出现的序列后剩余 **0 对**，不能在 7S manifest 内构造序列不相交确认集；撤回 7S 新独立样本承诺；2629 只作全量固定协议（有重叠，非独立），真正确认需外部非空冻结且历史审计 corpus。
- 成本/口吻：当前训练无关但为多阶段优化（DE/ICP/pattern search），不是严格一次前馈；FPS 按真实实现报告。区域提案 pilot 因 4 提案占预算后每尺度仅执行前10轴向、缺 ±t_z，存在搜索覆盖混杂，只作诊断。
- 评审：Codex gpt-6-astra max `output/freereg_swapview_3l/review_revision_20261223.jsonl` 结论 **MAJOR REVISION**（C1 R1 置信伪低+C2 7S 独立集空+M1–M6），已全部纳入修订计划；未实现/未改默认。

### 2026-12-23 用户最新澄清后的 v4 修订（2L=原似然 + 交换场互一致；允许填充）

- **用户澄清**：“两个似然”= `L_orig`（原 RGB/pcd 原生似然）+ `L_swap`（`srcview pcd 场` 匹配 `tgtview rgb 场`），不是 native+srcview；并允许考虑填充空洞。方案 `idea-stage/SWAPVIEW_3L_PLAN_20261223.md` 已更新为 v4（此前后见 `SWAPVIEW_3L_PLAN_20261223.md` 内 v2/v3 记录仅历史）。
- **两轮评审**：v2 评审（`review_revision_20261223.jsonl`）MAJOR REVISION：R1 c_obs 缺测均值 .885/占置信总 74.65% 否决、7S 排除 dev56 剩 0 对；v3 评审（`review_revision_v3_20261223.jsonl`）MAJOR REVISION：C1 证据质量不守恒（重复 splat/填充可抬分）、C2 粗格平均 depth 造伪平面、C3 F2 LOO 不足以校准真实空洞、M1 原始 ID 3D 测度优先、M2 F1 不是零影响、M4 冻结池/对照、M5 样本/预算、M6 四对原型仅初探（response GT>wrong 4/4，NN 3/4）。
- **v4 核心修订**：
  1. `L_swap` 主方案改为 **原始点 ID 锚定 3D 互一致**：固定原始证据子集/质量 `m_i`（候选无关），本征属性一次估计；候选只更新原始 ID 可见性（不复制质量、不重分配）；固定分母 `(Σm)^2` 的对称非负核配对，避免最近邻反例与粗格均值混层/重复 splat；`J2=0.5(logL_orig+logL_swap)`，`L_swap=0` 明确失效处理。
  2. 填充允许分级 F0 raw / F1 fill-for-estimation-only（优先；只改已有证据属性，不增加独立质量）/ F2 fill-soft-evidence（探索，须 parent-ID 质量守恒 `Σ a_{g,c}≤m_i`、按 ID/空间块 LOO、填充质量占比与迁移假设，不称已校准）/ F3 旧 fill-as-evidence 历史对照；`sel/search` 权重 floor 不得抬观测可靠度。
  3. 先冻结候选池 2×2 桥接 + `orig-only/swap-only/2L/3L 历史对照` + F0–F3 + R2 本征几何对照；不得按某个评分器过滤冻结池；orig-only 不跑无用 exchange render；固定 probe 与 wall-time 双口径；区域提案若再跑须修复轴向覆盖。
  4. 样本诚实：7S 排除 dev56 两侧 18 序列剩 0/2629，不能宣称 7S 独立确认；需外部非空冻结审计 corpus；dev56 只作开发诊断；2629 全量为非独立协议报告。
- **状态**：调研、两轮外部评审与方案 v4 修订完成；尚未实现 ID-anchored 2L/填充代码/默认改动；不宣称 `.5424/.7324` 达成。

### 2026-12-23 SwapView-4L 首轮冻结池实验（用户 4 似然澄清；F0 raw）

- **用户澄清**：共 4 个似然：`orig`（原生）+ `srcview`/`tgtview`（两个跨源同视角）+ `crossswap`（srcview pcd 场 ↔ tgtview rgb 场，跨源跨视角）。不预设去掉另两个，由实验决定使用/删除。
- **实现/评审修复**：`experiments/freereg_swapview_4l/`（复制 pipeline）；`FourLLEngine`（raw F0 同视角 3 项 + 原始 ID 固定质量 3D `crossswap` 400/400 样本、固定分母、无填洞）；`run_4l_frozen.py` 固定分母保留 error rows、脚本生成 paired W/L/T、保存 selections；`decompose_crossswap.py`、`controls_crossswap.py`；`test_swap4l_units.py` **20/20 PASS**；流程图 `idea-stage/figures/swap4l_flow.png`（`draw_swap4l_flow.py`）；方案/结果 `idea-stage/SWAPVIEW_4L_PLAN_20261223.md`、`SWAPVIEW_4L_RESULTS_20261223.md`。按 Codex 4L MAJOR REVISION 修复：crossswap logsumexp 数值稳定（远场非空不再 -inf）、逐 view 异常隔离、显式 `K_s/K_t,H_s/W_s,H_t/W_t` 合同、旧 J3 接口拒绝、W/L/T 脚本化；明确 F0 合同（uniform w、无向 `|n·m|` vs 前三项有向、sel/search 同值非独立证据）、固定分母保证范围与 F1 不接受改变可见性。修复后冻结池重跑逐项指标一致（diff=0）；第二轮评审后修复 `meta.ids/scene_by_id` 固定分母缺行、多 scene 宏平均、相机 helper/`from_base_engine` 尺寸、诊断单侧空可见/实际样本数/非有限状态与全失败输出，最终输出 `*_fix_v2.json`；`decompose/controls` 在 fix_v2 上重跑一致；第三轮评审 MINOR 修复（controls 全 error 行/空 meta.ids 显式拒绝/decompose exception vs empty/nonfinite、逐行样本数回退）后 20/20 单测通过，诊断输出一致。新增变体控制 `run_crossswap_variants.py`（normal/planarity/density/kNN；主臂6+post-hoc exploratory 2；`swap4l_variants_flow.png`；Codex 评审 `review_code_4l_variants_20261223.jsonl` MINOR REVISION 已修 planarity NaN/no-floor/full-fast 状态、输入合同、汇总校验、图公式/臂来源、表述）：56 对/728 候选同池同 T/seed，全部有限；所有变体 RR .0536–.1071、RRE≥13.3，远弱于 orig .2857/5.783；planarity +2 vs F0、density100 +3 vs F0 但 vs orig 仍 W2/L12/T42；未改默认。
- **F0 冻结池（仅旧 3L 搜索候选池，非各子集端到端搜索；GT 仅离线指标；dev56 已见诊断）**：
  - 56 对首池：`orig+srcview` RR **.3036**（orig `.2857`, W2/L1/T53；RRE5.959 vs5.783 略差、RTE.216 vs.212、bad49 vs48）；`orig+srcview+tgtview` RR `.2857`（RTE .199/bad46 改善但 RRE5.853 略差）；`orig+srcview+tgtview+crossswap` `.2679`；`crossswap` 单独 `.0536`。
  - 4 对 v3 池：orig `.50`（RRE3.09）最好；3L `.50`（RTE.104/bad3）；`orig+srcview` `.25`；4L `.25`；crossswap 0。
  - 7-scene 7 对：3L RR `.143` RRE5.08；orig+srcview `.143` RRE5.29；orig `.143` RRE6.58；4L `.143` RRE9.45；crossswap `.143` RRE9.75。
  - **分解/控件（56 对）**：crossswap 选中 vs orig 选中：ΔlogL +.225、Δ可见质量 log(f_t f_s) +.458、Δ条件几何核 −.233（54/56 对换候选）；选择器对照 `cross_vis_only` RR 0、`cross_kernel_only` .2679（RRE14.0/RTE.279 仍差于 orig），`cross_full` .0536；说明当前排序受可见质量主导且几何核并不优于 orig（仅实现诊断）。
  - **结论**：本轮 F0 raw 下 crossswap 当前实现不提供有效排序/与其它项组合通常恶化 RR 或误差；没有子集在三个样本一致优于 orig；不改默认 `.5424/.7324` 目标未验证。crossswap 仅 F0/固定采样/无填洞/无结构权重/无向法向版本，不代表机制被否定；下一步按评审顺序做属性/法向/密度/重渲染控制与桥接、F1（不改原始可见性）/F2 质量守恒、子集 D4/D5 搜索再定。

- 2026-12-23 SwapView-4L 局部 GT-vs-near-wrong 诊断（离线，crossswap_gt_wrong_diag.py；图 swap4l_gtwrong_flow.png）：56 对 × 24 近错姿（±5°/±10°旋转、±0.05/0.15m 平移）用 fast crossswap-only；F0 GT 胜率 .603（810/1344，mean Δ +.069），0/56 对 GT 高于全部 24 个近错姿；planarity .592、directed .601、density100 .580 均 0/56 peak。仅局部诊断、不作为选择输入；仍缺专项重渲染/遮挡/复制ID/2×2桥接、F1/F2、全15子集同预算D4/D5与外部确认；默认未改。

### 2026-12-23 SwapView-4L 四似然取舍决定
- **决定**：基于 F0 冻结池 15 子集、crossswap 变体控制（normal/planarity/density/kNN）与局部 GT-vs-near-wrong 诊断，默认只保留 `orig`；`srcview`/`tgtview`/`crossswap` 暂不纳入默认。`crossswap` 单独 RR .0536–.1071、RRE≥13.3，局部 GT 胜率 .580–.603、0/56 local peak；`tgtview` 无 RR 收益且误差更差；`srcview`/3L 跨三池指标不一致（6 子集 56 对 +1 对但 4 对下降）。默认 `config/d1d_default.yaml` 未改；目标 `.5424/.7324` 未验证，7S 独立确认仍 0/2629；未调权重/阈值/数据集参数。F1/F2 与专项桥接保留为未来非默认研究。

### 2026-12-23 新方向提案：部分观测关键结构约束假设树（KSC-constraint，v2 按评审修订）
- 从失败对 pair_6980（target 结构熵高、共同结构少且模糊）与 pair_cf3b（书架被遮挡/单侧不完整）出发，提出延续“人眼观察→关键结构匹配”的 KSC：软关键结构提纯（纯度/独特性/遮挡）→ 结构间空间关系星座（相对位移/方向/尺度/支撑/遮挡）→ 最小 2–3 token 星座生成结构化候选（歧义自由度分支替代 MVF 穷举）→ 遮挡不对称部分-整体匹配 → 注视-复查扩展。v2 按 Codex gpt-6-astra(max) MAJOR 评审修正：更新两对当前 MVF 状态（6980 RR0 RRE13.92/RTE.684；cf3b RR1 RRE6.20/RTE.119 bad）；不预设稀释为唯一瓶颈（并列表示/DA3/排序竞争解释）；披露 E14/E0c/IVR-C/SSCOF 先例与 M0/遮挡负结果；用部分观测约束状态+约束增长假设树+离散歧义/连续未定自由度分离+遮挡公平验证定义新增机制；删除质心稳定/可见比例已知/镜像合法等不成立假设；补 PROSE/PPF/SparseGraph-I2P/GraffMatch/PlanaReLoc/ZeroReg/FreeZe 校正；阶段0定位丢失+阶段1生成器×验证器2×2与KILL/GO。详细见 `idea-stage/KEY_STRUCTURE_CONSTELLATION_IDEA_20261223.md`；尚未实现/未改默认。

### 2026-12-23 KSC 全量失败范围验证与方案调整
- 全量 2629 失败诊断：ours 失败 1678，overlap 中位 .570 vs 全集 .579（差异小），64% 失败 overlap .5–.6、≥.7 仅 9.4%；结构场标量无组间差异；DA3 mae 中位 .053（both/ours-only）vs .143（raw-only/neither）是主要混杂；notebook 全部 6 对 overlap .506–.686 均 raw RR=1，含 be727 旋转近正确平移错、0b88 较高 overlap 仍失败。故撤回“仅低重叠/遮挡共同结构”单因归纳，KSC 改为按 GT-free 失败表型分层、源 2D 射线 vs DA3 3D 对照、全量/固定分层固定预算验证、2–6 对仅作机制示意。详见 `idea-stage/KSC_FAILURE_SCOPE_VALIDATION_20261223.md` 与 `output/freereg_coarsepose/7scenes/failure_scope_validation_20261223.json`；未实现新模块/未改默认。

### 2026-12-23 关键结构 overlap 全量验证与 KSC v3 调整
- 纠正：不应使用场景 overlap（manifest 已筛 >50%）。改用 GT 离线 `ov.gt.wfrac10/rev_wfrac10/abs_ndot` 诊断：wfrac10 与 ours RR 相关 .597（both 中位 .685 vs ours-fail .359；raw-only .394 / neither .331）；wfrac≥.5 仍有 482 对失效（高覆盖大错姿）。6 对中 c91d/6980/cf3b 双向非对称（单侧不完整），6980 target lam_low 高（目标模糊），55d 高覆盖仍大错姿（生成/排序），be727 近正确旋转平移错归后期精位姿。KSC v3 分 A 单侧不完整/遮挡、B 共同结构少/目标模糊、C 高覆盖大错姿、D 平移精化单列；GT wfrac 仅离线分层，方法内部用无 GT 候选条件化覆盖/token置信/关系；全量/固定分层固定预算，2–6 对仅案例。详见 `idea-stage/KSC_KEY_STRUCTURE_OVERLAP_VALIDATION_20261223.md`；未实现/未改默认。

### 2026-12-23 KSC-TF v4 单一端到端架构修订
- 按用户约束：A/B/C 仅离线评价分层，部署架构不允许表型分支/加参数变量；形成 KSC-TF v4：Stage1 KSF 关键结构约束场（双侧统一约束token+原始支持/置信/可见性+空间关系）→ Stage2 D4-KSC 单一约束增长假设树（最小解、按区分度扩展、离散歧义分支/连续自由度等待、固定全局beam/展开/解算器预算，无多路候选流）→ Stage3 D5-KSC 统一部分观测连续似然（固定原始质量/分母、候选条件化可见/遮挡、proposal/verification固定分区、单一连续鲁棒目标、无zscore 7通道/无阈值门控）→ argmax 输出。验证补充：关键结构覆盖wfrac10与ours RR .597；非对称差与RR仅.20且非对称组RR更高（.50-.55 vs 对称.315），说明不能依表型分支；DA3/高覆盖错姿仍需统一架构内控制。流程图 `idea-stage/figures/ksc_architecture_v4_flow.png`；详案 `idea-stage/KSC_ARCHITECTURE_V4_20261223.md`；未实现/未改默认。
- 2026-12-23 KSC-TF minimal stage0+end-to-end experiment (training-free): implemented `experiments/freereg_ksc/{ksc_common,run_stage0_ksf,run_ksc_minimal,test_ksc_units,build_ksc_process_notebook}.py` + copied pipeline; 3/3 unit tests; flow `idea-stage/figures/ksc_architecture_v4_flow.png`. Stage0 full 7S 2629: token/relation extraction n_ok=2629, 0 err, wall 31.2s(48 jobs); token_overlap_gt mean .128, corr with GT wfrac10 .564, with ours RR .329; token cap 16, mean |n·m| .623, mean relation dist .863m. Minimal end-to-end full2629: wall 15.5s(48 jobs), RR .0303/RRE 41.23°/RTE .666m/bad2602, n_err=0 — weak feasibility baseline, not final method and not mechanism verdict. Executed Plotly notebook `idea-stage/KSC_PROCESS_VIS.ipynb` (1.8MB): per selected pair source/target structural fields, KSF tokens+relations, source transformed by KSC pose vs target and GT offline reference. Defaults unchanged; next improve unified KSF constraint tokens/D4 seed/D5 partial-observation likelihood without phenotype branches.
- 2026-12-23 KSC-TF improvement+vis: notebook `idea-stage/KSC_PROCESS_VIS.ipynb` updated (2.5MB, 19 outputs, 0 errors) adding **image-plane** structural field+tokens+relations per pair in addition to 3D point cloud and alignment views. Improvement v4 removed arbitrary triplet truncation (all 560 triples fixed budget); full 2629 RR .0329/RRE41.80°/RTE.656m/bad2596 (wall24.2s) vs v1 .0303; normal-aware fit (v2 RR.0108) and point+normal branch (v3 .0144) both worse, reverted, no threshold tuning. Fixed variables: voxel .20m/token16/beam32/structural kernel scales, justified as existing structural scale/compute budget; no scene thresholds.
- 2026-12-23 KSC-TF 瓶颈诊断（全量2629，`diag_ksc_bottleneck.py`→`diag_bottleneck_full2629.json`）：D4 beam oracle any-RR1 仅 .0407(107/2629)、best RRE med14.59°；D5 comb RR.0329/Q point-only .0334/token-only .0021 → 瓶颈在 KSF/D4 候选生成而非 D5 通道，暂停调 D5，下一步改用稳定结构约束种子并先做 oracle-beam 覆盖率诊断（仅离线诊断，不作方法选择）。Notebook 更新为渲染式图像平面面板：源RGB+KSF场+GT/KSC目标投影、源DA3/目标渲染深度D3 edge热图+原生KSF tokens、3D对齐；14MB/31 outputs/0 errors。详见 `idea-stage/KSC_BOTTLENECK_DIAG_20261223.md`。
- 2026-12-23 KSC v5：KSF 图糊原因=notebook D3 stride8+RGB/proj 4x降采样 vs TF notebook RGB[::2]/D3 stride2；已恢复 stride2/[::2]，65MB/31out/0err。D4-KSC beam 排序从 token 核改为统一点结构似然 `D5Scorer.point_loglik`（固定beam32无阈值/权重），全量2629：RR .0329→.0484，RRE 41.80→28.31°，RTE .656→.515，bad 2582；oracle beam any-RR1 4.07%→7.27%，best RRE med14.59→7.23；point-only .0491/27.30/.507略好于comb .0484/28.31；token-only .0038仍差。下一步将voxel token换成稳定结构约束token并用显式约束残差替代token平均核；不调权重/阈值/分支。
- 2026-12-23 KSC v6 negative: surfel(真实点+法向,0.15m格)+PPF式有向点对D4种子 全量2629 RR .0062/RRE53.64/.929（surfel+triple .0209/44.57/.810），均差于v5 .0484/28.31/.515；回退v5，失败因单点法向/跨视角点采样不稳定。下一步KSF约束改多支撑边/平面/交点/入射/间距，不调beam/权重/阈值；notebook仍v5渲染stride2。
- 2026-12-23 RR>0.5165 状态：KSC 最小单一架构优化 v5 .0484（v1 .0303→v4 .0329→v5 .0484；v6 surfel/PPF .0062/.0209 回退），oracle beam any-RR1 7.27%，远未达标且瓶颈在 KSF/D4生成。重新运行现有 MVF-D4D5（`run_mvf_d4d5.py --dataset 7scenes`，7/7 tests PASS，all_checks=True）：7S 2629 RR .542424 > .5165，RRE6.2988/4.2270，RTE.1693/.1301，bad1639；SN既有.732451。它是既有统一连续结构场+D4/D5冻结回放，非KSC新结果且含既有4族权重/zscore，是否采用需用户确认；默认未改。详见 `idea-stage/KSC_TO_MVF_DECISION_20261223.md`。
- 2026-12-23 用户质疑 MVF 架构讲故事：MVF D4 五来源拼盘+D5 固定权重/zscore 3/4/2/1，不采用为最终方案（.5424仅历史对照）。自然候选诊断（全量2629，GT离线）：anchor+d4自然连续候选 oracle any-RR1 .529>0.5165，但现有D5排序 .4014、单点结构似然 .3436、单normal_dot .38；全池MVF .5424依赖多来源拼接。结论：自然路线候选覆盖接近门槛，短板是单连续似然排序与自然D4局部质量；新方案约束：单一结构场/单一 D4 自然求解器（identity内种子非独立流）/单一 D5 连续能量（无zscore/7通道/固定权重/阈值/表型分支）；详案 `idea-stage/KSC_NATURAL_SINGLE_ARCH_20261223.md`。默认未改。
- 2026-12-23 自然单能量进一步诊断：anchor+d4 natural oracle .529；单通道自然池 max .382(fill.nd)/.380(raw.nd)；单点能量变体100对 .25-.35；ContinuousObjective自然精化+同目标全量50对 .199；候选级AUC高(.815)但pair内排序差(.34-.40) → 自然单架构目前未达0.5165；不采用MVF拼盘/固定权重作为新故事；详记 `KSC_NATURAL_SINGLE_ARCH_20261223.md`。
- 2026-12-23 单一连续目标结果：在 frozen 统一候选库 pool_unique 上仅用 raw fill.normal_dot argmax（无zscore/7通道/固定权重/阈值/分支/训练；GT仅离线），全量7S 2629 RR **.532649 > 0.5165**，RRE8.158/RTE.1857/bad1684，n_err0，wall1.3s(回放)；脚本 `run_single_normal_select.py` 输出 `single_normal_full2629.json`；D4仍是既有统一候选库，来源拼接问题未彻底消失，不能称自然D4已解决；对照MVF .542424/RRE6.299/RTE.1693/bad1639需披露。详记 `idea-stage/KSC_SINGLE_NORMAL_RESULT_20261223.md`。
- 2026-12-23 当前架构流程写入 `/home/data/return/paper_exam/tmp_2.md`：D1-D3统一结构场缓存（源DA3/目标渲染深度2500结构点）→ D4 frozen pool_unique（anchor+d4+sp_raw/sp_filled/sp_point去重）→ D5单一目标 raw fill.normal_dot argmax（无zscore/7通道/权重/阈值/分支）→ eval_ours_pair；全量7S RR .532649>0.5165。D4自然化尝试：anchor+d4 oracle.529但单fillnd选择.38；单SP(.318-.346)/SPunion .4533；d4+SPunion .5286；全五源 .5326 → 单D5目标下需d4+SP联合候选，单一连续/单SP自然候选不足，自然单一D4尚未闭合；不冒充完成。
- 2026-12-23 D4单一算法尝试：`run_d4_single_sp_normal.py` 用同一SP一次运行全候选(pool13+refined16去重) + D5单一fill.normal_dot（无权重/zscore/阈值），50对抽样 RR .4440/RRE15.30/RTE.334/bad38；单SP/单D4自然池均不足以>0.5165；`d4+SP三视图 .5286`、全五源 .532649才过线，D4自然单算法收敛尚未成功；tmp_2.md §7 已补记，不冒充完成。
- 2026-12-23 D4组件消融（全量2629，D5单一fill.normal_dot）：anchor RR.3286/oracle.362；d4 .3712/.514；SP_raw .3349/.531、SP_filled .3178/.470、SP_point .3462/.519；SP_all .4533/.714；**d4+SP_all .5286/.805**；all5 .5326/.811；oracle归属 d4-only238/SP-only765/both1113/neither513 → 两组件互补且单SP/单D4均不足，可作为“同一D4结构场假设框架：结构先验候选→连续搜索精化”的双阶段故事内容；候选预算39→52需披露，实现仍需统一同一求解器。输出 `d4_component_ablation_full2629.json`；tmp_2.md §8。

## 2026-12-23 统一 D4 + 单一 D5 全量评测
- 统一 D4 接口：连续搜索阶段（anchor/d4）+ 结构先验阶段（sp_raw/sp_filled/sp_point）合成同一去重候选库；D5 仅取单一 `fill.normal_dot` argmax。
- 7Scenes 2629：RR **0.532649**（>0.5165），RRE 8.158°，RTE .1857m，bad 1684，0 error。
- ScanNet 551：离线复算 RR 0.704486，RRE 5.441°，RTE .1473m，低于 .7324 目标，未达标。
- RGBDv2 231：现有 eval `pool_unique::M_fill_nd` RR 0.647378，RRE 15.139°，RTE .2016m，略低于 default .651203。
- 诚实边界：统一求解器底层为冻结证据/候选回放，未完成端到端在线重构；SN 尚未用统一 `eval_agreement_v2` 生成正式 pose/doc。
