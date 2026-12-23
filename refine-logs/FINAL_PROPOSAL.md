# FINAL PROPOSAL（2026-12-18）：MP-RoMa-Pose —— 保留多峰跨模态关联分布，推迟对应决策到共同 SE(3) 连续求解

> 状态：idea-discovery 输出的候选提案；**尚未实现新代码、尚未执行新 pilot**。正式 Codex 评审（gpt-6-astra max，thread `01a28799-550b-7602-823c-e8de61a495bc`）：F/P 均 **PROCEED WITH CAUTION**；F 优先，P 修正源内参与共同固定证据后作备选；撤回“首次多峰概率求姿态/首次免训练重渲染匹配/不退化保证”等主张。前置分支 TF_ANCHOR/D4–D5 结构似然评分已结束（用户 2026-12-18 要求结束该分支，找别的思路）。本轮不训练、不使用 GT/推理标注/硬阈值分类、不使用 FreeReg 原始分支/特征/缓存，不测试 RGBDv2/TUM/12Scenes。  
> 外部评审：见 `idea-stage/IDEA_REPORT.md#external-critical-review`、`.aris/traces/idea-discovery/i2p-post-tf-pivot-20261218/formal_novelty_and_review.md` 与 `.aris/runs/i2p-post-tf-pivot-20261218.json`；未获人工 pilot 结果前不宣称性能提升。

## 0. Problem Anchor（冻结）

**问题**：在禁止任务训练、推理只用源 RGB + 目标单帧无色点云（目标相机内参与源相机内参分别可得/可标定；目标可渲染深度/点索引）的条件下，如何在 7Scenes/ScanNet 上稳定恢复 6-DoF 位姿，并在后续 RGBDv2/TUM/12Scenes 泛化？  
**锚点假设**：冻结跨模态匹配器 MatchAnything-RoMa 的原始 `gm_cls` 已经给出源像素到 64×64 目标 anchor 的**多峰软关联分布**，但现有 `cls_to_flow_refine` 只保留主峰及 4 个邻域 anchor，随后置信度/MNN/ROI/RANSAC 等处理进一步丢弃其它峰；在重复平面、低重叠与跨模态外观失配场景，正确对应可能位于次级峰。若把对应决策推迟，让共同 SE(3) 位姿几何在**完整多峰分布**上以连续似然/EM 求解，可能恢复被主峰压缩破坏的全局一致解。  
**不做什么**：不训练/微调任何网络或适配器；不使用 GT 位姿、人工标注/ROI/oracle 作为推理输入；不引入硬阈值分类（不使用 confidence/prob/MNN/ROI/inlier 阈值；固定采样/提案预算是允许的运行时预算）；不使用 FreeReg 分支、特征、缓存或对应；不生成伪 RGB；不继续 D4/D5 结构似然核/权重/描述子；不按单数据集调参；不测试 RGBDv2/TUM/12Scenes。

## 1. 研究动机

1. 旧 TF_GLOBAL 默认（V2 target + base D4/D5）全量 v2：7S2629 RR `.3286`/RRE `8.28°`/RTE `.240m`/bad2112，SN551 RR `.6191`/4.96°/.168m/bad319；连续多轮结构核/目标场重设计（TF_MIX、TF_ANCHOR）不能同时在两数据集成立，且本质仍缺“哪面墙/哪个物体对应”的身份信息。
2. 旧证据显示冻结跨模态密集匹配是一个强前端：严格设置下 MatchAnything-RoMa 在“源 RGB ↔ 深度条件化目标图（只用目标实测深度，不生成、不读目标 RGB）”上旧 60 对单源 59/60；但同时 RoMa 单源在旧 tune 28 对 25/28 vs FreeReg+剪枝 27/28、确认 24 对 22/24 vs 24/24，历史 44 对 35/44 vs 41/44——前端有信号但不足以直接宣布成功。
3. **可检验的具体信息丢失点**：本地 MatchAnything-RoMa 的 `matcher.forward` 输出 `gm_cls`（64×64 目标 anchor 类分布）和 `gm_certainty`；`cls_to_flow_refine` 先 softmax 取 `mode`，只 gather `mode±1, mode±res` 五邻域生成 flow（`roma/models/matcher.py` 与 `roma/utils/utils.py`）。已有实验只使用压缩后的 flow/主峰对应，从未等预算比较“保留完整多峰分布并把决策交给 SE(3)”。
4. 因此首要问题不是再造一个几何似然分数，而是检验：**多峰关联信息是否在求 pose 前被丢掉，以及共同 SE(3) 约束能否在严格跨模态 I2P 中有效裁决多峰**。这是可在本地权重/代码上经 2h 等预算因果 pilot 直接证伪的机制假设。

## 2. 实际推理流程（训练-free / 无 GT / 无阈值）

结构图：`idea-stage/figures/mproma_flow.png`（脚本 `idea-stage/figures/draw_mproma_flow.py`）。

1. **目标几何条件图**：目标单帧点云 Q 在目标相机系用已知 Kt 做 z-buffer 渲染，保存 depth 与每像素原始目标 3D 点索引（可见性/空洞显式；禁止 GT 位姿渲染）。按固定连续归一化（例如 inverse/log/线性缩放，仅使用有效深度统计，无阈值截断；模型/方案冻结后不扫）转成目标深度条件图，作为 RoMa 的 target 输入（不使用目标 RGB/颜色/语义）。
2. **源输入**：源 RGB 图像；源相机内参 Ks 从数据自身标定读取（若不可得则用冻结标定模型/用户提供的标定；不能默认 Kt=Ks；不使用 GT pose）。
3. **冻结 MatchAnything-RoMa 前向（读取未压缩分布）**：绕开 `match/sample` 及 `cls_to_flow_refine` 的阈值/主峰采样，直接从模型 forward 读取 raw `gm_cls`（source query × target anchor 分布，anchor 空间为规则 64×64 网格）与连续 `gm_certainty`；保留空间坐标变换（source/target resize/padding 的逆映射）和空/出界 anchor 的显式处理。
4. **固定预算多峰采样 / 完整分布似然**：对固定预算源 query 集合（全 coarse grid 或预注册固定子集）保留每 query 的关联分布 `p_i(a)` 和 certainty `c_i`；固定预算采样/保留多峰 anchor（不是概率阈值筛除；anchor 映射到目标深度条件图像素并对有效像素用 depth/点索引得到原始目标 3D 点 Q_a）。位姿似然采用连续几何核：
   - 分布→位姿：`L(T) = Σ_i w_i log( (1-c_i) U + c_i Σ_a p_i(a) K( π(T Q_a) - u_i ) )`，其中 `π` 是源相机投影，`K` 是连续核（尺度固定预注册/按图像尺度归一化），`U` 固定 null 均匀项；温度/null/certainty 不通过拟合/调参吸收错误位姿，不对候选内做 min-max。
   - 或等价 **EM/软对应**：`q_ia ∝ p_i(a) K(π(T Q_a)-u_i)`（E 步），加权 PnP/Kabsch 更新 T（M 步），固定轮数；不把 argmax/阈值内点当硬分类。
5. **提案 bank 与细匹配一致性**：用固定预算从多峰采样生成 P3P/加权 Kabsch 位姿提案（保留父候选，不按硬阈值去重）；对每个候选位姿，若需要 Matcher 的 fine flow/refiner，必须分别用该位姿诱导的 flow 调用同一冻结 fine refiner（**禁止把主峰路径 fine 残差搬运到其它峰**）；最终用同一连续分布+几何核排序输出单一 pose（及可选软对应/多峰后验）。
6. **输出**：cloud→image `T`；若输出对应，按 AGENTS v2 协议可计算 IR/FMR，否则 IR/FMR=N/A（不得伪造对应）。推理仅读源 RGB + 目标 cloud + 内参；不读源/目标 GT pose、深度 GT 或任何标注。

**实现契约（按 Codex 正式评审修正，必须先写入代码再 pilot）**：
- 固定源 RGB 为 query（image0）、目标深度条件图为 key（image1）：query 像素绑定源图坐标 u_i，64×64 类别轴位于目标 anchor；如包装 API 方向相反，必须显式转置/重写公式并保存方向审计。每个目标 anchor 只能通过目标深度渲染图的原始点索引绑定原始目标 3D 点 Q_a；禁止用 splat 混合插值深度反投影成新实测点。
- `gm_certainty` 与 4096 anchor logits 是分开的头（`transformer/__init__.py:30`）；不是已训练 null 类。温度、null 构造、certainty 转换、无效/出界 anchor 处理全部预注册冻结；不得让错误 pose 靠增大 null/展宽分布/降低困难点权重得利；输出称“复合匹配似然代理”而非校准 pose posterior。
- 必须绕过本地 RoMa 包装层的 certainty 阈值、`cert_clamp`、MNN/ROI 后处理，直接取原始 forward 张量；仅设 `match_thresh=0` 不等于无阈值。禁止手工阈值（包括“深度差<某值才可见”“certainty>阈值”）；原始无效采样/相机定义域/最近表面成像关系不属于手工阈值；有限候选取 argmin 属于优化，额外经验容差接受规则不采纳。
- 替代峰的 fine refiner 必须按该位姿 induced flow 重新运行且固定调用预算；最终报告精修前后，并证明收益非来自“完整分布后重新用单峰机制选择”。若数学目标与 NRE 等价须明确归属，不能人为造弱 NRE 基线再包装新算法。
- **源内参契约**：当前严格输入只明确 Kt；F 的 P3P 和 P 的源视角渲染需要 Ks。若任务协议未提供源标定，则须用冻结内参模型从源 RGB 预测 Ks 且全臂固定；不能暗用数据集源标定或默认 Ks=Kt。若评测数据提供官方源标定则显式列为允许输入并记录来源。
- 评审修正主张边界：**撤回**首次保留多峰/首次让位姿裁决对应/首次完整概率图求 pose/首次从分布采样姿态；`MP-RoMa-Pose` 定位为冻结跨模态关联分布上的延迟决策工程迁移与等预算因果检验。

## 3. 等预算因果 pilot 与基线（预注册；尚未运行）

- **固定样本**：按 `pair_id` hash 分层抽取，7Scenes 每 scene 4 对共 28，ScanNet 每 scene 2 对共 62，共 90 对；场景内按 hash 交替分配到两个互斥 45 对块 B0/B1（7S 每 scene 2/2、SN 每 scene 1/1），两块各覆盖全部 38 scene；不按旧成败/GT/场景名挑样本；两库分开报告 scene 宏平均与逐对 lost/gain。
- **F 因子消融臂（同源前向、同 certainty/null/温度、同 query/anchor/提案/种子/优化步数/fine 调用预算、同连续求解器）**：
  - F00：主峰邻域提案 + 主峰对应证据（现有 `cls_to_flow_refine` 主峰路径基线）；
  - F10：完整分布提案 + 主峰对应证据；
  - F01：主峰邻域提案 + 完整分布对应证据；
  - F11：完整分布提案 + 完整分布对应证据（MP-RoMa-Pose 本方法）；
  - F-shuffle：保留主峰邻域/certainty/每行概率质量与熵，打乱非主峰空间位置后走 F11。
  所有臂不用 confidence/MNN/ROI/inlier 阈值；固定预算采样/提案/优化选择允许；每个候选/每个 induced flow 的 fine refiner 都需重跑，不得搬用主峰残差；提案/精修/求解预算固定并记录。
- **指标**：统一 v2 `eval_ours_pair`（7S/SN 逐 scene 宏平均 RR、RRE、RTE、bad_pose、无效 pose 数、净救回/弄丢；若输出对应另报 IR/FMR；完整端到端耗时/显存）；B0/B1 分别报告，不能只看合计或删难 pair。
- **Kill / 继续判据**：F11 在两固定块/两数据集均无相对 F00 的可重复净收益；或 F-shuffle≈F11（收益不依赖非主峰正确空间信息）；或只有增加提案/精修预算才赢；或仅单库改善另一库持续退化；或需反复调温度/null/筛选规则；或 F11 持续增加 bad_pose/耗时不可接受 → 停止该版本、保留负结果，不写“理论上所有次峰无用”，不调参追分。只有 F11 在 B0/B1 方向一致、两库 scene 宏 RR 改善且 bad 不增，才进入 M2/全量评审。
- **实现预算**：先 10–20 分钟接口/张量形状/逆坐标冒烟，再跑 90 对；不把生成/下载算作机制阴性；若超时记为工程未就绪。当前 idea-discovery 阶段不执行，等待人类批准/实现。

## 4. 备选与外部基线（不在本轮主线）

- **PCR-Match（备选 idea，修正后）**：ReFineR 本身已 training-free 且比较连续两次 MatchAnything，因此不能把“免训练/两次匹配”当区别；本方法差异仅严格单帧点云、端到端全局自举、冻结 RGB—深度匹配器+连续求解+无阈值、检验视角变化是否改善同一冻结匹配器。one-shot 跨视角 RoMa 得到合法初姿后，在源相机渲染当前位姿目标深度条件图（保留原始点索引，不用混合插值深度冒充实测3D）→冻结 RoMa 匹配→连续加权 PnP/SE3 固定两轮。**剧烈修正**：各轮对应/可见点变化使自身残差不可横比；父子候选必须用共同固定证据（例如固定原生目标视角一次匹配分布、固定原目标点集/归一化/null 规则）比较；同时单独报告直接输出最后一轮 P-last，另做恒等投影对应审计（u_i=π(Ks T_k q_i)）确认反馈自证；固定 T0 渲染重复匹配 P-fixed 等预算对照。若坚持“自身残差下降/父候选保留保证不退化”则 ABANDON。需先修正源内参契约（同 F）。
- **RN-SGR（暂缓）**：独立 RGB 法向（DSINE）修复源几何；需下载新权重；不能凭空假设增益或让修正只影响表面残差而不进入 pose 后端。
- **DRS-VPT（外部监督基线，不是本方法）**：公开代码/2.9GB 权重、接受单图 RGB+无色点云；但训练含 7Scenes/ScanNet++，不能作未见环境零样本证据，也不能把已有监督模型能力包装为新方法；部署/污染审计另行进行。
- **其他淘汰/延后理由**：见 `idea-stage/IDEA_REPORT.md` 的 Ranked/Eliminated 表（生成伪 RGB、源参考生成评分、特征替换、硬阈值结构边/实例、GSF 渲染搜索、TF_ANCHOR 等已关闭）。

## 5. 泛化与风险（诚实）

- 方法不使用场景类别/数据集阈值；源/目标分辨率与深度尺度通过固定几何投影和归一化处理，预期可迁移到 RGBDv2/TUM/12Scenes，但**本轮未测试**，须后续统一协议验证。
- 预训练权重数据污染风险：MatchAnything/RoMa 为大范围训练模型；本项目声称 training-free 指不新增任务训练，不声称预训练模型未见过相关数据；报告需披露模型数据与评测集重叠风险。
- 计算风险：`gm_cls` 64×64 anchor × source grid 可能张量较大；固定 query/anchor 预算与分块/半精度需在实现时审计，不能把减少样本当阈值筛选；若完整分布内存/时延不可接受，先以固定预算近似并作对照。
- 失败模式：完全对称/无纹理场景下多峰都可能几何一致，任何 pose 不可辨识；前端关联无信息时保留更多峰只放大噪声；错误峰本身可形成一致刚体；单帧目标遮挡/空洞使 anchor→3D 映射缺失；DA3 不需要（本方法只用源 RGB+目标点云），但源内参不准会破坏投影。

---

# FINAL PROPOSAL（2026-12-20，实例场分支）：Pilot 1 ②有向遮挡所有权 NO-GO，下一候选 ⑥实例相关深度误差场（草案）

> 状态：idea-discovery 实例场分支；**②机制已按预注册 kill criteria 判 NO-GO；当前没有已验证可改默认的实例场方法**；下一候选 ⑥ 为待研究评审/独立 pilot 的提案，不修改冻结默认 StructBank-MEV。完整 pilot 结果 `idea-stage/INSTANCE_FIELD_PILOT_RESULTS_20261220.md`；计划/修订 `idea-stage/INSTANCE_FIELD_DISCOVERY_PLAN_20261220.md`；下一步草案 `idea-stage/INSTANCE_FIELD_NEXT_PROPOSAL_20261220.md`；文献/查新记录 `research-wiki/papers/`、`LITERATURE_RETRIEVAL.md`。

## Problem Anchor（实例场分支）
- 用户目标：在 training-free、无 GT/标注/ROI、无硬阈值分类、无 RoMa/FreeReg 分支约束下，检验能否构建“实例场”补结构场（D1–D3 平面/法向/edge field + FixedSourceViewObjective/D5 验证头）在纹理多/实例多场景的弱势；输入 source=RGB+DA3 预测深度，target=单帧无色点云/深度（无 RGB/语义身份）。
- 当前默认冻结数据：StructBank-MEV 7S RR .4642 / oracle_new .6442 / full27 .6580 / DA3 .5166；SN .7079/.8290/.8505/.6218；诊断 selection failure 18.01/12.10pp、retention 1.38/2.16pp、generation coverage 34.20/14.95pp；normal_dot 最强单通道；fixedfield 占 verifier 87–88%。

## What was tested and rejected（Pilot 1）
- ② 有向遮挡所有权：7S 56 + SN16 distinct scenes；raw SAM3 `forward_grounding`（无阈值过滤，same-query signed boundary vector）、固定 source 分母、GT c2i 指标自测通过。结果：7S occ_dir RR .2857 vs combined .5000（AUC .5669 vs .8685，repairs/regressions 1/13，ΔRR −.2143 CI[−.304,−.125]）；SN .3750 vs .5625（AUC .4063 vs .8972，0/3，ΔRR −.1875）。GT observability occ_dir 不优于 undirected/DA3-only/shuffled；conditional residual/融合无增量。**判 NO-GO**。
- 纹理前提：full 7S 2629/SN551 场景内 Spearman 7S −.030/AUC .479，SN +.062/.551；控制 scene+overlap 标准偏 Spearman 仅 −.008（SN +.045）；不支持“纹理多→结构场失效”普遍因果，不能断言完全由场景组成；实例多无有效度量（raw query 恒 4000 非实例数）。
- 文献/查新：② 已直接对标 Rotter 2022、Calib-Anything、EdgeCalib/PAIRS-Calib、PHOSA/P2ORM、SAM-6D/FoundationPose/FreeZe 等；不可宣称首次。

## Next Candidate ⑥：Instance-Correlated Depth Error Field（ICEF，训练-free、无 target 实例身份）
- 核心假设：DA3/深度/表面残差在源实例内相关，现有密集固定场/D5 将同一物体多点当独立证据会重复计票，扭曲候选排序（与 7S D5 shared-witness 最大负贡献一致）；用源实例场只作为**误差相关分组**、不用作 target 身份/几何匹配。
- 方法：raw SAM3 软 mask → 连续低秩实例分组特征 `A`（无硬阈值/编号）；target 无色几何只提供候选残差 `r(T)`；预注册 `Σ=Σ0+τ²AA^T`，Gaussian/低秩 GP 边际评分（Woodbury；log det 正确处理；不按数据集调 τ/Σ0；不输出 per-instance 自由位姿/缩放）。进入冻结 bank 的连续验证/选择头；不改 proposal/默认。
- 强制 novelty/对照：低秩 GP/随机效应公式本身非新（DepthCov/COMO/DeepFactors）；必须证明真实实例分组优于面积/边界复杂度匹配的空间/SLIC 伪分组与同对角独立噪声；仅打乱实例编号无意义；发现收益仅来自全局降权/方差膨胀则 kill。前提离线诊断：source GT depth 与 DA3 log-depth 误差的组内相关性/方差解释率（真实实例 vs 伪分组）。
- 最小 Pilot 2（待独立计划/流程图/评审后执行）：同固定 72 对机制 pilot；冻结银行候选；per dataset scene-macro RR/RRE/RTE/bad_pose、within-pair AUC（NA披露）、paired repairs/regressions+scene bootstrap CI、控制旧五通道+combined+supports 的 offline residual；成功后才做全量 7S/SN 预注册确认。
- Kill criteria：真实分组不比伪分组/空间分组好；仅靠方差膨胀/放宽位姿约束；需按数据集调参；控制旧通道后无增量；RRE/RTE/bad_pose 恶化。

## 备选（不同时启动）
- ④ 对象布局复合势 proposal（需等槽位/等搜索预算、真正对象间耦合、不可由整场密度/线性对象聚合重写；Generation coverage 34.20/14.95pp）；① 无身份分区—扩散关系场（需物理可观测关系论证，非 GW 换核）；native SAM3 `semantic_seg`/PCM 冻结接口只读探针。

## 诚实边界
- 目前没有任何实例场机制被证实优于现有结构多通道；不修改默认配置/权重/阈值；不把“未发现”写成“已证伪所有实例场”；继续按可证伪 pilot 推进，若候选均阴性则如实报告并回到诊断选出的验证头/生成覆盖主问题。



### 2026-12-20 追加修订（research-review thread `01a293e5-0c34-74b0-b789-9d1e176002c6`）
- ② 有向遮挡所有权 **ABANDON**；整体实例场 **PROCEED WITH CAUTION**；优先 ⑥→④→①。修复控制变换 bug（near/far 旋转误当平移）并重跑 observability/GT-depth：7S occ_dir near/far +.00012/.625、+.00101/.804 不优于 undir/spatial/shuffled；SN +.00145/.812、+.00223/.938 低于 DA3-only +.00185/.688、+.00282/1.0；候选级 RR/AUC/融合不变（7S occ_dir .2857/AUC .5669 vs combined .5000/.8685；SN .3750/.4063 vs .5625/.8972），② kill 成立。
- ⑥ 候选实现前硬性条件（缺失观测数学处理、逐 query soft membership 缓存/计票测试、离线 DA3-vs-GT log-depth 相关性前提、固定 diag(C)=1/ρ∈{0,1/2}/Δℓcorr、对角/全局偏置/空间/几何/行置换对照）见 `INSTANCE_FIELD_PILOT_RESULTS_20261220.md` §5 与 `INSTANCE_FIELD_NEXT_PROPOSAL_20261220.md` §4；当前 ⑥ 仍为提案，不能称为已可运行或有正信号。
- 口径披露：AUC 分母 7S 37/56、SN 11/16（12 oracle 中1 NA；总16另有4全负）；surface/free_safe 分母含 front(T) 非固定源分母，free_safe 空支持0不作正向证据；纹理 standard partial Spearman 控制 scene+overlap 7S −.008/SN +.045，动机改为“未支持普遍纹理因果，对象复杂度未测”。


---

### 2026-12-21 实例场方向修订（用户否决 ⑥ ICEF；IABEF 提案/未验证）
- 用户否决 ⑥“太麻烦、动机很奇怪”；本轮不实现、不跑新实验、不改默认。新方向 **IABEF 实例面积平衡证据场**：
  - 动机：结构评分按可见样本累积证据，区域面积与位姿判别力未必一致；检验源侧实例面积再权能否在冻结几何与选择流程下，提供超过对象性权及空间伪权重的稳定增量（不再把纹理因果/独立误差/等票/隐藏支持不获益当已证前提）。
  - 机制：冻结 SAM3 raw soft mask/confidence → `r_k=c_k m_k/(A_k+ε)` → `b=max_k r_k` → `b̃=(b+δ)/(mean_valid(b)+δ)` → `w_inst=0.5*b̃+0.5`；只改源权重 `w_t_new=q_t·B[M·w_inst](x_t)`（`B` 冻结 masked-bilinear，原 `dot_t`/除法稳定项/空支持返回不变）；`w_inst≡1` 必须分数与选择精确复现冻结 `normal_dot`（硬契约）；另设固定源分母对照。仅替换冻结组合中的 `normal_dot`（权重不变），冻结 14 槽 bank；保留单通道；先看无面积 objectness。
  - 评审：Codex CLI fallback（MCP 不可用；proxy）fresh session `01a29659-f4ad-78a3-afaa-34075c2180d0`，**ACCEPT WITH FIXES**；2 CRITICAL（归一化/小 mask 安全、均匀权契约）+3 MAJOR（隐藏支持、lock/重复碎片/一物体一票、证伪范围/CI/FPS）全部修入 `idea-stage/INSTANCE_FIELD_DIRECTION_REVISION_20261221.md` §8。
  - 状态：提案/未验证；`idea-stage/docs/research_contract.md` 已更新；流程图 `idea-stage/figures/instance_measure_field_flow.png`；无新代码/无新结果；默认 `config/d1d_default.yaml` 与 StructBank-MEV 未改。


---

### 2026-12-21 IABEF 执行结果（/experiment-bridge；NO-GO，默认未改）
- 已实现 `experiments/freereg_instancefield/{sam3_area_weight,iabef_probe,test_*}.py` 并跑完固定 72 对；Codex code review round1 REJECT (`01a2966b-d8ee-7a41-aea6-06f4fbb7abf2`)→round2 ACCEPT WITH FIXES (`01a29677-5c1e-74f2-88ed-e61f86b1b4a5`) 且全部修复；单测 5+2+1 PASS。
- 结果：7S primary `combined_replace_normal_dot_area` RR .5000 vs uniform .5000（Δ0 CI[−.0536,+.0536]）vs spatial .5000（Δ0）；SN .6875 vs uniform .5625（Δ+.125 CI[0,+.3125]）vs spatial .6875（Δ0）；fixed-denom RR差0；无面积/单通道无一致增量。按预注册 KILL 判 **NO-GO**；不调参、不换样、不改默认；详 `idea-stage/INSTANCE_FIELD_IABEF_RESULTS_20261221.md`、`output/freereg_instancefield/iabef_results.json`。


---

## 2026-12-21 方案（run `instance-observation-20261221`）：SSCOF 承载面—物体星座观察流程（架构级提案；未实现/未填公式）

> 状态：idea-discovery（research-lit → idea-creator → novelty-check → research-review → refine）；**只立观察架构流程，不实现模块/公式、不跑新 pilot**；默认 StructBank-MEV/`config/d1d_default.yaml` 冻结未改。详见 `idea-stage/IDEA_REPORT.md` 2026-12-21 节；架构草案 `output/instance_observation_rethink/architecture_draft.md`；流程图 `idea-stage/figures/observation_arch_flow_20261221.png`。

### Problem Anchor
在纹理多/实例多的室内场景，已有结构场/像素证据（含 IABEF 面积再权）不能稳定选出正确粗位姿；需要先回答“人自然观察什么、在哪对应、怎样证伪/复看”，再填模块/公式。IABEF 失败被定位为观察/架构缺口而非性能优化问题。

### 研究动机
人在杂乱场景先看房间骨架/承载面（地面/墙/桌面等），再看承载面上物体的可见占位、高度、相对布局/遮挡，用整体解释核候选位姿，歧义时再看最能区分假设的一处观察。目标无色点云恰好只有几何支撑面/占据高度/可见表面；源 RGB+DA3+SAM3 仅提供可见轮廓、不要求目标语义/实例 ID。

### SSCOF 架构（五阶段，模块/公式留空）
- **A 房间骨架/承载面**：源 RGB+DA3 平面/重力；目标几何平面/重力；继承关键结构边缘；含 observed/inferred provenance 与 uncertainty；保留无承载面/非桌面路径。
- **B 承载面上可见占位**：源 mask+DA3 → 可见 footprint/高度/中心/相对支撑布局；目标 → 高度/占据峰/可见 footprint（无目标语义/ID；空洞/未观测标 unknown；允许 split/merge；不称完整物体）。
- **C 承载星座→位姿假设**：重力/支撑面配对；固定预算显著观察卡/占位峰（连续支持、无阈值挑选）；几何内在属性+相对星座关系 → 固定数量假设；含 split/merge、重复/对称置换；独立等槽预算验证生成贡献；可接冻结 bank 作对照/fallback。
- **D 解释账本（最小证据）**：固定证据归属/分母（重复 mask 不重复计票；禁止候选缩分母）；仅用 observed 证据核支撑/接触、可见占位布局、可见表面遮挡/一致性；unknown 既非矛盾也非正证据；无目标自由空间断言；账本必须改变决策，否则只是日志。
- **E 固定一轮局部复看（可拆卸）**：不设“候选接近才复看”阈值；每 pair 固定一次，选连续分歧最大预注册区域，对全部候选同区公平提高采样/解析或重渲染；必须读取首轮未处理细节；等成本随机复看对照；同帧复看不是独立新视点。

### 观察契约（先于模块/公式冻结）
坐标系/尺度（源 DA3 预测米制且记录不确定性，目标原生云坐标）、法向符号、重力来源；逐字段 observed/inferred/unknown；target 仅有 (N,3) 无采集视点故无自由空间断言；固定分母、连续支持/固定预算、无硬阈值；SAM3 raw/固定 prompt，不逐例人工选/置信阈值；重复/重叠 mask 不重复计票。

### 定位与研究动机/新颖性边界
- Novelty-check（session `01a296ed-b04c-75f3-acad-2ed7ece3acfb`）：PROCEED WITH CAUTION；PROSE/ZeroReg/SG-Reg/SG-PGM/Hg-I2P/G2IA/SAM-6D/FoundationPose/FreeZe 覆盖对象图/场景图/实例验证；SSCOF 可能是“不对称部分观测下以承载参照组织可对应占位关系，并限制解释过程使用不可观测证据”，待等预算对照确认。
- External review（session `01a296f1-39bf-7ab0-8756-e9fbad2ea166`）：PROCEED WITH CAUTION；2 CRITICAL（观察契约未闭合、硬约束/隐藏阈值）+MAJOR（默认冻结/等槽生成贡献/D-E同bank/不删无承载面场景）已修入架构稿与计划。
- 禁宣称首创/首次免训练对象图/场景图/支撑面配准；允许冻结预训练模型；不能把解释账本写成旧残差换名或复看重复同预测。

### 下一步（待用户批准；先架构验证再填公式）
1) M0 观察审计（固定72 + 另设确认集；重采样/split-merge/深度扰动下的承载面/占位卡稳定性与覆盖/失败类型；GT仅offline；不算 oracle 上界）；
2) M1 等预算/等槽架构对照：结构基线/普通几何图/承载星座/+账本/+固定复看/等成本随机复看/承载归属打乱/等规模伪分组/latency-matched 基线；指标/预注册 KILL 见 `refine-logs/EXPERIMENT_PLAN.md`。任何模块/公式在观察审计与对照通过后再填。



---

## 2026-12-22 方案（run `d4-prior-fusion-20261222`）：D4-PriorFusion（SP 先验只作 D4 初始化 + 原始双结构场 + D5 唯一最终选择）

> 状态：方向/方案/图/Codex 设计评审（ACCEPT WITH FIXES，thread `01a29d4e-a392-7c10-a79b-ec4298ecefea`）完成；未实现代码/未跑实验；默认 `config/d1d_default.yaml` 未改。

### Problem Anchor
现有 E2E 架构有独立 SP 分支、额外两套稠密结构场、四路候选流、7 通道 M_dual 权重；用户要求把 SP 优势内化进 D4、扩大 D4 搜索、仅用原本两个结构场、D5 单一选择。

### 研究动机
SP 的有效部件是结构先验假设生成（法向分布旋转假设 + 法向条件化 3D 密度 FFT 平移峰），不是独立分支/私有表示/独立最终评分。若将其仅注入 D4 Stage-1 DE 初始化槽位，所有候选在同一 D4 `ContinuousObjective` 搜索/ICP 提案精修/Stage2 中产生并由冻结 D5 唯一选择，可在保持原始两场与 training-free 下删除额外表示/分支/权重并检验搜索覆盖。

### 方法（评审后修订）
1. 仅加载源 `structural_cache/src`（point_cache_2500）与目标 `structural_cache/tgt_conf_adap_v2`（filled_target_field）；禁止 dense_source_grid/raw_target_field/FixedSourceViewObjective。
2. 先验假设（仅初始化）：`normal_prior_rotations`（64 起点、κ=10、200 单位法向、60 步、核 `exp(κ·(dot²−1))`；零法向排除；先验本地朝相机符号规范化不改冻结 D5 语义）→ 每旋转 `correlation_peaks`（voxel .10m、σ .8、normal_w=2、±2m、8 连续多样性峰 ≤512）→ 转 `x=[rotvec,t]`；**无 prior 子池/无配额/无专属 ICP/不直送 D5**。
3. D4 `solve_continuous`：扩大 restart `seeds=(0,1,2,3)` × `sigmas=(.20,.12)`（8 runs；搜索域仍 SO(3)×[-2,2]^3）；每个 DE run 初始种群固定 `INIT_PRIOR_SLOTS=30` 槽位按固定顺序 round-robin 填入先验 poses（剩余 identity/随机），同预算对照 `D4_INIT_RAND` 填随机 poses；DE 输出 raw + 加权 ICP/Umeyama 提案精修；`stage2_top=4` 在统一候选池上做平移 DE；不使用 `n_cand_top=20` 截断，去重后完整候选送 D5（BASE 13 / EXP/MAIN ≤21）。
4. D5 唯一最终选择：冻结 `s_sel(n=400,w_exp=2,w_floor=0)+0.05*s_search(n=350,w_exp=1,w_floor=.3)`、`sg=.15,st=.40`；argmax 首个，输出原始 T_i2c，无 post-selection refine。
5. 删除：独立 SP 分支、sp_raw/sp_filled、anchor 流、raw/fill/rot/nn 通道、M_dual zscore/权重。

### 预注册 arms / 指标 / KILL
见 `idea-stage/D4_PRIOR_FUSION_PLAN_20261222.md` §3/§5：M0 单测+固定 6 对 smoke+D4_DEV28 工程/明显无效止损；M1 固定 val322 六臂 `D4_BASE/D4_EXP/D4_INIT_RAND/D4_PRIOR_NOROT/D4_PRIOR_NOFFT/D4_MAIN`；主比较 MAIN vs INIT_RAND 需 RR 严格增且 RRE/RTE/bad 不劣；另报 vs BASE/EXP；成本门同机 main 中位端到端 wall ≤2.0× EXP；M2 仅 GO 后冻结常数跑 7S2629/SN551/RGBD231 统一 v2 gate（RR>DA3 三数据集、default 全指标非劣、固定分母），不调参/不删分母。已知冻结 D5 风险大、可能不达标，如实报告。


---

## 2026-12-22 MVF-D4D5（用户澄清：可修改 D4/D5 且可用额外结构场，但架构不能丑陋）
- 方向：把多表示/多证据整理为多视图结构场 Φ={S_dense,S_cache}×{T_obs,T_fill}；D4 统一去重候选库 C(D4)；D5 四族评分 `3 z(E_D5)+4G+2z(E_rot)+1z(E_nn)`，`G=2zbar_ND+zbar_EC`, `zbar=0.5(z_obs+z_fill)` after per-channel z（不再标准化）。
- 验证：7S 2629 RR .542424/RRE 6.298839/4.227014/RTE .169255/.130061/bad1639；SN 551 RR .732451/4.605133/2.456057/.129975/.097330/bad224；统一 evaluator checks/user_goal=True；全量选择与历史 M_dual 0 mismatch；7/7 tests PASS。
- 披露：冻结 GT-free 候选/证据回放；D4 搜索算法未改；四族语义分组仍含7个底层z统计量；anchor 为单独连续初始解非 D4 top1。详见 `idea-stage/MVF_D4D5_PLAN_20261222.md`、`output/freereg_mvf_d4d5/review_log_20261222.md`。
