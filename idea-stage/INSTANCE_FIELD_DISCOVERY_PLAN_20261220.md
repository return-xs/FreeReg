# 实例场补结构场：idea discovery 计划与最小 pilot 设计（2026-12-20）

## 0. 研究动机（重述用户目标）
用户提出：既然当前结构场（D1–D3 平面/法向/edge field，驱动 SP proposal 与多通道验证头）在纹理多、实例多的场景不是那么适用，是否可以构建一个“实例场”，刚好补上结构场的弱势。本轮 `/idea-discovery` 目标是：调研现有文献与项目旧证据，提出财务可行且机制新的候选“实例场”方向，经过查新、Codex 外部评审和最小可证伪 pilot，形成可执行的下一步方案；**不修改冻结默认 StructBank-MEV，不训练，不让 GT 进入推理/选择，不使用硬阈值分类门控、RoMa/FreeReg 分支/特征/缓存**。

## 1. 当前证据边界
- 最近 StructBank-MEV 瓶颈诊断（`STRUCTBANK_DIAGNOSIS_RESULTS_20261220.md`）：
  - 7S：selected RR .4642 / retained bank oracle .6442（selection failure 18.01pp）/ all27 .6580 / DA3 .5166；retention 1.38pp；generation coverage 34.20pp（723 对）；选择 miss 中 normal_dot 最强单通道、D5 shared-witness 加权负贡献最大；RTE 超阈为主但旋转项能量也大。
  - ScanNet：selected .7079 / oracle .8290 / all27 .8505 / DA3 .6218；selection failure 12.10pp、retention 2.16pp、generation 14.95pp。
  - 成本：retained verifier 中 `normal_dot+edge_cd` 的 FixedSourceViewObjective 占 87–88%，其中 build_rep 75–78%；完整 proposal 生成 D4/SP 归档 12–79s/pair。
- 结构场在纹理/实例多场景弱的说法目前是**用户假设 + 局部旧线索**（DUALPOSE P1 未找到跨场景一致的平面/残差结构稀缺判别；7S per-scene failure 集中在 redkitchen/chess/heads/fire 等），尚未量化“纹理度/实例数→结构场失败”的因果；pilot 需要先检验基本可观测性。
- 旧实例路线失败（不能重走）：IVR/实例-顶点、SAM3+边匹配（EdgePX SAM3ONLY 弱于 DA3ONLY）、SNAP 点云分割碎裂、Mask3D 不迁移；核心原因是 target 无色稀疏点云没有语义实例身份，且离散实例粒度/阈值不稳定。

## 2. 候选 Idea 列表（Phase 2 brainstorm，待外部评审后细筛）

| # | 代号 | 核心机制（一句话） | 实例场如何定义在 source / target | 进入 pipeline 的位置 | 主要风险 / 旧失败重叠 | 新意层级 |
|---|---|---|---|---|---|---|
| 1 | **PICF** | 候选位姿 T 下把源侧软实例场投到目标几何场，计算表面/遮挡边界/分区一致性 | Source：SAM3 软 mask logits + DA3 3D 提升（连续成员/边界/对象中心场）；Target：无色点云的深度不连续 + 表面/自由空间/深度分层场（无实例语义） | 验证/选择头新增连续通道（或替代/融合 edge_cd）；也可作候选重排 | 目标无色无身份；若与已有 edge/depth 通道高度共线则增量小；SAM3 提示质量 | 中高：pose-conditioned continuous instance-geometry consistency |
| 2 | **IBF** | 只用源实例轮廓场（soft mask boundary）与目标深度不连续/遮挡边界对齐 | Source：SAM3 soft boundary field；Target：raw depth discontinuity field | 验证/选择通道；也可作 proposal objective 的 edge 项替换 | 旧 EdgePX SAM3ONLY 边缘弱；轮廓可能与结构边重复；遮挡/裁剪边界歧义 | 中：结构场 edge 的对象级补充 |
| 3 | **IF-SP** | 用实例内部性/对象权重替代结构 edge 权重，做 normal 分布旋转 + normal-conditioned 3D density FFT 平移 | Source：实例 interiorness/对象性权重 × 法向；Target：纯几何对象性/结构场权重（仍需无色几何场） | 新增 proposal 分支，补 generation coverage；并入固定预算 bank | Target 对象性场不可靠会重复几何实例分割失败；计算成本与 SP 相当（~60s/pair） | 中：互补 proposal 机制 |
| 4 | **FSC** | 自由空间/可见性包络一致性：源实例表面/轮廓投到目标不应占目标可见表面或穿透空闲区 | Source：实例+SAM3+DA3 表面/可见性包络；Target：raw depth z-buffer 表面/自由空间 | 验证头通道/候选过滤（连续软惩罚） | 与 fixedfield depth/support 类似；遮挡与深度尺度误差敏感 | 中 |
| 5 | **SIPF** | 双图谱/亲和场：source 实例亲和图 + target 几何亲和图（深度不连续阻断），比较投影软分区/谱嵌入 | Source：SAM3 mask 共实例亲和 + 3D 邻近；Target：3D 邻近/法向相似/跨深度边亲和（无颜色） | 验证/选择；或对象布局 proposal | target 几何分区碎裂/欠分割；谱嵌入符号/旋转歧义；先验失败风险高 | 高（结构性连续场），失败风险也高 |
| 6 | **TGIF** | 目标侧几何软实例分割（多尺度深度+法向+紧致度）与源实例形状/布局 descriptor OT 匹配生成位姿 | Source：SAM3 对象点云形状/布局；Target：几何区域 proposal+嵌入 | 生成器/新 proposal 分支 | 重复 IVR/3D 几何分割失败；trained-free 目标区域不稳定 | 中高但旧风险高 |
| 7 | **IIF-Refine** | 在粗位姿上按源实例分组做实例内深度/法向 ICP 或对象轮廓局部优化 | Source 实例分区加权；Target 表面/法向 | 精位姿局部优化 | 坏粗位姿无法救回；局部极小；与现有精化/ICP 重叠 | 低–中 |
| 8 | **IFF-Fusion** | 源固定场 edge 与 SAM3 实例边界场连续融合（weighted sum/max）作为 edge_cd 升级 | Source：结构 edge + 实例 boundary；Target：结构 edge | 直接替换/增强现有 edge_cd 通道 | 可能只是换特征/加权， novelty 低；需证明对象边界独立贡献 | 低–中（廉价消融） |
| 9 | **PCM-Field** | 若本地 SAM3 semantic path 可零样本输出 promptable concept maps，用作连续源概念场 | Source：SAM3 semantic path（需核验）；Target：几何场 | 验证/候选 | 论文 UNVEIL 需训练；本地接口未证可零样本；风险高 | 中但依赖未验证接口 |
| 10 | **Instance-Weighted FixedField** | 不改架构，仅用实例 interiorness 作为源点权重进入现有 FixedSourceViewObjective | Source：实例 interiorness × E_s；Target：现有 raw target field | 验证头 fixedfield 源权重 | 可能等同于换 mask/加权（低新意），对 target 无色问题无直接新机制 | 低 |
| 11 | **Contour-Layout Proposal** | 源实例轮廓/质心星座与目标深度不连续围成区域做布局匹配（不做顶点对应） | Source：实例边界+质心；Target：深度不连续轮廓/区域中心 | 生成器/候选 | 旧 IVR 星座/目标分割失败；尺度/目标残缺 | 中低 |
| 12 | **Inst-Text/Query field** | 用 GPT/SAM3 文本提示概念作为语义先验，不固定类别 | Source：开放词表 SAM3 masks；Target：几何 | 源场构建 | 依赖外部 VLM/prompt；不属于 target 几何场新机制；可能只是工具 | 低 |

### 初筛原则（避免旧失败 / 不做简单拼装）
- 剔除 #9（依赖未验证训练式 semantic path）、#12（仅工具/提示词不是机制）、#7（坏粗位姿局部优化无意义）、#11（重复 IVR/目标离散分割失败高风险）。
- **保留 top 3（Pilot 优先级）**：
  1. **PICF**（#1，主）：不要求 target 有语义实例身份；用连续投影一致性把源实例场与 target 几何/可见性场对齐；同时覆盖验证头与候选重排，可验证与结构场通道的互补性。IBF/FSC/SIPF 作为其可消融分量/备选，先合并到 PICF 诊断。
  2. **IF-SP**（#3，备选主）：直接面向 generation coverage（全池无 RR1 34.2%/14.95%），用实例内场权重替换结构 edge 权重，检验是否能提出结构场漏掉的正确候选；但需先证明 target 几何场可用。
  3. **SIPF**（#5，探索）：真正双场连续谱/亲和形式；若 PICF 的投影分区信号显著，再推进其全局 proposal 版本；否则作为负结果记录。
- 注意：**先验证“目标几何是否可观测 source 实例场”这个必要前提**，否则不应直接投入复杂 proposal。Pilot 1（PICF minimal）就是该前提 + 验证通道可行性的最小可证伪实验。

## 3. Minimal Pilot 1 设计（PICF：Instance Field Probe）

### 3.1 固定样本与输入
- **7Scenes**：复用固定 canonical dev56（`output/freereg_swapview/independent_pairs.json`，7 场景×8 对=56，固定分母，非按结果选样）。
- **ScanNet**：从 551 固定 manifest 用规则字符串 `PICF-P1-20261220`：按 `md5(RULE+":"+scene)` 排序取前 16 个 scene，每 scene 内按 `md5(RULE+":"+pair_id)` 排序取第 1 对（16 distinct scenes, fixed denom；pilot 仅机制探针；最终确认必须全量 551）。
- 输入推理时只读：source RGB、source DA3 depth（`output/freereg_coarsepose/.../da3/*.npy`）、target cloud（manifest `target_cloud`）、内参（`swapview_common.get_K`）、当前冻结 bank 候选 T（anchor/D4/SP frozen files；仅用于离线候选评价，不改变默认）；**GT 位姿/GT depth 只由离线 evaluator 读取**。

### 3.2 模型/推理流程（见 `figures/instance_field_pilot_flow.png`）
1. **Source 实例场**：本地冻结 SAM3（`research/sam3/sam3.pt`，`return-unicornn` GPU0）对 source RGB 用固定通用室内名词表（无逐图 GPT；预训练模型推理不训练；保留 soft mask logits + presence score；不在本项目处理链中加入硬阈值）→ 每像素：
   - `M_s(x)` 连续实例成员/对象性（soft mask 概率聚合）；
   - `B_s(x)` 连续实例边界场（soft mask 空间梯度）；
   - 可选 `C_s(x)` 实例内/外距离场与质心相对偏移（DA3 3D 提升后按 mask 软权重统计）。
2. **Target 几何场（无色、无实例语义）**：target cloud → raw z-buffer depth `D_t`、visible mask、深度不连续场 `B_t = ||∇ log(D_t+ε)||` 连续、表面/法向与自由空间占用；不使用 target RGB/标签。
3. **Pose-conditioned 投影**：候选 T（s2t；按项目统一坐标约定）将源 3D 点/soft mask 像素投到 target camera，零扩展/平滑支持权重；计算连续分量（无阈值）：
   - `E_sil(T)`：源实例边界/轮廓投到 target 的边界对齐（与 `B_t` 连续软空间互相关/Dice，边界强度加权）；
   - `E_surf(T)`：源实例内部点与 target 可见表面/深度的一致性（有界连续 log-depth 核，不硬筛选）；对源实例内部权重高、边界/背景权重低；
   - `E_free(T)`：自由空间/遮挡不一致惩罚（投影源点位于 target 可见表面前方且无对应表面）；
   - 可选 `E_part(T)`：软分区一致性（源实例 soft membership 与 target 深度连通/层 affinity 的连续互信息或 soft Dice）；pilot 若实现只做诊断不参与默认。
4. **离线评价（GT only）**：
   - **Observability at GT**：GT 位姿下 `E_sil/E_surf/E_part` 与随机/错位控制（随机平移/旋转或打乱 source mask/边界）对比；报告连续分数分布与 AUC/差异，检验 target 无色几何是否真的承载实例场信号。
   - **Frozen bank 候选评价**：对 7S dev56 与 SN16 每对重建冻结 14-slot bank 的候选 T（anchor+D4+SP 原文件），计算 `E_inst(T)` 与已有五通道（D5/normal_dot/edge_cd/rot/nn 及 combined）在候选级的 AUC(RR) / top1_RR / Spearman(−RRE,−RTE) / 与 combined 的残差互补性（条件增量、paired repairs/regressions；不调权重、不改默认）。
   - **纹理/实例前提**：计算 source RGB 纹理度（梯度幅值/局部熵）与 SAM3 检测实例计数，关联现有 7S/SN formal full eval 的 RR/failure 指标（仅离线描述性，不作门控）。
5. **Kill/continue criteria（预先写定，只作研究决策非处理阈值）**：
   - kill：GT 位姿下 `E_sil/E_surf` 不优于随机/错位控制；或候选级 `E_inst` AUC 接近随机/与现有 edge/depth 通道高度共线且无互补 repairs；或需依赖 target RGB/语义标签/硬阈值才成立。
   - continue：GT 可观测性显著高于控制，且 frozen bank 上 `E_inst` 对 RR/RRE/RTE 有增量信息（paired repairs > regressions 或条件 AUC 明显提升），则推进 PICF 为验证通道/重排候选，再设计 IF-SP proposal 分支；否则记录负结果并转向 IBF/FSC/IF-SP 的其他机制。

### 3.3 产物
- 代码目录：`experiments/freereg_instancefield/`（按规约复制 `pipeline/`；不改冻结默认目录）。
- 输出：`output/freereg_instancefield/`（源 SAM3 soft field 缓存、候选分数 JSON、评测统计、日志）。
- 流程图：`idea-stage/figures/instance_field_pilot_flow.png`（由 `idea-stage/figures/draw_instance_field_pilot_flow.py` 生成）。
- 评审：先提交 Codex `gpt-6-astra(max)` 评审本 plan + 实际推理流程图 + pilot 代码（研究动机必须包含），fix 后运行；结果落盘 IDEA_REPORT/TRACKER/实验树。

## 4. 约束与诚实披露（Pilot 版本）
- SAM3 是已冻结预训练模型推理，不是本项目训练；本地 SAM3 内部存在模型自带置信度筛选（`Sam3Processor`），pilot 将绕开或明确披露并尽量使用 soft logits；若只能使用内部过滤，作为预训练模型组件披露，不在我们的流程中新增阈值分类。
- GT 只用于离线 evaluator/observability 对照；不进入投影评分/选择/权重。
- pilot 的固定常数（prompt 表、图像分辨率、连续核尺度等）预注册写死并披露；**本轮不允许根据 pilot 结果调核宽、提示词、采样或选择阈值**；所有常数一次冻结。
- 不从 pilot 直接宣布默认方法更新；最终 full 7S 2629/ScanNet 551 必须另行计划与评审。


## 5. Codex gpt-6-astra(max) brainstorm 后的机制修订（2026-12-20，thread `01a293c0-15fe-7ce3-b237-9d064f2bedb1`）

Codex 指出三点关键边界，全部采纳：
1. “多纹理/多实例导致结构场失效”仍是待检验假设，必须先用纹理/实例统计与既有 formal RR 关联检验，不能当既定因果。
2. 实例场不必在两侧拥有相同实例编号：source 可提供软对象关系，target 只提供独立几何场；候选 T 负责检验这些关系。
3. 纯外观/语义差异不能凭空变成 target 几何证据；不能靠筛掉无法验证的 pair 证明有效。
4. 本地 `Sam3Processor` 的 `masks_logits` 已经过 sigmoid + presence 过滤（内部 `out_probs > threshold`、`masks > 0.5`）；设 threshold=0 仍非 raw。必须直接调用 `model.forward_grounding()` 读取 raw `pred_logits/pred_masks/presence_logit_dec`，自行连续聚合，不把模型阈值当研究机制。

### 更优候选机制（Codex 建议保留 8 个，按结构性新意）
| 编号 | 候选 | 核心可观测量 | 接入 | 研究判断 |
|---|---|---|---|---|
| ① | **无身份分区—扩散关系场** | 对象划分对 target 非局部几何连通性的解释增量（`C_s(u,v)=sum_k m_k(u)m_k(v)` vs target 几何扩散核） | 验证/选择 | 结构性潜力；先做“真实软分区 vs 伪分区/源几何”对照 |
| ② | **有向遮挡所有权场** | 边界两侧谁近谁远、遮挡方向（source 软实例边界方向 + DA3 深度 vs target 完整点云在源视角渲染的有向深度变化） | 验证/选择（首选 pilot） | 最优先验证的结构机制；必须与无方向/方向打乱/DA3-only 有向场对照 |
| ③ | **已观测空腔与删失射线场** | 射线束中的占据/自由空隙/未知空间联合约束 | 验证/后续生成 | 旧三态结果已阴性，暂不优先 |
| ④ | **对象布局复合势 proposal** | 多个源对象在共同 SE(3) 下的相关响应非线性复合（带均匀污染项 `log[π+(1−π)r_k(T)]`，不能退化为整场密度相关） | Proposal 生成 | 需排除密度重加权等价；补 generation coverage |
| ⑤ | **目标表面容量竞争场** | 多个源对象是否重复消费同一 target 表面证据（软运输+固定未匹配代价+面积容量） | 验证/可与④组合 | 机制有价值；OT 本身不是创新 |
| ⑥ | **实例相关深度误差场** | 同一实例内 DA3/深度误差相关性的解析边际似然（`Σ=Σ0+τ² AA^T`，Woodbury） | 验证/选择 | 统计机制改变；必须用伪协方差分组对照 |
| ⑦ | **虚拟视差响应场** | 小 SE(3) 扰动下的轮廓/可见性响应曲线 | 验证/局部 proposal | 条件性；易退化为既有几何残差 |
| ⑧ | **软对象删除影响场** | 各对象对位姿贡献及跨对象冲突 | 诊断/对照 | 低新意，做控制组 |

### 修订后 Top 3 pilot 优先级
1. **② 有向遮挡所有权场**（立即在 Minimal Pilot 1 中实现）：比较 ✅ 真实有向（SAM3 soft boundary normal + source DA3 side depth vs target rendered source-view depth） / ❌ 无方向 / ❌ 方向打乱 / ❌ DA3-only 有向几何场（不使用 SAM3）。若 directed 版本不超过同支持/同预算 undirected，方向打乱仍保留全部收益，或 SAM3 版本不优于 DA3-only，则 kill 该机制主张。
2. **⑥ 实例相关深度误差场**（Pilot 1 之后的最小下一步）：真实实例协方差 vs 秩/能量匹配伪分组 vs 无分组噪声；若真实分组不优于伪分组、收益仅来自普遍降权或需放松位姿/按数据集调方差则 kill。
3. **④ 对象布局复合势 proposal**（生成覆盖路线）：整场密度 vs 真实对象复合势 vs 伪分区复合势 vs 等时间结构 proposal；若代数退化为整场密度相关、真实分区不胜伪分区或收益仅来自更多搜索/候选/bank 标准化变化则 kill；保持 14 槽预算（保留 anchor+原 bank 前9，末4换新 proposal），分开记账新旧位姿贡献。
- 此外 ① 软分区—扩散关系场作为下一优先级验证（真实分区 vs 伪分区 vs 源几何，一步 vs 多步扩散），先不假设语义共归属=几何连通。
- 旧 PICF 的 `E_boundary/E_surface/E_free` 仍保留为诊断分量/对照，但主可证伪问题是 Codex ② 的有向遮挡所有权；防止“无方向 Chamfer/Chamfer 换名”复活 EdgePX。

### 修订后的 Pilot 1 具体设置（预注册）
- **样本**：7S canonical dev56 + ScanNet md5(pair_id)-sorted first16（固定 72 对；非按结果选样）；不挑旧 selection miss。
- **SAM3 原始输出**：直接 `model.forward_grounding()` 读取 raw logits/masks/presence；不调用模型后处理过滤；`M_s=max_j(score_j*p_j)`、`B_s=max_j(score_j*|grad p_j|)`；另从 M_s 梯度得到边界方向 `n_s`（direction invariant to global sign flip; direction-randomized control rotates n per grid point with fixed seed; DA3-only control uses `n_g=unit(grad log D_s)` and `B_g=|grad log D_s|`）。
- **有向遮挡评分**：在 source 视角将完整 target 点云按 `T_c2i=T_s2t^{-1}` 渲染 raw z-buffer depth `D_ts`；在 source 边界点沿 `n` 取 ±δ（预注册 `δ=2 px`）两侧，计算 source DA3 侧深度差 `d_s=log D_s(+)-log D_s(-)` 与 target 渲染侧深度差 `d_t=log D_ts(+)-log D_ts(-)`，连续权重 `w=B_s * support_src(+) * support_src(-) * support_tgt(+) * support_tgt(-)`，`E_occ_dir = sum(w*exp(-0.5*((d_s-d_t)/σ_occ)^2))/sum(w)`（σ_occ=0.15 预注册）；无方向对照用 `||d_s|-|d_t||`；方向打乱对照旋转 n；DA3-only 对照用 `B_g,n_g`。全程无硬阈值分类；空洞/遮挡用连续 support 权重。
- **评价**：GT 位姿 vs 固定扰动控制（±15/30° 绕轴、±0.25m 轴向平移）的观测性；frozen 14-slot bank 候选级 AUC/top1/paired repairs/regressions/selection miss repair rate；与 existing combined / 各通道及 DA3-only 对照。另测纹理前提（full 2629/551 RGB 梯度/熵 vs formal RR/failure）与 SAM3 检测数（pilot 描述性）。
- **样本/时间**：72 对约 60+ unique source frames；SAM3 raw forward ~0.5–1s/帧（GPU0 低占用）；CPU 候选评分 + target 渲染预计数分钟。
- **共享约束**：selection 实验固定原始 bank；新增通道暂按 `old_score + z(E_new)` 固定权重1诊断（仅研究接入，非默认修改）；生成实验若后续做保持14槽；全部 SAM3/DA3/渲染/场构建计时并披露；SAM3 query 编号置换不变（需测），复制 query 压力测试防重复计票；GT 不进入核宽/参数/先验。


## 6. Codex gpt-6-astra(max) 方案/代码评审后的修订（thread `01a293ce-8c54-7060-b9c0-f6ea5f20e73b`，ACCEPT WITH FIXES，修复前 NO-GO）

已按评审 MAJOR 1–7 修正代码/协议后再运行（不运行未修版本）：
- **GT pose 方向**：`_cand_metrics` 必须传 GT cloud→image `T_gt_c2i=inv(T_gt_s2t(row))`；投影评分仍用 `T_s2t`。自测 `test_pose_direction`：匹配 rmse 4.6e-16、错方向 1.534；selected branch metric parity 逐对校验。
- **SAM3 缓存键**：以 `(dataset, resolved source_rgb path)` 为键，输出目录用 `sha1(resolved source_rgb)[:16]`，读取时校验 meta source_rgb；修复同 scene 不同 sequence `color_008/color_013` 冲突（72 对实际 63 张唯一源图）。
- **通道符号**：`free_safe = -free_viol`（越大越好），去掉会偏移的 `surface-free` combo；各项单独评测。修正 E_free 方向：source 在前（target 更远）才是 free-space violation；合成测试 matched/penetration/back-occlusion/empty support 均通过。
- **有向遮挡退化**：不再用 `B_s`（各 query max 幅值）配 `grad M_s` 方向；SAM3 聚合改为 signed boundary vector `(Gx_s,Gy_s)` 取 **同一 max-magnitude query** 的 `score_j * grad p_j`；`M_s=max_j score_j p_j`。零梯度/零 source depth contrast 权重=0 返回 0（不是 1），自测通过。新增同采样位置 directed / unsigned / 单侧符号翻转（ds vs -dt）对照；方向打乱、空间 roll、DA3-only、交叉权重/方向对照（mask normal + DA3 weight / DA3 normal + mask weight）；query 编号置换和重复 query 不变性自测通过。
- **support 归一化**：surface/free/occ 统一固定 source 证据分母（不再按候选有效支持重归一化），记录 `rho_m,rho_b,rho_surface,rho_occ` 支持质量；未知/空洞不作为高分证据。
- **raw SAM3**：`model.forward_grounding()` 直接调用，`model.eval()` + `torch.inference_mode()`，先 interpolate raw mask logits 再 sigmoid；无项目阈值/NMS/top-k；记录 raw query count 但明确 **不是实例数**；流式按 prompt 处理。
- **协议/指标**：按数据集分开、逐 scene 宏平均；selected RR/RRE/RTE/bad_pose；pair 内 within-pair AUC 逐 scene 汇总并披露 NA pair 数（全正/全负）；top1 条件 oracle；paired repairs/regressions 逐 scene + 宏平均净变化 + scene bootstrap 95% CI；控制 existing combined + 五通道 + supports 的离线 within-pair 残差（仅解释，不拟合 selector）；固定主通道 `inst_occ_dir` 与固定融合诊断 `combined+z(occ_dir)_w1`，其余仅消融。
- **样本规则修订（查看旧 pair 列表后、未运行 SAM3/pilot 前）**：ScanNet 由旧 md5(pair_id) 前 16（10 scenes，某 scene 3 对）改为固定 `RULE=PICF-P1-20261220` 的 16 distinct scenes×1 pair；记录为协议修订，非原始预注册；旧列表未用于任何结果查看。7S 保持 canonical dev56（已知开发集，不作独立确认）。
- **GT 对照**：GT 观测性同时含 near（±3°/±0.05m，12 个）与 far（±15°/±0.25m，12 个）固定扰动；另加 offline GT-depth 干预（仅 evaluator 读 source GT depth，用于区分几何不可观测 vs DA3 失真；不进入候选评分/选择）。合成控制/空支持/坐标自测已通过。
- **纹理前提**：full 2629/551 诊断加入 scene 内 Spearman/AUC、控制 overlap 的 partial Spearman；pilot 的 SAM3 raw query count 仅作为 query 槽位数代理，不是实例数。
- **查新补充**：G2IA full text §III-C 确实用 SAM3 实例 mask 的 frustum 裁剪 + DBSCAN 形状/布局重排（learned place recognition）；本地 SAM3 maskformer head 有 `semantic_seg` 输出，PCM 原生接口值得后续核验而非以 UNVEIL 训练为由排除。
- 其他：流程 PNG 已更新为 raw SAM3 → signed boundary vector → directed occlusion target→source render + controls；timing 记录冷启动/每帧推理/字段构建/候选评分/控制评分；计划/报告/树同步。


## 7. Research-review 后修订（thread `01a293e5-0c34-74b0-b789-9d1e176002c6`）
- ② 判 ABANDON；整体实例场 PROCEED WITH CAUTION；优先⑥→④→①；native semantic_seg/PCM 工具核验。
- 修复控制变换 bug（near/far 旋转误当平移）→ near_rot/near_tr/far_rot/far_tr + 单测；重跑 72 对 observability/GT-depth；候选级结果不变。
- 披露口径修正：AUC 分母 7S 37/56、SN 11/16（12 oracle 中1 NA；总16另4全负）；surface/free_safe 分母含 front(T) 非完全固定源分母，free_safe 空支持0不作正向证据；纹理 standard partial Spearman 控制 scene+overlap 7S −.008、SN +.045，动机改为未支持普遍纹理因果，对象复杂度未测。
- ⑥ 候选实验前硬性条件详见 `INSTANCE_FIELD_NEXT_PROPOSAL_20261220.md` §4 与 `INSTANCE_FIELD_PILOT_RESULTS_20261220.md` §5（逐query soft membership/计票测试、离线 DA3-vs-GT log-depth 相关性前提、固定 diag(C)=1/ρ∈{0,1/2}/Δℓcorr、对角/全局偏置/空间/几何/行置换对照、统一缺失观测数学处理与空支持/删点压力测试）。
